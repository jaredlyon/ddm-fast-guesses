import contextlib
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import pandas as pd

from ddm_project import benchmark as bench
from ddm_project.benchmark_report import calibration_threshold, proportion, read_checkpoint, summarize


EXPERIMENTS = bench.ROOT / "experiments"
RECOVERY_CONFIGS = EXPERIMENTS / "parameter_recovery/configs"
CONFIG = json.loads((RECOVERY_CONFIGS / "pilot_config.json").read_text())


def fit(success, delta_t0, *, nonconverged=False):
    return {"success": success, "nonconverged": nonconverged, "seconds": 2,
            "status": "test", "estimates": {"delta_t0": delta_t0, "delta_a": .55}}


class BenchmarkTests(unittest.TestCase):
    def test_factorial_seeds_and_reproduction(self):
        specs = list(bench.datasets(CONFIG))
        self.assertEqual(len(specs), 18)
        self.assertEqual(len({spec.key for spec in specs}), len(specs))
        metadata = {}
        for spec in specs:
            trials, data = bench.generate(CONFIG, spec)
            self.assertEqual(len(trials), 2 * spec.n)
            self.assertAlmostEqual(data["truth"]["delta_t0"], spec.delta_ms / 1000)
            self.assertEqual(data["generating_rates"]["accuracy"], .05 if spec.study == "equal" else 0)
            self.assertEqual(trials["condition"].value_counts().to_dict(),
                             {"speed": spec.n, "accuracy": spec.n})
            metadata[spec.key] = data
        seeds = {entry[k]["spawn_key"] for entry in metadata.values()
                 for k in ("clean_seed", "guess_seed")}
        self.assertEqual(len(seeds), 2 * len(specs))
        _, first = bench.generate(CONFIG, specs[0])
        self.assertEqual(first["dataset_sha256"], metadata[specs[0].key]["dataset_sha256"])
        _, overlap = bench.generate(CONFIG, next(s for s in specs if s.study == "overlap"))
        self.assertGreater(overlap["ordinary_trials_in_generating_window"]["speed"], 0)
        _, misspec = bench.generate(CONFIG, next(s for s in specs if s.study == "misspecified"))
        self.assertNotEqual(misspec["generating_window"], misspec["fitted_window"])

    def test_thresholds_are_method_and_size_specific_and_use_only_clean_null(self):
        records = []
        for spec in bench.datasets(CONFIG):
            delta = spec.delta_ms / 1000
            data = {**vars(spec), "truth": {"delta_t0": delta, "delta_a": .45}}
            for method_index, method in enumerate(bench.METHODS):
                magnitude = (.01 + method_index * .002 + spec.n / 100000)
                estimate = (magnitude * (1 + spec.repetition) if spec.study == "calibration"
                            else delta + magnitude * 10)
                okay = (spec.study, method, spec.speed_rate) != ("main", "em", .05)
                records.append((data, method, fit(okay, estimate, nonconverged=not okay)))
        report = summarize({"config": CONFIG}, records)
        thresholds = [r["threshold_ms"] for r in report["cells"] if r["study"] == "calibration"]
        self.assertEqual(len(set(thresholds)), 2 * len(bench.METHODS))
        self.assertAlmostEqual(thresholds[0], 21.45)
        row = next(r for r in report["cells"] if r["study"] == "main")
        self.assertAlmostEqual(row["bias_t0_ms"], 110)
        self.assertAlmostEqual(row["rmse_a"], .1)
        self.assertAlmostEqual(row["bias_a"], .1)
        self.assertEqual(row["detection"]["hits"], 1)
        self.assertEqual(row["detection_kind"], "false_positive_rate")
        self.assertEqual(row["calibration_successful"], 2)
        self.assertIsNone(row["threshold_ci_upper_ms"])
        self.assertLess(row["detection"]["lower"], 1)
        failed = next(r for r in report["cells"] if r["study"] == "main"
                      and r["method"] == "em" and r["speed_rate"] == .05)
        self.assertEqual((failed["attempted"], failed["successful"], failed["failed"],
                          failed["nonconverged"]), (1, 0, 1, 1))
        self.assertIsNone(failed["detection"])
        self.assertEqual((failed["detection_missing_fit_lower"],
                          failed["detection_missing_fit_upper"]), (0, 1))
        paired = next(r for r in report["paired_comparisons"]
                      if r["study"] == "main" and r["speed_rate"] == 0)
        self.assertEqual(paired["both_successful"], 1)
        self.assertAlmostEqual(paired["mean_change_absolute_t0_error_ms"], 40)
        self.assertEqual(paired["detection_rate_change"], 0)
        self.assertIsNone(proportion(0, 0))
        self.assertIsNone(next(r for r in summarize({"config": CONFIG}, records[len(bench.METHODS):])["cells"]
                               if r["study"] == "main")["threshold_ms"])

    def test_threshold_interval_uses_calibration_order_statistics(self):
        result = calibration_threshold([i / 1000 for i in range(1, 101)], 100, 100)
        self.assertAlmostEqual(result["threshold"], .09505)
        self.assertAlmostEqual(result["threshold_ci_lower_ms"], 90)
        self.assertAlmostEqual(result["threshold_ci_upper_ms"], 100)
        self.assertIsNone(calibration_threshold([.01], 2, 1))

    def test_failed_fit_is_nonconverged_only_for_a_reported_iteration_cap(self):
        for status, expected in (
            ("iteration limit reached", True),
            ("weighted DDM optimizer failed: Maximum number of iterations has been exceeded.", True),
            ("observed log likelihood decreased", False),
        ):
            record = fit(False, .02)
            with patch("ddm_project.mixture_experiments._fit_record",
                       return_value=(SimpleNamespace(status=status), record)):
                self.assertEqual(bench.fit_record("em", None, None)["nonconverged"], expected)

    def test_staged_designs_and_output_paths(self):
        outputs = set()
        for stage, reps in (("initial", 100), ("expanded", 200), ("full", 400),
                            ("robustness", 0)):
            folder = RECOVERY_CONFIGS if reps else EXPERIMENTS / "distribution_misspecification/configs"
            config = json.loads((folder / f"{stage}_config.json").read_text())
            bench.validate(config)
            specs = list(bench.datasets(config))
            self.assertNotIn(config["output_directory"], outputs)
            outputs.add(config["output_directory"])
            expected = {"calibration": 2 * reps, "main": 8 * reps,
                        "straddle": 4 * reps if stage == "initial" else 0} if reps else {
                "calibration": 100, "overlap": 20, "misspecified": 20, "equal": 20,
            }
            for study in bench.STUDIES:
                self.assertEqual(sum(spec.study == study for spec in specs), expected.get(study, 0))
            self.assertEqual(len({spec.key for spec in specs}), len(specs))
            if not reps:
                self.assertEqual({spec.n for spec in specs}, {100})

    def test_resume_preserves_finished_methods_and_paired_data(self):
        config = {**CONFIG, "trial_counts": [100], "calibration_repetitions": 1,
                  "main_repetitions": 0, "robustness_repetitions": 0}
        captured = []

        def fake_fit(method, trials, window):
            captured.append((method, trials.to_csv(index=False)))
            if method == "mle" and len(captured) == 2:
                raise KeyboardInterrupt
            return fit(True, .02)

        with TemporaryDirectory() as tmp, patch.object(bench, "ROOT", Path(tmp)), \
                patch.object(bench, "fit_record", side_effect=fake_fit), \
                patch.object(bench, "generate", wraps=bench.generate) as generate, \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / "output"
            with self.assertRaises(KeyboardInterrupt):
                bench.run(config, output)
            self.assertEqual([r[1] for r in read_checkpoint(output)[1]], ["ez"])
            bench.run(config, output)
            self.assertEqual({r[1] for r in read_checkpoint(output)[1]}, set(bench.METHODS))
            bench.run(config, output)
            self.assertEqual([name for name, _ in captured], ["ez", "mle", *bench.METHODS[1:]])
            self.assertEqual(len({data for _, data in captured}), 1)
            self.assertEqual(generate.call_count, 2)
            with self.assertRaisesRegex(ValueError, "differ"):
                bench.run({**config, "seed": config["seed"] + 1}, output)
            manifest, _ = read_checkpoint(output)
            manifest["source_sha256"]["mle.py"] = "changed"
            with sqlite3.connect(output / "benchmark.sqlite3") as db:
                db.execute("UPDATE manifest SET json=?", (json.dumps(manifest, sort_keys=True),))
            with self.assertRaisesRegex(ValueError, "source"):
                bench.run(config, output)
            bench.run(config, output, extend=True)
            with sqlite3.connect(output / "benchmark.sqlite3") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM manifest_history").fetchone()[0], 1)
            with self.assertRaisesRegex(ValueError, "differ"):
                bench.run({**config, "seed": config["seed"] + 1}, output, extend=True)
            bench.run({**config, "straddle_window": [.15, .35]}, output, extend=True)
            with sqlite3.connect(output / "benchmark.sqlite3") as db:
                self.assertEqual(db.execute("SELECT count(*) FROM manifest_history").fetchone()[0], 2)

    def test_straddle_study_generates_and_fits_with_its_window(self):
        config = {**CONFIG, "straddle_window": [.15, .35], "straddle_repetitions": 1}
        bench.validate(config)
        specs = [spec for spec in bench.datasets(config) if spec.study == "straddle"]
        self.assertEqual(len(specs), 4)
        _, data = bench.generate(config, specs[0])
        self.assertEqual((data["generating_window"], data["fitted_window"]), ([.15, .35], [.15, .35]))
        with self.assertRaisesRegex(ValueError, "straddle"):
            bench.validate({**CONFIG, "straddle_repetitions": 1})

    def test_free_drift_fits_each_condition_from_a_doubled_table(self):
        trials = pd.DataFrame({"condition": ["speed", "speed", "accuracy"],
                               "rt_s": [0.40, 0.50, 0.60], "choice": [1, 0, 1]})
        seen = []

        def fake(method, doubled, window):
            seen.append((method, doubled))
            drift = 1.0 if len(seen) == 1 else 2.0
            estimates = {"drift": drift, "a_speed": drift, "a_accuracy": drift,
                         "t0_speed": drift / 10, "t0_accuracy": drift / 10, "pi_speed": drift / 100,
                         "pi_accuracy": drift / 100, "delta_t0": 0, "delta_a": 0}
            return SimpleNamespace(status="converged"), {"success": True, "status": "converged",
                                                          "seconds": 1, "estimates": estimates}

        with patch("ddm_project.mixture_experiments._fit_record", side_effect=fake):
            record = bench.fit_record("mle_freev", trials, None)
        self.assertEqual([method for method, _ in seen], ["mle", "mle"])
        for (_, doubled), condition in zip(seen, ("speed", "accuracy")):
            source = sorted(trials.loc[trials.condition == condition, "rt_s"])
            for slot in ("speed", "accuracy"):
                self.assertEqual(sorted(doubled.loc[doubled.condition == slot, "rt_s"]), source)
        e = record["estimates"]
        self.assertEqual((e["drift_speed"], e["drift_accuracy"], e["pi_accuracy"]), (1.0, 2.0, .02))
        self.assertAlmostEqual(e["delta_t0"], .1)
        self.assertEqual((record["success"], record["seconds"]), (True, 2))

    def test_free_drift_em_starts_both_slots_at_the_condition_boundary(self):
        trials = pd.DataFrame({"condition": ["speed"] * 3 + ["accuracy"] * 3,
                               "rt_s": [0.40, 0.50, 0.60] * 2, "choice": [1, 0, 1] * 2})
        boundaries = []

        def fake_em(doubled, window, *, starts):
            boundaries.append({(p.a_speed, p.a_accuracy) for p, _ in starts})
            return SimpleNamespace(success=False, status="test", log_likelihood=float("-inf"),
                                   attempts=(), parameters=None)

        with patch("ddm_project.mixture.fit_em", side_effect=fake_em):
            bench.fit_record("em_freev", trials, (.15, .25))
        self.assertEqual(boundaries, [{(1.0, 1.0)}, {(1.45, 1.45)}])

    def test_free_drift_em_fits_accuracy_data_that_default_starts_could_not(self):
        config = json.loads((RECOVERY_CONFIGS / "initial_config.json").read_text())
        trials, data = bench.generate(config, bench.Dataset("main", 100, 0.0, 0, 0, 47))
        record = bench.fit_record("em_freev", trials, data["fitted_window"])
        self.assertEqual(record["status"], {"speed": "converged", "accuracy": "converged"})
        self.assertAlmostEqual(record["estimates"]["a_accuracy"], 1.487, delta=.01)

    def test_trimmed_method_drops_fast_trials_then_fits_base(self):
        trials = pd.DataFrame({"condition": ["speed"] * 3 + ["accuracy"] * 3,
                               "rt_s": [0.20, 0.25, 0.31] * 2, "choice": [1, 0, 1] * 2})
        with patch("ddm_project.mixture_experiments._fit_record",
                   return_value=(SimpleNamespace(status="ok", bounds=()), fit(True, .02))) as mock:
            record = bench.fit_record("mle_trim250", trials, None)
        method, used, _ = mock.call_args.args
        self.assertEqual(method, "mle")
        self.assertEqual((len(used), used["rt_s"].min()), (4, 0.25))
        self.assertEqual(record["removed"], {"speed": 1, "accuracy": 1})

    def test_parallel_run_fills_every_method_once(self):
        config = {**CONFIG, "trial_counts": [100], "calibration_repetitions": 2,
                  "main_repetitions": 0, "robustness_repetitions": 0}
        calls = []

        def fake_fit(method, trials, window):
            calls.append(method)
            return fit(True, .02)

        with TemporaryDirectory() as tmp, patch.object(bench, "ROOT", Path(tmp)), \
                patch.object(bench, "fit_record", side_effect=fake_fit), \
                joblib.parallel_config(backend="threading"), \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / "output"
            bench.run(config, output, jobs=2)
            bench.run(config, output, jobs=2)
            rows = [(data["repetition"], method) for data, method, _ in read_checkpoint(output)[1]]
        self.assertEqual(sorted(rows), sorted((r, m) for r in range(2) for m in bench.METHODS))
        self.assertEqual(len(calls), 2 * len(bench.METHODS))

    def test_trim_at_250_rescues_standard_mle(self):
        trials, _ = bench.generate(CONFIG, bench.Dataset("main", 100, .05, 0, 0, 0))
        self.assertLess(bench.fit_record("mle", trials, None)["estimates"]["t0_speed"], 0.25)
        trimmed = bench.fit_record("mle_trim250", trials, None)["estimates"]["t0_speed"]
        self.assertAlmostEqual(trimmed, 0.300, delta=0.04)


if __name__ == "__main__":
    unittest.main()
