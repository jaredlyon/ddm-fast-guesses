"""Milestone 4.3 checks for restart, paired data identities and fixed support."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import os
import signal

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveBounds
from ddm_project.ddm import DDMParameters, SolverSettings
from ddm_project.mixture import MixtureFit, MixtureLikelihood
from ddm_project.regularized_mixture import MAPAttempt
from experiments.adaptive_mixture.replicated import runner


class ReplicatedStudyTests(TestCase):
    def setUp(self):
        self.plan, _ = runner.load_plan()
        self.settings = SolverSettings()
        self.bounds = AdaptiveBounds()
        self.trials = pd.DataFrame([(c, t, 1) for c in ("speed", "accuracy")
                                    for t in (.21, .32, .39, .45)], columns=runner.COLUMNS)
        self.ddm = DDMParameters(t0_speed=.35, t0_accuracy=.35)

    def test_grid_and_seed_pairing(self):
        design = runner.verify_design(self.plan)
        self.assertEqual(design["distinct_training_and_holdout_seed_streams"], 1376)
        spec = next(runner.grid(self.plan, "evaluation", [100]))
        with TemporaryDirectory() as tmp:
            first, _, train, _ = runner.observations(Path(tmp) / "train.json", self.plan, spec, {})
            second, _, repeated, _ = runner.observations(Path(tmp) / "train.json", self.plan, spec, {})
            held, _, holdout, _ = runner.observations(
                Path(tmp) / "holdout.json", self.plan, spec, {}, holdout=True)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(train["observations_sha256"], repeated["observations_sha256"])
            self.assertNotEqual(train["observations_sha256"], holdout["observations_sha256"])
            self.assertEqual(len(held), 800)

    def test_fixed_window_for_fit_allocation_score_and_identity(self):
        broad = self.plan["secondary"]["fixed_broad"]
        narrow = self.plan["primary"]["fixed_uniform"]
        values = [*asdict(self.ddm).values(), .2, .1]
        real_broad = MixtureLikelihood(self.trials, broad["window"], self.settings)
        score = real_broad.log_likelihood(self.ddm, values[5:])
        reference = {"estimate": None}
        identity = {"configuration": broad, "reference_sha256": "first"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "broad.fit.json"
            def optimizer(trials, window, settings, bounds, *, rate_bounds, diagnostics, free_drift):
                self.assertIs(trials, self.trials)
                self.assertEqual(window, [.15, .35])
                self.assertFalse(free_drift)
                diagnostics.update(candidates=[], initialization_seconds=0.)
                return MixtureFit(self.ddm, tuple(values[5:]), score, True, "success", ())

            # Supply the candidate as an optimizer attempt so near-optimal ranges include it.
            from ddm_project.mle import OptimizationAttempt

            def optimizer_with_attempt(*args, **kwargs):
                fit = optimizer(*args, **kwargs)
                kwargs["diagnostics"]["candidates"] = [{"estimate": values}]
                return MixtureFit(fit.parameters, fit.guess_rates, fit.log_likelihood, True, "success",
                                  (OptimizationAttempt(True, "success", 1, score),))

            with patch.object(runner, "fit_direct", side_effect=optimizer_with_attempt) as fit:
                output, _ = runner.fit_method(
                    path, identity, self.trials, broad, reference, self.settings, self.bounds)
                fit.assert_called_once()
            expected = real_broad.guess_posterior(self.ddm, values[5:])
            np.testing.assert_allclose(output["winner"]["posterior"], expected)
            self.assertEqual(expected[1], 1)
            wide_score = runner.score_holdout(self.trials, broad, values, self.settings)
            narrow_score = runner.score_holdout(self.trials, narrow, values, self.settings)
            self.assertEqual(wide_score["log_likelihood"], score)
            self.assertEqual(narrow_score["zero_density_trials"], 2)
            self.assertEqual(narrow_score["log_likelihood"], "-Infinity")
            for change in ({"configuration": narrow}, {"reference_sha256": "second"}):
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    runner.fit_method(path, {**identity, **change}, self.trials, broad,
                                      reference, self.settings, self.bounds)

    def test_shared_reference_is_optimized_once(self):
        record = {"estimate": list(asdict(self.ddm).values()), "seconds": .1}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.json"
            with patch.object(runner, "mle_record", return_value=record) as mle:
                results = [runner.ordinary_reference(path, {"training_sha256": "a"}, self.trials,
                                                     self.settings, self.bounds) for _ in range(3)]
                mle.assert_called_once()
                self.assertEqual(results, [results[0]] * 3)
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    runner.ordinary_reference(path, {"training_sha256": "b"}, self.trials,
                                              self.settings, self.bounds)

    def test_resume_after_kill_preserves_finished_start(self):
        config = self.plan["primary"]["beta_1_9"]
        reference = {"estimate": None, "success": False, "status": "test"}
        original_write = runner.write

        def quick_attempt(model, start):
            return MAPAttempt(start, start, model.evaluate(start), False, "finite incumbent", .01, 1)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.json"
            identity = {"training_sha256": "test", "reference_sha256": "test"}
            child = os.fork()
            if child == 0:
                def interrupt(target, key, result):
                    checksum = original_write(target, key, result)
                    if len(result["attempts"]) == 1:
                        os.kill(os.getpid(), signal.SIGKILL)
                    return checksum

                with patch.object(runner, "write", side_effect=interrupt), patch.object(
                        runner, "fit_powell_start", side_effect=quick_attempt):
                    runner.adaptive_record(path, identity, self.trials, config, reference,
                                           self.settings, self.bounds)
                os._exit(1)
            _, status = os.waitpid(child, 0)
            self.assertEqual(os.WTERMSIG(status), signal.SIGKILL)
            partial, _ = runner.read(path, identity)
            self.assertFalse(partial["complete"])
            self.assertEqual(len(partial["attempts"]), 1)
            with patch.object(runner, "fit_powell_start", side_effect=quick_attempt) as optimize:
                fit, checksum = runner.adaptive_record(path, identity, self.trials, config, reference,
                                                       self.settings, self.bounds)
                self.assertEqual(optimize.call_count, 2)
            self.assertEqual(fit["attempts"][0], partial["attempts"][0])
            self.assertTrue(fit["complete"])
            self.assertEqual(runner.read(path, identity)[1], checksum)

    def test_real_mle_record_serializes_candidate_parameters(self):
        from types import SimpleNamespace

        def immediate(objective, start, **kwargs):
            return SimpleNamespace(fun=objective(start), x=start, nfev=1, success=False, message="test incumbent")

        with patch("ddm_project.mle.minimize", side_effect=immediate), TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.json"
            fit, checksum = runner.ordinary_reference(path, {}, self.trials, self.settings, self.bounds)
            self.assertIsNotNone(fit["estimate"])
            self.assertIsInstance(fit["details"]["candidates"][0]["estimate"], dict)
            self.assertEqual(runner.read(path)[1], checksum)
            self.assertFalse(fit["success"])

    def test_empirical_calibration_preserves_ties_and_unresolved(self):
        from experiments.adaptive_mixture.replicated.statistics import calibration_table, empirical_p

        rows = [{"delta_t0_ms": float(i)} for i in range(197)]
        rows += [{"delta_t0_ms": 190.}, {"delta_t0_ms": 190.}, {}]
        result, references = calibration_table({(100, "ordinary"): rows}, self.plan,
                                               np.random.default_rng(123))
        row = result[0]
        boundary = row["threshold_strictly_greater"]
        reference = references[100, "ordinary", "cognitive"]
        self.assertEqual(row["failures"], 1)
        self.assertEqual(boundary, 190.)
        self.assertEqual(row["count_equal_threshold_including_unresolved"], 3)
        self.assertGreater(empirical_p(reference, boundary), .05)
        self.assertLessEqual(empirical_p(reference, np.nextafter(boundary, np.inf)), .05)
        self.assertEqual(empirical_p(reference, 300.), 2 / 201)
        self.assertIsNone(empirical_p(reference, None))
