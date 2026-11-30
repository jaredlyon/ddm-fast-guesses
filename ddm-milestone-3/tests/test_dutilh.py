import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ddm_project.ddm import (NULL, SolverSettings, _solve_decision,
                             simulate_clean, validate_trials)
from ddm_project import dutilh
from ddm_project.dutilh import (WIDE_WINDOW, DirectMixtureLikelihood, load_trials, predict,
                                prepare, rt_density, sample_variable, simulate_null,
                                variable_decision_pdf)


TRUTH = {"drift": 1.5, "a_speed": 1.0, "t0_speed": 0.3}


class DutilhTests(unittest.TestCase):
    def test_loader_selects_hard_unbiased_trials(self):
        trials = load_trials()
        self.assertEqual(len(trials), 15572)
        self.assertEqual(trials["participant"].nunique(), 20)
        self.assertEqual(set(trials["condition"]), {"speed", "accuracy"})
        sizes = trials.groupby(["participant", "condition"]).size()
        self.assertTrue(sizes.between(308, 468).all())
        validate_trials(trials.loc[trials["participant"] == 1, ["condition", "rt_s", "choice"]])

    def test_loader_rejects_changed_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "other.csv"
            path.write_text("pp,rt\n1,0.5\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_trials(path)

    def test_prediction_matches_closed_form_accuracy_and_simulated_median(self):
        predicted = predict(TRUTH, "speed")
        self.assertAlmostEqual(predicted["accuracy"], 1 / (1 + math.exp(-1.5)), places=3)
        sim = simulate_clean(NULL, {"speed": 20000, "accuracy": 20000},
                             np.random.default_rng(1)).trials
        correct = sim.loc[(sim.condition == "speed") & (sim.choice == 1), "rt_s"]
        self.assertAlmostEqual(predicted["correct"][2], correct.median(), delta=0.01)

    def test_prediction_of_pure_guessing(self):
        predicted = predict({**TRUTH, "pi_speed": 1.0}, "speed", (0.15, 0.25))
        self.assertAlmostEqual(predicted["accuracy"], 0.5)
        self.assertAlmostEqual(predicted["correct"][2], 0.20, delta=0.002)

    def test_prepare_trims_at_each_method_cutoff(self):
        trials = pd.DataFrame({"condition": "speed", "rt_s": [0.10, 0.15, 0.20, 0.25], "choice": 1})
        _, used, window = prepare("em", trials)
        self.assertEqual(used["rt_s"].tolist(), [0.15, 0.20, 0.25])
        self.assertEqual(window, (0.15, 0.25))
        base, used, window = prepare("mle_trim250", trials)
        self.assertEqual((base, used["rt_s"].tolist(), window), ("mle", [0.25], None))
        _, used, _ = prepare("em_wide", trials)
        self.assertEqual(len(used), 4)
        base, used, window = prepare("em_wide_freev", trials)
        self.assertEqual((base, len(used), window), ("em_freev", 4, WIDE_WINDOW))

    def test_null_simulation_has_equal_t0_and_requested_guesses(self):
        estimates = {"drift_speed": 1.0, "drift_accuracy": 2.0, "a_speed": 1.0, "a_accuracy": 1.5,
                     "t0_speed": 0.30, "t0_accuracy": 0.40, "pi_speed": 1.0, "pi_accuracy": 0.0}
        counts = {"speed": 50, "accuracy": 400}
        first, guesses = simulate_null(estimates, counts, np.random.default_rng(3))
        second, _ = simulate_null(estimates, counts, np.random.default_rng(3))
        pd.testing.assert_frame_equal(first, second)
        speed = first.condition == "speed"
        self.assertEqual(first.groupby("condition").size().to_dict(), counts)
        self.assertTrue(guesses[speed.to_numpy()].all() and not guesses[(~speed).to_numpy()].any())
        self.assertTrue(first.loc[speed, "rt_s"].between(*WIDE_WINDOW).all())
        # Both conditions share t0 = 0.35 s, so no accuracy response can be faster.
        self.assertGreater(first.loc[~speed, "rt_s"].min(), 0.35)

    def test_variable_density_zero_sv_matches_plain_ddm(self):
        settings = SolverSettings()
        for separation, drift in ((1.0, 1.5), (1.45, -.7)):
            with self.subTest(separation=separation, drift=drift):
                _, expected = _solve_decision(separation, drift, settings)
                _, actual = variable_decision_pdf(separation, drift, 0.0, settings)
                self.assertLess(np.max(np.abs(actual - expected)), 1e-6 * expected.max())

    def test_variable_density_matches_gauss_hermite_and_has_unit_mass(self):
        settings = SolverSettings()
        nodes, weights = np.polynomial.hermite.hermgauss(40)
        expected = sum(weight * _solve_decision(1.0, 1.5 + np.sqrt(2) * x, settings)[1]
                       for x, weight in zip(nodes, weights)) / np.sqrt(np.pi)
        _, actual = variable_decision_pdf(1.0, 1.5, 1.0, settings)
        self.assertLess(np.max(np.abs(actual - expected)), 2e-3 * expected.max())
        self.assertAlmostEqual(actual.sum() * settings.dt, 1.0, delta=1e-3)

    def test_uniform_nondecision_density_matches_shift_average(self):
        # Resolve the CDF integration more finely than the uniform averaging grid.
        settings = SolverSettings(dt=.0001)
        grid, pdf = variable_decision_pdf(1.0, 1.5, 1.0, settings)
        rt = np.arange(0, 2, .001)
        expected = sum(rt_density(grid, pdf, rt, .3 + shift, 0)
                       for shift in np.linspace(0, .1, 401)) / 401
        actual = rt_density(grid, pdf, rt, .3, .1)
        self.assertLess(np.max(np.abs(actual - expected)), 2e-3 * expected.max())

    def test_direct_likelihood_matches_existing_mixture_and_caches_separation(self):
        from ddm_project.mixture import MixtureLikelihood, contaminate_trials

        settings = SolverSettings()
        trials = simulate_clean(NULL, {"speed": 40, "accuracy": 40},
                                np.random.default_rng(4)).trials
        trials = contaminate_trials(trials, np.random.default_rng(5), (.2, .1),
                                    WIDE_WINDOW).trials
        e = {name: getattr(NULL, name) for name in
             ("drift", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy")}
        e.update(pi_speed=.2, pi_accuracy=.1)
        direct = DirectMixtureLikelihood(trials, WIDE_WINDOW, settings)
        expected = MixtureLikelihood(trials, WIDE_WINDOW, settings).log_likelihood(NULL, (.2, .1))
        with patch("ddm_project.ddm._solve_decision", wraps=_solve_decision) as solve:
            self.assertAlmostEqual(direct.log_likelihood(e), expected, delta=1e-6)
            self.assertTrue(all(call.args[1] == e["drift"] for call in solve.call_args_list))
        with patch("ddm_project.ddm._solve_decision", wraps=_solve_decision) as solve:
            direct.log_likelihood({**e, "sv": 1.0})
            direct.log_likelihood({**e, "drift": 1.6, "sv": .5})
            self.assertEqual(solve.call_count, 2)
            self.assertTrue(all(call.args[1] == 0 for call in solve.call_args_list))
        with self.assertRaisesRegex(ValueError, "horizon"):
            direct.log_likelihood({**e, "t0_speed": -settings.horizon})
        self.assertEqual(DirectMixtureLikelihood(trials, None, settings).log_likelihood(
            {**e, "t0_speed": .8, "t0_accuracy": .8}), -np.inf)

    def test_repaired_zero_drift_tail_preserves_resolved_density(self):
        settings = SolverSettings()
        for separation in (.7723296631858788, 1.0, 1.45):
            _, plain = _solve_decision(separation, 0.0, settings)
            grid, repaired = dutilh._solve_zero_decision(separation, settings)
            resolved = plain > 1e-6 * plain.max()
            self.assertLess(np.max(np.abs(repaired[resolved] - plain[resolved])),
                            1e-6 * plain.max())
            self.assertAlmostEqual(repaired.sum() * settings.dt, 1.0, delta=1e-3)
            tail = (grid > 1.75) & (grid < 2)
            self.assertTrue((repaired[:, tail] > 0).all())

    def test_all_default_mixture_starts_are_finite(self):
        trials = load_trials()
        trials = trials.loc[trials.participant == 3, ["condition", "rt_s", "choice"]]
        names, bounds = dutilh._direct_bounds(trials, WIDE_WINDOW, False, SolverSettings())

        def check_starts(used, window, variability, starts):
            self.assertEqual(len(starts), 3)
            likelihood = DirectMixtureLikelihood(used, window, SolverSettings())
            lower, upper = bounds.T
            for start in starts:
                unit = (np.clip([start[n] for n in names], lower, upper) - lower) / (upper - lower)
                e = dict(zip(names, lower + (upper - lower) * unit))
                self.assertTrue(np.isfinite(likelihood.log_likelihood(e)))
            return {"success": False, "status": "test", "seconds": 0, "estimates": None}

        with patch.object(dutilh, "fit_direct", side_effect=check_starts):
            dutilh.fit_one(3, "mix_wide", trials)

    def test_nonfinite_initial_loss_skips_powell(self):
        e = {**TRUTH, "a_accuracy": 1.4, "t0_accuracy": .3}
        trials = pd.DataFrame({"condition": ["speed", "accuracy"], "rt_s": [.5, .6],
                               "choice": [1, 0]})
        for value in (np.nan, -np.inf, np.inf):
            with patch.object(DirectMixtureLikelihood, "log_likelihood", return_value=value), \
                    patch("scipy.optimize.minimize") as optimize:
                record = dutilh.fit_direct(trials, None, False, [e])
                optimize.assert_not_called()
                self.assertEqual(record["attempts"][0]["message"], "invalid starting density")
                self.assertEqual(record["attempts"][0]["evaluations"], 1)

    def test_nonfinite_powell_result_retains_and_flags_best_finite_evaluation(self):
        from types import SimpleNamespace

        trials = pd.DataFrame({"condition": ["speed", "accuracy"], "rt_s": [.5, .6],
                               "choice": [1, 0]})
        e = {**TRUTH, "a_accuracy": 1.4, "t0_accuracy": .3}

        def invalid_finish(objective, unit, **kwargs):
            candidate = unit.copy()
            candidate[0] = .5
            self.assertEqual(objective(candidate), 3.0)
            self.assertEqual(objective(unit), 8.0)
            return SimpleNamespace(x=unit, fun=np.inf, success=True,
                                   message="terminated", nfev=2, status=2)

        with patch.object(DirectMixtureLikelihood, "log_likelihood",
                          side_effect=[-10.0, -3.0, -8.0]), \
                patch("scipy.optimize.minimize", side_effect=invalid_finish):
            record = dutilh.fit_direct(trials, None, False, [e])
        self.assertEqual(record["log_likelihood"], -3.0)
        self.assertEqual(record["estimates"]["drift"], 0.0)
        self.assertFalse(record["success"])
        self.assertTrue(record["nonconverged"])
        self.assertEqual(record["status"],
                         "Powell returned a non-finite point; best finite evaluation retained")
        self.assertFalse(record["attempts"][0]["success"])
        self.assertEqual(record["attempts"][0]["log_likelihood"], -3.0)

    def test_variable_sampling_and_prediction_match_rt_density(self):
        settings = SolverSettings()
        e = {**TRUTH, "sv": 1.0, "st0": .1}
        grid, pdf = variable_decision_pdf(1.0, 1.5, 1.0, settings)
        rt = np.arange(0, settings.horizon, settings.dt)
        density = rt_density(grid, pdf, rt, .3, .1)
        accuracy = density[0].sum() / density.sum()
        mean_correct = (density[0] @ rt) / density[0].sum()
        sampled = sample_variable(e, "speed", 20000, np.random.default_rng(6), settings)
        self.assertAlmostEqual(sampled["choice"].mean(), accuracy, delta=.01)
        self.assertAlmostEqual(sampled.loc[sampled.choice == 1, "rt_s"].mean(),
                               mean_correct, delta=.005)
        self.assertAlmostEqual(predict(e, "speed", settings=settings)["accuracy"], accuracy)

    def test_new_method_preparation_and_bound_flags(self):
        trials = pd.DataFrame({"condition": "speed", "rt_s": [.10, .25], "choice": 1})
        for method, window in (("mix_wide", WIDE_WINDOW), ("mle_var", None),
                               ("mix_wide_var", WIDE_WINDOW)):
            base, used, actual_window = prepare(method, trials)
            self.assertEqual((base, actual_window), (method, window))
            self.assertIs(used, trials)
        e = {**TRUTH, "a_accuracy": 1.4}
        for key, value in (("sv", 3), ("st0", .6), ("pi_speed", .5)):
            self.assertTrue(dutilh._at_bound("mix_wide_var", {**e, key: value}))
            self.assertFalse(dutilh._at_bound("em_wide", {**e, key: value}))

    def test_direct_failure_record_is_json_finite(self):
        import json

        trials = pd.DataFrame({"condition": ["speed", "accuracy"], "rt_s": [.1, .1],
                               "choice": [1, 0]})
        record = dutilh.fit_direct(trials, None, True, [])
        self.assertFalse(record["success"])
        self.assertEqual(record["status"], "no finite fit")
        self.assertIsNone(record["estimates"])
        json.dumps(record, allow_nan=False)

    def test_direct_fitter_clips_starts_and_selects_highest_finite_likelihood(self):
        from types import SimpleNamespace

        trials = pd.DataFrame({"condition": ["speed", "speed", "accuracy", "accuracy"],
                               "rt_s": [.1, .5, .2, .6], "choice": [0, 1, 1, 0]})
        e = {**TRUTH, "a_accuracy": 1.4, "t0_accuracy": .3,
             "sv": .5, "st0": .05, "pi_speed": .05, "pi_accuracy": .05}

        def optimize(objective, unit, **kwargs):
            self.assertTrue(((unit >= 0) & (unit <= 1)).all())
            self.assertEqual(kwargs["options"]["maxiter"], 200)
            return SimpleNamespace(x=unit, fun=objective(unit), success=True,
                                   message="converged", nfev=1, status=0)

        with patch("scipy.optimize.minimize", side_effect=optimize):
            record = dutilh.fit_direct(trials, WIDE_WINDOW, True,
                                       [e, {**e, "sv": -1, "pi_speed": 3}])
        self.assertTrue(record["success"])
        self.assertFalse(record["nonconverged"])
        self.assertEqual(len(record["attempts"]), 2)
        self.assertEqual(record["log_likelihood"],
                         max(a["log_likelihood"] for a in record["attempts"]))
        self.assertEqual(set(record["estimates"]), {
            "drift", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy", "sv", "st0",
            "pi_speed", "pi_accuracy", "delta_t0", "delta_a"})
        self.assertAlmostEqual(record["bounds"][3][1], np.nextafter(.5, -np.inf))
        self.assertAlmostEqual(record["bounds"][4][1], np.nextafter(.6, -np.inf))

    def test_variability_null_uses_equal_ter_and_requested_guesses(self):
        e = {**TRUTH, "a_accuracy": 1.4, "t0_accuracy": .4,
             "sv": 1.0, "st0": .1, "pi_speed": 1.0, "pi_accuracy": 0.0}
        counts = {"speed": 50, "accuracy": 400}
        first, guesses = dutilh.simulate_var_null(e, counts, np.random.default_rng(7))
        second, _ = dutilh.simulate_var_null(e, counts, np.random.default_rng(7))
        pd.testing.assert_frame_equal(first, second)
        speed = (first.condition == "speed").to_numpy()
        self.assertTrue(guesses[speed].all())
        self.assertFalse(guesses[~speed].any())
        self.assertTrue(first.loc[speed, "rt_s"].between(*WIDE_WINDOW).all())
        self.assertGreater(first.loc[~speed, "rt_s"].min(), .35)
        self.assertEqual(first.groupby("condition").size().to_dict(), counts)

    def test_variability_null_requires_all_real_fits(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            (source / "fits.jsonl").write_text("")
            with self.assertRaisesRegex(
                    ValueError, "^Need a successful mix_wide_var fit for all 20 participants first$"):
                dutilh.run_null(Path(tmp) / "output", 1, source=source,
                                methods=dutilh.VAR_NULL_METHODS, generator=dutilh.VAR_NULL_SOURCE,
                                seed=dutilh.VAR_NULL_SEED, simulate=dutilh.simulate_var_null)

    def test_var_null_cli_dispatch_and_exclusion(self):
        with patch("sys.argv", ["dutilh", "--var-null-repetitions", "1"]), \
                patch.object(dutilh, "run_null") as run_null, \
                patch.object(dutilh, "report_null") as report_null:
            dutilh.main()
            self.assertEqual(run_null.call_args.kwargs["methods"], dutilh.VAR_NULL_METHODS)
            self.assertEqual(run_null.call_args.kwargs["seed"], dutilh.VAR_NULL_SEED)
            self.assertEqual(report_null.call_args.kwargs["methods"], dutilh.VAR_NULL_METHODS)
        for args in (["--var-null-repetitions", "-1"],
                     ["--null-repetitions", "1", "--var-null-repetitions", "1"]):
            with patch("sys.argv", ["dutilh", *args]), patch("sys.stderr"), \
                    self.assertRaises(SystemExit) as error:
                dutilh.main()
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
