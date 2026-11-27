import math
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from ddm_project.ddm import (
    CONDITIONS, DDMLikelihood, NULL, POSITIVE_CONTROL, SolverSettings,
    decision_model, simulate_clean, validate_trials,
)
from ddm_project.ez import ez_from_moments, fit_ez
from ddm_project.mle import fit_mle


def simulate(params=POSITIVE_CONTROL, n=500, seed=17, settings=SolverSettings()):
    return simulate_clean(params, dict.fromkeys(CONDITIONS, n),
                          np.random.default_rng(seed), settings)


class SimulationTests(unittest.TestCase):
    def test_reproducibility_and_metadata(self):
        first = simulate()
        second = simulate()
        pd.testing.assert_frame_equal(first.trials, second.trials)
        np.testing.assert_array_equal(first.trial_ids, second.trial_ids)
        self.assertEqual(len(np.unique(first.trial_ids)), 1000)
        self.assertEqual(set(first.trials.columns), {"condition", "rt_s", "choice"})
        self.assertEqual(first.parameters, POSITIVE_CONTROL)
        self.assertFalse(first.trials.equals(simulate(seed=18).trials))

    def test_scaling_and_choice_probabilities(self):
        simulated = simulate(n=10000).trials.groupby("condition")["choice"].mean()
        for condition in CONDITIONS:
            separation = getattr(NULL, f"a_{condition}")
            model = decision_model(separation, NULL.drift)
            self.assertTrue(model.has_analytical_solution())
            self.assertEqual(model.get_dependence("bound").B, separation / 2)
            self.assertEqual(model.get_dependence("noise").noise, 1)
            expected = 1 / (1 + math.exp(-NULL.drift * separation))
            self.assertAlmostEqual(model.solve().prob("correct"), expected, places=5)
            self.assertAlmostEqual(simulated[condition], expected, delta=0.015)

    def test_exact_shift(self):
        clean = simulate(NULL).trials
        shifted = simulate(POSITIVE_CONTROL).trials
        pd.testing.assert_frame_equal(clean.drop(columns="rt_s"),
                                      shifted.drop(columns="rt_s"))
        np.testing.assert_allclose(shifted.rt_s - clean.rt_s,
                                   0.04 * (clean.condition == "accuracy"), atol=1e-15)
        np.testing.assert_allclose(DDMLikelihood(clean).density(NULL),
                                   DDMLikelihood(shifted).density(POSITIVE_CONTROL))

    def test_short_horizon_rejected(self):
        with self.assertRaisesRegex(ValueError, "horizon"):
            simulate(settings=SolverSettings(horizon=0.4))

    def test_actual_undecided_draw_rejected(self):
        with self.assertRaisesRegex(ValueError, "undecided trials"):
            simulate(n=100, settings=SolverSettings(horizon=0.2, mass_tolerance=0.99))


class LikelihoodTests(unittest.TestCase):
    def test_normalization_native_grid_and_resolution(self):
        grid = np.arange(401, dtype=float) * 0.001 + 0.301
        for condition in CONDITIONS:
            a = getattr(NULL, f"a_{condition}")
            frame = pd.DataFrame({"condition": condition, "rt_s": grid, "choice": 1})
            coarse = DDMLikelihood(frame).density(NULL)
            fine = DDMLikelihood(frame, SolverSettings(dt=0.0005)).density(NULL)
            native = decision_model(a, NULL.drift).solve()
            np.testing.assert_allclose(coarse, fine, atol=1e-5)
            for index in (10, 100, 200):
                self.assertAlmostEqual(coarse[index],
                                       native.evaluate(grid[index] - 0.3, choice="correct"))
            rt = native.t_domain[:-1] + NULL.t0_speed
            mass = 0
            for choice in (1, 0):
                rows = pd.DataFrame({"condition": condition, "rt_s": rt, "choice": choice})
                mass += trapezoid(DDMLikelihood(rows).density(NULL), x=rt)
            self.assertAlmostEqual(mass, 1, places=5)

    def test_structural_zeros_and_weights(self):
        trials = pd.DataFrame({"condition": ["speed", "speed", "accuracy"],
                               "rt_s": [0.25, 0.30, 0.45], "choice": [1, 0, 0]})
        likelihood = DDMLikelihood(trials)
        logs = likelihood.log_density(NULL)
        self.assertTrue(np.isneginf(logs[:2]).all())
        self.assertEqual(likelihood.log_likelihood(NULL), -np.inf)
        self.assertAlmostEqual(likelihood.log_likelihood(NULL, [0, 0, 2]), 2 * logs[2])
        self.assertEqual(likelihood.log_likelihood(NULL, [0, 0, 0]), 0)
        with self.assertRaises(ValueError):
            likelihood.log_likelihood(NULL, [1, -1, 1])

    def test_invalid_inputs(self):
        trial = pd.DataFrame({"condition": ["speed"], "rt_s": [0.5], "choice": [1]})
        for key, value in (("condition", "other"), ("rt_s", 0), ("rt_s", np.nan),
                           ("rt_s", np.inf), ("rt_s", "0.5"), ("choice", 2)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_trials(trial.assign(**{key: value}))
        with self.assertRaises(ValueError):
            validate_trials(trial.rename(columns={"rt_s": "rt_ms"}))
        with self.assertRaisesRegex(ValueError, "units or horizon"):
            DDMLikelihood(trial.assign(rt_s=500)).density(NULL)
        for key, value in (("a_speed", 0), ("drift", np.inf), ("t0_accuracy", -0.1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(NULL, **{key: value})


class EstimatorTests(unittest.TestCase):
    def test_ez_reference_moments_and_negative_t0(self):
        estimate = ez_from_moments(0.802, 0.723, 0.112, 100)
        self.assertEqual(estimate.status, "ok")
        self.assertAlmostEqual(estimate.drift, 0.9993852623)
        self.assertAlmostEqual(estimate.separation, 1.399702028)
        self.assertAlmostEqual(estimate.t0, 0.3000299723)
        self.assertLess(ez_from_moments(0.802, 0.05, 0.112, 100).t0, 0)

    def test_ez_reports_edge_cases(self):
        for arguments, expected in (
            ((1, 0.5, 0.01, 50), "perfect accuracy"),
            ((0.5, 0.5, 0.01, 50), "chance or below-chance accuracy"),
            ((0.4, 0.5, 0.01, 50), "chance or below-chance accuracy"),
            ((0.7, 0.5, 0.01, 1), "insufficient correct trials"),
            ((0.7, 0.5, 0, 50), "nonpositive correct RT variance"),
            ((0.7, np.inf, 0.01, 50), "invalid moments"),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(ez_from_moments(*arguments).status, expected)
        baseline = fit_ez(simulate().trials)
        self.assertTrue(baseline.success)
        self.assertAlmostEqual(baseline.delta_t0, 0.04, delta=0.08)

    def test_joint_mle_recovery(self):
        trials = simulate(n=700).trials
        fit = fit_mle(trials)
        self.assertTrue(fit.success, fit)
        self.assertTrue(np.isfinite(fit.log_likelihood))
        self.assertAlmostEqual(fit.parameters.drift, 1.5, delta=0.25)
        self.assertAlmostEqual(fit.parameters.a_speed, 1.0, delta=0.12)
        self.assertAlmostEqual(fit.parameters.a_accuracy, 1.45, delta=0.15)
        self.assertAlmostEqual(fit.parameters.t0_speed, 0.3, delta=0.025)
        self.assertAlmostEqual(fit.parameters.t0_accuracy, 0.34, delta=0.025)
        self.assertAlmostEqual(fit.delta_t0, 0.04, delta=0.025)
        self.assertGreaterEqual(fit.log_likelihood,
                                DDMLikelihood(trials).log_likelihood(POSITIVE_CONTROL))
        self.assertEqual(len(fit.attempts), 2)

    def test_mle_infeasible_bounds(self):
        trials = pd.DataFrame({"condition": list(CONDITIONS),
                               "rt_s": [500.0, 0.5], "choice": [1, 1]})
        result = fit_mle(trials)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "no feasible RT support within bounds")


if __name__ == "__main__":
    unittest.main()
