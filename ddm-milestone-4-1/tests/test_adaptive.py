import unittest
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad

from ddm_project.adaptive_mixture import (
    AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, Lognormal,
    fit_direct, fit_em, update_lognormal, update_rates,
)
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.ddm import DDMLikelihood, DDMParameters, POSITIVE_CONTROL, SolverSettings
from ddm_project.mle import fit_mle


TRUTH = POSITIVE_CONTROL
GUESS = Lognormal(np.log(.20), .13)
COUNTS = {"speed": 240, "accuracy": 240}


class AdaptiveTests(unittest.TestCase):
    def test_log_joint(self):
        rt = np.geomspace(.001, 10, 100)
        np.testing.assert_allclose(
            GUESS.log_joint(rt),
            stats.lognorm.logpdf(rt, GUESS.sigma, scale=GUESS.median) - np.log(2))
        mass = quad(lambda x: np.exp(GUESS.log_joint(x)), 0, np.inf)[0]
        self.assertAlmostEqual(2 * mass, 1)
        self.assertEqual(GUESS.log_joint(0), -np.inf)
        self.assertAlmostEqual(GUESS.mean, stats.lognorm.mean(.13, scale=.20))
        self.assertAlmostEqual(GUESS.sd, stats.lognorm.std(.13, scale=.20))

    def test_weighted_update(self):
        x, w = np.array([-2., -1., 0.]), np.array([1., 2., 1.])
        fit, status = update_lognormal(x, w, GUESS, AdaptiveBounds())
        self.assertEqual(status, "updated")
        self.assertAlmostEqual(fit.mu, -1.)
        self.assertAlmostEqual(fit.sigma, np.sqrt(.5))
        bounds = AdaptiveBounds(mu=(-3., -1.8), sigma=(.1, 2))
        fit, _ = update_lognormal(x, w, GUESS, bounds)
        self.assertEqual(fit.mu, -1.8)
        self.assertAlmostEqual(fit.sigma, np.sqrt(.5 + .8**2))
        bounds = replace(bounds, sigma=(.1, .4))
        self.assertEqual(update_lognormal(x, w, GUESS, bounds)[0].sigma, .4)
        fit, _ = update_lognormal(np.array([-2.]), np.ones(1), GUESS, bounds)
        self.assertEqual(fit.sigma, bounds.sigma[0])
        with self.assertRaises(ValueError):
            AdaptiveBounds(sigma=(0., 1.))

    def test_zero_and_tiny_weights(self):
        x = np.array([-3., -2.])
        for weight, status in [(0., "zero responsibility"), (1e-14, "negligible responsibility")]:
            fit, reason = update_lognormal(x, np.full(2, weight), GUESS, AdaptiveBounds())
            self.assertIs(fit, GUESS)
            self.assertEqual(reason, status)

    def test_rate_update(self):
        weights = np.array([.1, .25, .3, .9, .0])
        conditions = np.array([0, 1, 0, 1, 0])
        np.testing.assert_allclose(update_rates(weights, conditions, ((0, 1), (0, .4))),
                                   [.4 / 3, .4])

    def test_structural_zero_and_small_posterior(self):
        trials = pd.DataFrame({"condition": ["speed", "speed", "accuracy"],
                               "rt_s": [1e-250, .7, .65], "choice": [0, 1, 0]})
        model = AdaptiveLikelihood(trials)
        params = AdaptiveParameters(TRUTH, (.1, 0.), GUESS)
        self.assertTrue(np.isfinite(model.log_likelihood(params)))
        ddm, guess = model.responsibilities(params)
        self.assertEqual(ddm[0], 0)
        self.assertEqual(guess[0], 1)
        self.assertEqual(ddm[1], 1)
        self.assertGreater(guess[1], 0)
        self.assertEqual(guess[2], 0)

    def test_replay(self):
        for family, parameters in (("uniform", (.15, .25)), ("lognormal", (GUESS.mu, .13)),
                                   ("gamma", (20., .0114))):
            with self.subTest(family=family):
                result = generate(TRUTH, COUNTS, (.2, 0.), GuessGenerator(family, parameters),
                                  seed=[2, 75])
                trials, labels, metadata = result
                again, again_labels, meta = generate(
                    TRUTH, metadata["counts"], metadata["rates"],
                    GuessGenerator(**metadata["distribution"]), seed=metadata["seed"])
                pd.testing.assert_frame_equal(trials, again)
                np.testing.assert_array_equal(labels, again_labels)
                self.assertEqual(metadata, meta)
                self.assertTrue(trials.condition[labels].eq("speed").all())
                self.assertEqual(set(trials.columns), {"condition", "rt_s", "choice"})

    def test_zero_rates_reduce_to_standard_ddm(self):
        trials, _, _ = generate(TRUTH, COUNTS, (0, 0), GuessGenerator("uniform", (.15, .25)),
                                seed=7)
        zero = AdaptiveBounds(rates=((0., 0.), (0., 0.)))
        fit = fit_em(trials, bounds=zero).best
        baseline = fit_mle(trials)
        self.assertEqual(fit.estimate.ddm, baseline.parameters)
        self.assertEqual(fit.log_likelihood,
                         DDMLikelihood(trials).log_likelihood(fit.estimate.ddm))
        self.assertEqual(fit.estimate.rates, (0, 0))

    def test_recovery_and_monotonicity(self):
        settings = SolverSettings(dt=.002, horizon=8.)
        bounds = AdaptiveBounds(ddm=((-4., 4.), (.4, 1.8), (.4, 1.8),
                                     (0., .8), (0., .8)))
        starts = [
            AdaptiveParameters(DDMParameters(1.3, 1.1, 1.3, .278, .315),
                               (.10, .03), Lognormal(np.log(.25), .30)),
            AdaptiveParameters(DDMParameters(1.6, .95, 1.50, .287, .330),
                               (.12, .06), Lognormal(np.log(.28), .35)),
        ]
        for family, parameters in (("uniform", (.15, .25)),
                                   ("lognormal", (GUESS.mu, GUESS.sigma))):
            with self.subTest(family=family):
                trials, labels, _ = generate(TRUTH, COUNTS, (.08, 0.),
                                             GuessGenerator(family, parameters), seed=107)
                result = fit_em(trials, settings, bounds, starts=starts,
                                max_iterations=18, tolerance=1e-3)
                best = result.best
                self.assertIsNotNone(best)
                self.assertIn(best.status, {"converged", "iteration limit reached"})
                self.assertEqual(len(result.attempts), len(starts))
                for attempt in result.attempts:
                    self.assertTrue(np.all(np.diff(attempt.history) >= -1e-7))
                est = best.estimate
                self.assertAlmostEqual(est.ddm.delta_t0, TRUTH.delta_t0, delta=.035)
                self.assertAlmostEqual(est.ddm.drift, TRUTH.drift, delta=.55)
                self.assertAlmostEqual(est.ddm.a_speed, TRUTH.a_speed, delta=.18)
                self.assertAlmostEqual(est.ddm.a_accuracy, TRUTH.a_accuracy, delta=.22)
                self.assertAlmostEqual(est.guess.median, .20, delta=.035)
                self.assertAlmostEqual(est.rates[0], labels[trials.condition == "speed"].mean(),
                                       delta=.035)
                self.assertLess(est.rates[1], .05)
                if family == "lognormal":
                    self.assertAlmostEqual(est.guess.sigma, GUESS.sigma, delta=.08)
                    direct = fit_direct(trials, settings, bounds, starts=starts)
                    self.assertIsNotNone(direct.best)
                    self.assertAlmostEqual(direct.best.log_likelihood, best.log_likelihood,
                                           delta=.10)


if __name__ == "__main__":
    unittest.main()
