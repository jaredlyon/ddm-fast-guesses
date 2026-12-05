import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult

from ddm_project.ddm import CONDITIONS, DDMLikelihood, NULL, POSITIVE_CONTROL, simulate_clean
from ddm_project.mixture import (
    FAST_WINDOW, OVERLAP_WINDOW, MixtureLikelihood, contaminate_trials,
    fit_em, fit_direct, fit_weighted_ddm, _maximize,
)
from ddm_project.mle import fit_mle


def clean_trials(n=500, seed=275):
    return simulate_clean(POSITIVE_CONTROL, dict.fromkeys(CONDITIONS, n),
                          np.random.default_rng(seed)).trials


class ContaminationTests(unittest.TestCase):
    def test_replacement_and_reproducibility(self):
        clean = clean_trials(n=2000)
        first = contaminate_trials(clean, np.random.default_rng(23))
        second = contaminate_trials(clean, np.random.default_rng(23))
        pd.testing.assert_frame_equal(first.trials, second.trials)
        np.testing.assert_array_equal(first.is_guess, second.is_guess)
        pd.testing.assert_series_equal(first.trials.condition, clean.condition)
        pd.testing.assert_frame_equal(first.trials.loc[~first.is_guess], clean.loc[~first.is_guess])
        self.assertEqual(set(first.trials), {"condition", "rt_s", "choice"})
        guesses = first.trials.loc[first.is_guess]
        self.assertTrue(guesses.condition.eq("speed").all())
        self.assertTrue(guesses.rt_s.between(*FAST_WINDOW).all())
        self.assertAlmostEqual(len(guesses) / 2000, .05, delta=.015)
        self.assertAlmostEqual(guesses.choice.mean(), .5, delta=.15)

    def test_zero_and_custom_rates(self):
        clean = clean_trials(n=30)
        zero = contaminate_trials(clean, np.random.default_rng(9), (0, 0))
        pd.testing.assert_frame_equal(zero.trials, clean)
        self.assertFalse(zero.is_guess.any())
        custom = contaminate_trials(clean, np.random.default_rng(9),
                                    {"accuracy": 1, "speed": 0}, OVERLAP_WINDOW)
        np.testing.assert_array_equal(custom.is_guess, clean.condition == "accuracy")
        self.assertTrue(custom.trials.loc[custom.is_guess, "rt_s"].between(*OVERLAP_WINDOW).all())


class MixtureTests(unittest.TestCase):
    def test_structural_zeros_and_fractional_responsibilities(self):
        trials = pd.DataFrame({"condition": "speed", "rt_s": [.150, .280, .45, .65],
                               "choice": [0, 1, 1, 0]})
        disjoint = MixtureLikelihood(trials)
        logs = disjoint.log_density(NULL, (.05, 0))
        self.assertAlmostEqual(np.exp(logs[0]), .05 / (2 * .1))
        self.assertEqual(logs[1], -np.inf)
        with self.assertRaisesRegex(ValueError, "zero mixture density"):
            disjoint.guess_posterior(NULL, (.05, 0))
        supported = MixtureLikelihood(trials.drop(index=1))
        np.testing.assert_array_equal(supported.guess_posterior(NULL, (.05, 0)), [1, 0, 0])
        self.assertEqual(supported.log_density(NULL, (0, 0))[0], -np.inf)
        overlapping = MixtureLikelihood(trials.iloc[2:], OVERLAP_WINDOW)
        density = overlapping.ddm.density(NULL)
        guess = .05 / (2 * (.500 - .330))
        np.testing.assert_allclose(np.exp(overlapping.log_density(NULL, (.05, 0))),
                                   .95 * density + [guess, 0])
        self.assertAlmostEqual(overlapping.guess_posterior(NULL, (.05, 0))[0],
                               guess / (.95 * density[0] + guess))
        self.assertAlmostEqual(np.exp(overlapping.log_density(NULL, (1, 0))[0]), guess / .05)
        self.assertEqual(overlapping.log_density(NULL, (1, 0))[1], -np.inf)

    def test_weighted_optimizer_ignores_zero_weight_rt_below_onset(self):
        clean = clean_trials()
        extra = pd.DataFrame({"condition": ["speed", "speed"], "rt_s": [.150, 500.],
                              "choice": [1, 1]})
        ddm = DDMLikelihood(pd.concat([extra, clean], ignore_index=True))
        weights = np.r_[0., 0., np.linspace(.25, 1., len(clean))]
        expected = weights[2:] @ DDMLikelihood(clean).log_density(POSITIVE_CONTROL)
        self.assertAlmostEqual(ddm.log_likelihood(POSITIVE_CONTROL, weights), expected)
        fit = fit_weighted_ddm(ddm, weights, POSITIVE_CONTROL)
        self.assertTrue(fit.success, fit)
        self.assertAlmostEqual(fit.parameters.t0_speed, .300, delta=.025)
        self.assertGreater(fit.parameters.t0_speed, .150)
        self.assertGreaterEqual(fit.log_likelihood, expected - 1e-8)
        self.assertFalse(fit_weighted_ddm(ddm, np.ones(len(weights)), POSITIVE_CONTROL).success)
        self.assertEqual(ddm.log_likelihood(POSITIVE_CONTROL, np.zeros(len(weights))), 0.)

    def test_zero_contamination_reduces_to_standard_mle(self):
        clean = clean_trials(n=300)
        model = MixtureLikelihood(clean)
        np.testing.assert_array_equal(model.log_density(POSITIVE_CONTROL, (0, 0)),
                                      model.ddm.log_density(POSITIVE_CONTROL))
        fit = fit_em(clean)
        self.assertTrue(fit.success, fit.status)
        self.assertEqual(fit.guess_rates, (0, 0))
        self.assertAlmostEqual(fit.log_likelihood, fit_mle(clean).log_likelihood, delta=.001)

    def test_local_retry_preserves_incumbent_and_keeps_improving_coordinates(self):
        initial = np.array([.5, .5])
        bounds = np.array([[0., 1.], [0., 1.]])

        def likelihood(values):
            return -abs(values[0] - .5) - abs(values[1] - .505)

        bad_fit = OptimizeResult(fun=.1, nfev=1, success=True, message="broad search")
        with patch("ddm_project.mixture.minimize", return_value=bad_fit):
            estimate, attempt = _maximize(likelihood, initial, bounds, retry_local=True)
        self.assertTrue(attempt.success)
        self.assertEqual(estimate[0], initial[0])
        self.assertAlmostEqual(estimate[1], .505, delta=1e-7)
        self.assertGreater(attempt.log_likelihood, likelihood(initial))

    def test_fast_guess_em_and_direct_recovery(self):
        contaminated = contaminate_trials(clean_trials(), np.random.default_rng(23))
        first_guess = np.flatnonzero(contaminated.is_guess)[0]
        contaminated.trials.iloc[first_guess, contaminated.trials.columns.get_loc("rt_s")] = .150
        fit = fit_em(contaminated.trials)
        self.assertTrue(fit.success, fit.status)
        self.assertAlmostEqual(fit.parameters.t0_speed, .300, delta=.02)
        self.assertAlmostEqual(fit.delta_t0, .040, delta=.02)
        self.assertAlmostEqual(fit.parameters.a_accuracy - fit.parameters.a_speed, .45, delta=.15)
        realized = contaminated.is_guess.sum() / 500
        self.assertAlmostEqual(fit.guess_rates[0], realized)
        self.assertAlmostEqual(fit.guess_rates[0], .05, delta=.025)
        self.assertEqual(fit.guess_rates[1], 0)
        posterior = MixtureLikelihood(contaminated.trials).guess_posterior(fit.parameters,
                                                                         fit.guess_rates)
        self.assertEqual(posterior[first_guess], 1)
        np.testing.assert_array_equal(posterior, contaminated.is_guess)
        for attempt in fit.attempts:
            self.assertTrue(np.all(np.diff(attempt.log_likelihood_history) >= -1e-7))
        trapped = next(attempt for attempt in fit.attempts if attempt.initial_rates == (0, 0))
        self.assertGreater(fit.log_likelihood, trapped.log_likelihood)
        direct = fit_direct(contaminated.trials)
        self.assertTrue(direct.success, direct.status)
        self.assertAlmostEqual(fit.log_likelihood, direct.log_likelihood, delta=.005)

    def test_em_reports_infeasible_start_and_iteration_limit(self):
        clean = clean_trials(n=100)
        result = fit_em(clean, starts=[(POSITIVE_CONTROL, (.05, .05))], max_iterations=1)
        self.assertFalse(result.success)
        self.assertEqual(result.status, "iteration limit reached")
        self.assertEqual(len(result.attempts[0].log_likelihood_history), 2)
        bad = clean.copy()
        bad.loc[bad.index[0], "rt_s"] = .100
        result = fit_em(bad, starts=[(POSITIVE_CONTROL, (.05, .05))])
        self.assertFalse(result.success)
        self.assertEqual(result.attempts[0].status, "initial mixture likelihood is not finite")
