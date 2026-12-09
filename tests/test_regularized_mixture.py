from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
from scipy.special import xlog1py, xlogy

from ddm_project.adaptive_mixture import (
    AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, Lognormal, default_starts, fit_direct,
)
from ddm_project.adaptive_optimization import coordinate_probe
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.adaptive_study import dataset, generated_specs, provenance, run_job
from ddm_project.ddm import NULL, POSITIVE_CONTROL, SolverSettings
from ddm_project.regularized_mixture import (
    BetaPrior, MAPAttempt, MAPLikelihood, MixturePrior, NormalPrior, Objective,
    fit_map, rate_maximizer, select_map, shape_update,
)


SETTINGS = SolverSettings(dt=.002, horizon=8.)
BOUNDS = AdaptiveBounds(
    ddm=((1.2, 1.8), (.85, 1.2), (1.2, 1.7), (.25, .35), (.29, .39)),
    rates=((0., .3), (0., .2)),
    mu=(np.log(.16), np.log(.26)), sigma=(.08, .4))
PRIOR = MixturePrior((BetaPrior(1, 9), BetaPrior(1, 19)),
                     NormalPrior(np.log(.25), .40), NormalPrior(.35, .15))


class PriorTests(unittest.TestCase):
    def test_beta_endpoints(self):
        self.assertEqual(BetaPrior().log_density(0), 0)
        self.assertEqual(BetaPrior().log_density(1), 0)
        self.assertEqual(BetaPrior(1, 19).log_density(0), 0)
        self.assertEqual(BetaPrior(1, 19).log_density(1), -np.inf)
        self.assertEqual(BetaPrior(2, 1).log_density(0), -np.inf)
        self.assertEqual(BetaPrior(.5, 2).log_density(0), np.inf)
        self.assertEqual(BetaPrior(2, .5).log_density(1), np.inf)
        self.assertEqual(BetaPrior(2, 2).log_density(0, (0, 0), normalized=True), 0)
        self.assertEqual(BetaPrior().log_density(.6, (0, .5)), -np.inf)

    def test_truncated_normalizers(self):
        for prior in (BetaPrior(), BetaPrior(1, 9), BetaPrior(2, .8)):
            for bounds in ((0., .5), (.12, .87)):
                integral, _ = quad(lambda rate: np.exp(prior.log_density(rate, bounds, normalized=True)),
                                   *bounds)
                self.assertAlmostEqual(integral, 1)
        for prior, bounds in ((PRIOR.location, BOUNDS.mu), (PRIOR.scale, BOUNDS.sigma)):
            integral, _ = quad(lambda value: np.exp(prior.kernel(value) + prior.log_normalizer(bounds)),
                               *bounds)
            self.assertAlmostEqual(integral, 1)

    def test_rate_update_matches_analytical_and_grid(self):
        self.assertAlmostEqual(rate_maximizer(3, 7, BetaPrior(1, 9)), 3 / 18)
        self.assertAlmostEqual(rate_maximizer(8, 2, BetaPrior(), (.1, .5)), .5)
        self.assertAlmostEqual(rate_maximizer(0, 12, BetaPrior(1, 39)), 0)
        self.assertAlmostEqual(rate_maximizer(20, 0, BetaPrior(3, 1)), 1)
        self.assertAlmostEqual(rate_maximizer(0, 0, previous=.31), .31)
        self.assertAlmostEqual(rate_maximizer(0, 0, BetaPrior(.7, 1), (.2, .8)), .2)
        self.assertAlmostEqual(rate_maximizer(0, 0, BetaPrior(1, .7), (.2, .8)), .8)
        self.assertEqual(rate_maximizer(0, 20, BetaPrior(.5, 1)), 0)
        for g, d, p, bounds in [(0, 0, BetaPrior(.4, .8), (.1, .9)),
                                 (0, 9, BetaPrior(1, 2), (.1, .9)),
                                 (3, 7, BetaPrior(2, 9), (.1, .9))]:
            def score(rate):
                return xlogy(g + p.alpha - 1, rate) + xlog1py(d + p.beta - 1, -rate)

            selected = rate_maximizer(g, d, p, bounds)
            self.assertGreaterEqual(score(selected), score(np.linspace(*bounds, 201)).max() - 1e-12)
        with self.assertRaisesRegex(ValueError, "singular Beta endpoint"):
            MixturePrior((BetaPrior(.5, 2), BetaPrior())).validate_for_fit(BOUNDS)

    def test_shape_update_increases_weighted_objective(self):
        rt = np.log([.17, .19, .25, .42])
        weights = np.array([1., .4, .2, 0.])
        previous = Lognormal(-1.5, .25)

        def score(guess):
            return (weights @ guess.log_joint_from_log_rt(rt)
                    + PRIOR.location.kernel(guess.mu) + PRIOR.scale.kernel(guess.sigma))

        updated = shape_update(rt, weights, previous, PRIOR, BOUNDS)
        self.assertGreater(score(updated), score(previous))
        self.assertEqual(shape_update(rt, np.zeros_like(weights), previous, PRIOR, BOUNDS),
                         PRIOR.shape_mode(BOUNDS))


class MAPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, _, _ = generate(POSITIVE_CONTROL, {"speed": 24, "accuracy": 24},
                                    (.15, 0.), GuessGenerator("uniform", (.17, .24)),
                                    seed=4202, settings=SETTINGS)
        cls.mixture = AdaptiveLikelihood(cls.trials, SETTINGS)

    def make_start(self):
        return next(default_starts(self.mixture, BOUNDS))

    def test_flat_prior_score_and_powell_reproduce_original(self):
        start = self.make_start()
        uniform = MAPLikelihood(self.mixture, BOUNDS)
        scores = uniform.evaluate(start)
        self.assertEqual(scores.log_prior, 0.)
        self.assertEqual(scores.map_objective, self.mixture.log_likelihood(start))
        normalized = MAPLikelihood(self.mixture, BOUNDS, normalized=True).evaluate(start)
        self.assertAlmostEqual(normalized.map_objective - scores.map_objective,
                               MixturePrior().log_normalizer(BOUNDS))
        legacy = fit_direct(self.trials, SETTINGS, BOUNDS, starts=[start]).attempts[0]
        fit = fit_map(self.trials, SETTINGS, BOUNDS, starts=[start]).attempts[0]
        self.assertAlmostEqual(legacy.log_likelihood, fit.scores.log_likelihood, places=7)
        np.testing.assert_allclose(legacy.estimate.vector(), fit.estimate.vector(), atol=1e-7, rtol=0)

    def test_zero_weight_and_condition_posteriors(self):
        trials, _, _ = generate(NULL, {"speed": 14, "accuracy": 14},
                                (0., 0.), GuessGenerator("uniform", (.17, .24)),
                                seed=4203, settings=SETTINGS)
        mixture = AdaptiveLikelihood(trials, SETTINGS)
        zero = AdaptiveParameters(NULL, (0., 0.), PRIOR.shape_mode(BOUNDS))
        fitted = MAPLikelihood(mixture, BOUNDS, PRIOR).evaluate(zero)
        self.assertEqual(fitted.log_likelihood, mixture.ddm.log_likelihood(NULL))
        self.assertEqual(fitted.log_prior, 0.)
        np.testing.assert_array_equal(mixture.responsibilities(zero)[1], 0.)
        # An inactive DDM component can be skipped even for a very long RT.
        trials.loc[trials.condition == "speed", "rt_s"] = 12.
        mixture = AdaptiveLikelihood(trials, SETTINGS)
        all_guesses = replace(zero, rates=(1., 0.))
        bounds = replace(BOUNDS, rates=((1., 1.), (0., 0.)))
        self.assertTrue(np.isfinite(MAPLikelihood(mixture, bounds, PRIOR).evaluate(all_guesses).map_objective))
        np.testing.assert_array_equal(mixture.responsibilities(all_guesses)[1], mixture.condition == 0)

    def test_nested_selection_uses_map_objective_and_profiles_shape(self):
        start = self.make_start()
        adaptive = MAPAttempt(start, start, Objective(5., -2.), True, "terminated", .5, 100)
        nested = replace(adaptive, scores=Objective(4., 0.))
        self.assertEqual(select_map([adaptive], nested).selected, "nested")
        self.assertEqual(select_map([replace(adaptive, scores=Objective(5., 0.))], nested).selected,
                         "adaptive")
        trials, _, _ = generate(NULL, {"speed": 20, "accuracy": 20},
                                (0., 0.), GuessGenerator("uniform", (.17, .24)),
                                seed=4204, settings=SETTINGS)
        fit = fit_map(trials, SETTINGS, BOUNDS, PRIOR, starts=[])
        self.assertEqual(fit.selected, "nested")
        self.assertEqual(fit.best.estimate.rates, (0., 0.))
        self.assertEqual(fit.best.estimate.guess, PRIOR.shape_mode(BOUNDS))
        self.assertEqual(fit.best.scores.log_likelihood, fit.best.scores.map_objective)

    def test_map_em_accepted_history_is_monotonic(self):
        fit = fit_map(self.trials, SETTINGS, BOUNDS, PRIOR, starts=[self.make_start()], method="em",
                      em_options={"max_iterations": 4})
        attempt = fit.attempts[0]
        self.assertGreaterEqual(len(attempt.history), 2)
        self.assertTrue((np.diff(attempt.history) >= 0).all())
        self.assertEqual(attempt.history[-1], attempt.scores.map_objective)

    def test_probe_measures_gain_independently_of_termination(self):
        start = self.make_start()
        model = MAPLikelihood(self.mixture, BOUNDS, PRIOR)
        summary = SimpleNamespace(estimate=start, log_likelihood=model.evaluate(start).map_objective,
                                  success=True)
        probe = coordinate_probe(self.mixture, BOUNDS, summary,
                                 objective=lambda estimate: model.evaluate(estimate).map_objective,
                                 multiscale=True)
        self.assertGreater(probe["gain"], 0.)
        self.assertGreater(probe["evaluations"], 0)


class MAPCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.clean = {"truth": {}, "counts": {"speed": 12, "accuracy": 12},
                      "rates": [0, 0], "distribution": {"family": "uniform", "parameters": [.17, .24]}}
        self.contaminated = dict(self.clean, truth={"t0_accuracy": .34}, rates=[.15, 0])
        self.plan = {"seed": 4282, "replicates": {"calibration": 1, "evaluation": 1},
                     "calibration_scenarios": [self.clean],
                     "evaluation_scenarios": [self.contaminated]}

    def test_separate_configs(self):
        (_, calibration), (_, evaluation) = generated_specs(self.plan)
        _, labels, g = dataset(calibration)[:3]
        self.assertFalse(labels.any())
        self.assertEqual(g["rates"]["speed"], 0)
        trials, _, g, _ = dataset(evaluation)
        self.assertEqual(g["rates"]["speed"], .15)
        self.assertAlmostEqual(g["parameters"]["t0_accuracy"] - g["parameters"]["t0_speed"], .04)
        self.assertTrue(trials.equals(dataset(evaluation)[0]))
        self.assertFalse(dataset(calibration)[0].equals(trials))
        with self.assertRaisesRegex(ValueError, "clean null"):
            generated_specs(dict(self.plan, calibration_scenarios=[self.contaminated]))

    def test_map_resume_and_identity(self):
        spec = generated_specs(self.plan)[0][1]
        config = {"method": "map", "settings": {"dt": .002, "horizon": 8.},
                  "bounds": {"rates": [[0, 0], [0, 0]], "ddm": BOUNDS.ddm},
                  "prior": {"rates": [[1, 19], [1, 39]]}, "probe": False}
        source = provenance()
        from ddm_project.regularized_study import fit_powell_start

        def interrupted(model, start):
            if call.call_count == 2:
                raise RuntimeError("simulated interruption")
            return fit_powell_start(model, start)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            with patch("ddm_project.regularized_study.fit_powell_start", side_effect=interrupted) as call:
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    run_job((spec, config, path, source))
            partial = json.loads(path.read_text())
            self.assertFalse(partial["complete"])
            self.assertEqual(len(partial["attempts"]), 1)
            with patch("ddm_project.regularized_study.fit_powell_start", wraps=fit_powell_start) as call:
                _, first = run_job((spec, config, path, source))
                self.assertEqual(call.call_count, 2)
                _, second = run_job((spec, config, path, source))
                self.assertEqual(call.call_count, 2)
            self.assertEqual(first["map_objective"], second["map_objective"])
            self.assertEqual(first["estimate"], second["estimate"])
            complete = json.loads(path.read_text())
            self.assertEqual(complete["attempts"][0], partial["attempts"][0])
            self.assertEqual(len(complete["attempts"]), 3)
            for changed_spec, changed_config, changed_source in (
                    (dict(spec, seed=4283), config, source),
                    (spec, dict(config, prior={}), source),
                    (spec, config, dict(source, threads={})),
                    (spec, config, dict(source, source={}))):
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    run_job((changed_spec, changed_config, path, changed_source))


if __name__ == "__main__":
    unittest.main()
