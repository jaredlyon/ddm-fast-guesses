import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters
from ddm_project.ddm import DDMLikelihood, ddm_parameters
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior, nested_attempt, select_map
from experiments.empirical_analysis.data import load
from experiments.empirical_analysis.fit import configuration
from experiments.adaptive_mixture.replicated.runner import log_density, read, write


class EmpiricalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, cls.manifest = load()
        cls.data = data
        cls.trials = data.loc[data.participant == 1].reset_index(drop=True)

    def test_frozen_folds_partition_trials(self):
        self.assertEqual(len(self.data), self.manifest["selected_rows"])
        for (pp, condition), group in self.data.groupby(["participant", "condition"]):
            counts = group.fold.value_counts()
            self.assertEqual(set(counts.index), {0, 1, 2})
            self.assertLessEqual(counts.max() - counts.min(), 1, (pp, condition))

    def test_equal_drifts_preserve_joint_density_and_prior(self):
        _, settings, params_bounds, config = configuration()
        bounds = replace(params_bounds, free_drift=True)
        vector = [1.3, 1.1, 1.6, .26, .34, .04, .02, -1.4, .35]
        for method in ("adaptive_flat", "beta_1_9", "combined_9"):
            method_config = config[method]
            free_vector = [*vector, vector[0]]
            np.testing.assert_array_equal(
                log_density(self.trials, method_config, vector, settings),
                log_density(self.trials, method_config, free_vector, settings))
            free = AdaptiveParameters.from_vector(free_vector)
            prior = MixturePrior.from_config(method_config["prior"])
            model = MAPLikelihood(AdaptiveLikelihood(self.trials, settings), bounds, prior)
            legacy = MAPLikelihood(AdaptiveLikelihood(self.trials, settings), params_bounds, prior)
            self.assertEqual(model.evaluate(free), legacy.evaluate(AdaptiveParameters.from_vector(vector)))

    def test_free_drift_uses_only_the_corresponding_choice_density(self):
        model = DDMLikelihood(self.trials)
        speed = self.trials.condition.eq("speed").to_numpy()
        params = [1.2, 1.1, 1.6, .12, .32]
        split = model.density(ddm_parameters([*params, .8]))
        ref_speed = model.density(ddm_parameters(params))
        ref_accuracy = model.density(ddm_parameters([.8, *params[1:]]))
        np.testing.assert_array_equal(split[speed], ref_speed[speed])
        np.testing.assert_array_equal(split[~speed], ref_accuracy[~speed])
        self.assertFalse(np.array_equal(split[~speed], ref_speed[~speed]))

    def test_exact_nested_candidate_on_free_model(self):
        bounds = AdaptiveBounds(free_drift=True)
        prior = MixturePrior.from_config(configuration()[-1]["combined_9"]["prior"])
        model = MAPLikelihood(AdaptiveLikelihood(self.trials), bounds, prior)
        vector = [1.3, 1.1, 1.6, .15, .34, .04, .02, -1.4, .35, 1.7]
        params = AdaptiveParameters.from_vector(vector)
        nested = nested_attempt(model, params, success=True, status="test")
        self.assertEqual(select_map([nested], nested).selected, "nested")
        self.assertEqual(nested.scores.log_prior, 0)
        self.assertEqual(nested.scores.log_likelihood, DDMLikelihood(self.trials).log_likelihood(params.ddm))

    def test_exact_heldout_support_and_checkpoint_identity(self):
        _, settings, _, config = configuration()
        held = self.trials.loc[self.trials.rt_s.lt(.25)]
        scores = log_density(held, config["trim250"], [1.3, 1.1, 1.6, .25, .4, 0., 0.], settings)
        self.assertGreater(len(scores), 0)
        self.assertTrue(np.isneginf(scores).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold.score.json"
            data = {"scores": ["-Infinity"]}
            identity = {"train": [4], "held": [8]}
            sha = write(path, identity, data)
            self.assertEqual(read(path, identity), (data, sha))
            with self.assertRaises(ValueError):
                read(path, {"train": [8], "held": [4]})
