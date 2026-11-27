import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from ddm_project.ddm import NULL, simulate_clean, validate_trials
from ddm_project.dutilh import WIDE_WINDOW, load_trials, predict, prepare, simulate_null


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


if __name__ == "__main__":
    unittest.main()
