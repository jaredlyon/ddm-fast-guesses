from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, fit_direct, fit_em
from ddm_project.adaptive_optimization import Search, mle_candidate, production_starts, staged_search
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.adaptive_study import dataset, fit_state, provenance, run, run_job
from ddm_project.ddm import POSITIVE_CONTROL, SolverSettings


SETTINGS = SolverSettings(dt=.002, horizon=8.)
BOUNDS = AdaptiveBounds(
    ddm=((1.2, 1.8), (.85, 1.2), (1.2, 1.7), (.25, .35), (.29, .39)),
    rates=((0., .25), (0., 0.)),
    mu=(np.log(.15), np.log(.25)), sigma=(.08, .35))


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, _, _ = generate(POSITIVE_CONTROL, {"speed": 40, "accuracy": 40},
                                    (.15, 0.), GuessGenerator("uniform", (.16, .22)),
                                    seed=4141, settings=SETTINGS)
        cls.model = AdaptiveLikelihood(cls.trials, SETTINGS)
        cls.nested, cls.reference = mle_candidate(cls.trials, cls.model, BOUNDS)
        cls.starts, cls.initialization = production_starts(cls.trials, cls.model, BOUNDS, cls.nested)

    def test_production_initialization(self):
        self.assertEqual(len(self.starts), 3)
        self.assertEqual(self.initialization["trim_threshold_s"], .250)
        self.assertLess(self.initialization["retained"], len(self.trials))
        for start in self.starts:
            values = start.vector()
            np.testing.assert_array_equal(values, np.clip(values, *BOUNDS.array().T))
            self.assertGreater(start.rates[0], 0.)
            self.assertEqual(start.rates[1], 0.)
            self.assertTrue(np.isfinite(self.model.log_likelihood(start)))

    def test_nested_likelihood_exact(self):
        self.assertIsNone(self.nested)  # Early contaminants make the chosen DDM bounds infeasible.
        self.assertEqual(self.reference["log_likelihood"], -np.inf)
        retained = self.trials.loc[self.trials.rt_s >= .250]
        model = AdaptiveLikelihood(retained, SETTINGS)
        nested, reference = mle_candidate(retained, model, BOUNDS)
        self.assertEqual(nested.rates, (0., 0.))
        self.assertEqual(reference["log_likelihood"], model.ddm.log_likelihood(nested.ddm))

    def test_direct_reproducibly_converges(self):
        fits = [fit_direct(self.trials, SETTINGS, BOUNDS, starts=self.starts[1:2]).best
                for _ in range(2)]
        self.assertTrue(all(f.success for f in fits))
        self.assertEqual(fits[0].estimate, fits[1].estimate)
        self.assertEqual(fits[0].optimizations, fits[1].optimizations)
        best = fits[0]
        self.assertGreater(best.log_likelihood, self.reference["log_likelihood"])
        np.testing.assert_array_equal(best.estimate.vector(),
                                      np.clip(best.estimate.vector(), *BOUNDS.array().T))
        self.assertEqual(best.estimate.rates[1], 0.)

    def test_hybrids_preserve_incumbent_and_em_monotonicity(self):
        for method, em_stage in (("em_direct", 0), ("direct_em", 1)):
            stages, best = next(staged_search(
                self.trials, self.model, BOUNDS, Search(method, em_iterations=2), self.starts[1:2]))
            self.assertGreaterEqual(best.log_likelihood, stages[0].log_likelihood)
            self.assertEqual(len(stages), 2)
            self.assertGreaterEqual(len(stages[em_stage].history), 2)
            self.assertTrue(np.all(np.diff(stages[em_stage].history) >= -1e-7))
            self.assertGreater(sum(t["weighted_seconds"] for t in stages[em_stage].trace), 0.)

    def test_em_converges_on_separated_data(self):
        bounds = replace(BOUNDS, mu=(np.log(.17), np.log(.21)), sigma=(.08, .10))
        starts, _ = production_starts(self.trials, self.model, bounds, self.nested)
        best = fit_em(self.trials, SETTINGS, bounds, starts=starts[1:2],
                      max_iterations=12, tolerance=1e-5).best
        self.assertTrue(best.success, best.status)
        self.assertGreaterEqual(len(best.history), 2)
        self.assertTrue(np.all(np.diff(best.history) >= -1e-7))

    def test_state_definitions(self):
        self.assertEqual(fit_state(3., True), "converged")
        self.assertEqual(fit_state(3., False), "finite_incumbent")
        self.assertEqual(fit_state(-np.inf, False), "failed")


class CheckpointTests(unittest.TestCase):
    def test_reuses_frozen_shared_drift_em_fit(self):
        root = Path(__file__).resolve().parents[1]
        pilot = root / "results/adaptive_mixture/pilot/clean-40.json"
        plan = root / "experiments/optimization/configs/pilot.json"
        config = json.loads(plan.read_text())["optimizers"][0]
        saved = json.loads(pilot.read_text())["fits"]["adaptive"]
        self.assertNotIn("free_drift", saved["bounds"])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "fit.json"
            _, summary = run_job(({"path": str(pilot)}, config, path, provenance()))
        self.assertTrue(summary["reused"])
        self.assertAlmostEqual(summary["log_likelihood"], saved["log_likelihood"], places=8)

    def test_resume_and_configuration_safety(self):
        scenario = {"truth": {}, "counts": {"speed": 12, "accuracy": 12},
                    "rates": [.1, 0.], "distribution": {"family": "gamma", "parameters": [20, .0114]}}
        first = {"method": "legacy_em", "settings": {"dt": .002, "horizon": 8.},
                 "search": {"em_iterations": 1}, "bounds": {"rates": [[0, 0], [0, 0]]}}
        spec = dict(scenario, seed=421, phase="calibration", index=0, replicate=0)
        plan = {"seed": 421, "scenarios": [scenario],
                "replicates": {"calibration": 1, "evaluation": 0}, "optimizers": [first]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run(plan, root, 1)
            path, = root.glob("*/*.json")
            record = json.loads(path.read_text())
            self.assertEqual(len(record["attempts"]), 3)
            record["complete"] = False
            record["attempts"] = record["attempts"][:1]
            path.write_text(json.dumps(record))
            from ddm_project.adaptive_study import staged_search as original
            with patch("ddm_project.adaptive_study.staged_search", wraps=original) as staged:
                run(plan, root, 1)
                self.assertEqual(staged.call_count, 2)
                run(plan, root, 1)
                self.assertEqual(staged.call_count, 2)
            second = dict(first, search={"em_iterations": 2})
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                run_job((spec, second, path, record["provenance"]))
            other_source = {**record["provenance"], "source": {"changed.py": "changed"}}
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                run_job((spec, first, path, other_source))
            run(dict(plan, optimizers=[second]), root, 1)
            self.assertEqual(len(list(root.glob("*/*.json"))), 2)
        calibration, *_ = dataset(spec)
        evaluation, *_ = dataset(dict(spec, phase="evaluation"))
        self.assertFalse(calibration.equals(evaluation))


if __name__ == "__main__":
    unittest.main()
