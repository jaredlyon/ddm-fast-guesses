"""Re-evaluate completed results against the original objective and frozen data."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters
from ddm_project.adaptive_pilot import COMMON_WINDOW
from ddm_project.adaptive_study import NAMES, dataset, digest
from ddm_project.ddm import DDMParameters, SolverSettings
from ddm_project.mixture import MixtureLikelihood


def verify():
    root = Path(__file__).resolve().parents[2]
    checkpoints = root / "archive/records/optimization"
    pilot = root / "results/adaptive_mixture/pilot"
    counts = Counter()
    for directory in ("pilot", "sensitivity", "tiny"):
        for path in sorted((checkpoints / directory).glob("*/*.json")):
            data = json.loads(path.read_text())
            assert data["identity"]["source"] == digest(data["provenance"]["source"]), path
            assert data["identity"]["config"] == digest(data["configuration"]), path
            assert data["identity"]["dataset"] == digest([
                data["observations"], data["labels"], data["generation"]]), path
            if "path" in data["dataset"]:
                trials, labels, _, _ = dataset({"path": str(pilot / Path(data["dataset"]["path"]).name)})
                assert data["observations"] == trials.to_dict("records"), path
                assert data["labels"] == labels.tolist(), path
            if not data["complete"]:
                counts[directory, "incomplete"] += 1
                continue
            summary, config = data["summary"], data["configuration"]
            counts[directory, summary["state"]] += 1
            for attempt in data["attempts"]:
                for stage in attempt["stages"]:
                    assert np.all(np.diff(stage["history"]) >= -1.0001e-7), path
            if summary["state"] == "failed":
                continue
            trials = pd.DataFrame(data["observations"])
            settings = SolverSettings(**config.get("settings", {}))
            bounds = AdaptiveBounds(**config.get("bounds", {}))
            reference = data["reference"]
            model = AdaptiveLikelihood(trials, settings)
            if reference["estimate"] is not None:
                estimate = AdaptiveParameters.from_vector(reference["estimate"])
                assert model.log_likelihood(estimate) == model.ddm.log_likelihood(estimate.ddm), path
                assert abs(model.log_likelihood(estimate) - reference["log_likelihood"]) < 1e-9, path
            parameters = summary["estimate"]
            if config["method"] == "matched_uniform":
                model = MixtureLikelihood(trials, COMMON_WINDOW, settings)
                ddm = DDMParameters(*(parameters[name] for name in NAMES[:5]))
                rates = tuple(parameters[name] for name in NAMES[5:7])
                actual = model.log_likelihood(ddm, rates)
                posterior = model.guess_posterior(ddm, rates)
                values = np.r_[[parameters[name] for name in NAMES[:5]], rates]
            else:
                values = np.array([parameters[name] for name in NAMES])
                estimate = AdaptiveParameters.from_vector(values)
                actual = model.log_likelihood(estimate)
                posterior = model.responsibilities(estimate)[1]
            box = bounds.array()[:len(values)]
            assert np.allclose(values, np.clip(values, *box.T), atol=1e-12, rtol=0), path
            assert abs(actual - summary["log_likelihood"]) < 1e-8, path
            np.testing.assert_allclose(posterior, summary["posterior"], atol=1e-12, rtol=0)
    if not counts:
        raise ValueError(f"No optimization checkpoint records under {checkpoints}")
    for (directory, state), count in sorted(counts.items()):
        print(directory, state, count)


if __name__ == "__main__":
    verify()
