"""Probe observed-likelihood coordinates at Milestone 4 EM endpoints."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters
from ddm_project.adaptive_optimization import coordinate_probe
from ddm_project.mixture import _support_bounds
from ddm_project.mle import PARAMETER_NAMES


def main():
    root = Path(__file__).resolve().parents[2]
    output_path = root / "generated/optimization/historical-probes.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = []
    for path in sorted((root / "results/adaptive_mixture/pilot").glob("*.json")):
        cell = json.loads(path.read_text())
        adaptive = cell["fits"].get("adaptive")
        if not adaptive:
            continue
        model = AdaptiveLikelihood(pd.DataFrame(cell["observations"]))
        bounds = AdaptiveBounds()
        for i, rec in enumerate(adaptive["attempts"], start=1):
            if not rec["history"]:
                continue
            parameters = rec["estimate"]
            values = [parameters["ddm"][key] for key in PARAMETER_NAMES]
            values += [*parameters["rates"], parameters["guess"]["mu"], parameters["guess"]["sigma"]]
            estimate = AdaptiveParameters.from_vector(values)
            score = model.log_likelihood(estimate)
            ddm_weights, _ = model.responsibilities(estimate)
            support = _support_bounds(model.ddm, bounds.array()[:5], ddm_weights > 0)
            probe = coordinate_probe(model, bounds, SimpleNamespace(estimate=estimate, log_likelihood=score))
            output.append({"dataset": path.stem, "start": i, "status": rec["status"],
                           "recorded_gain": (None if len(rec["history"]) < 2
                                             else rec["history"][-1] - rec["history"][-2]),
                           "weighted_t0_ceiling": support[3:, 1].tolist(),
                           "t0_headroom_s": (support[3:, 1] - values[3:5]).tolist(),
                           "min_positive_ddm_weight": float(np.min(ddm_weights[ddm_weights > 0])),
                           "probe": probe})
    output_path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
