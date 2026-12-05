"""Cross-initialize the original Milestone 4.1 constraint-sensitivity boxes."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from sys import argv

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, fit_direct
from ddm_project.adaptive_pilot import bound_hits, checkpoint
from ddm_project.mle import PARAMETER_NAMES


NAMES = (*PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")
TOLERANCE = 1e-7
OUTPUT = Path("m42-analysis/cross-initialized")


def feasible(values, bounds):
    return (values == np.clip(values, *bounds.array().T)).all()


def includes(outer, inner):
    outer, inner = outer.array(), inner.array()
    return ((outer[:, 0] <= inner[:, 0]) & (outer[:, 1] >= inner[:, 1])).all()


def box_name(changes):
    if "sigma" in changes:
        return f"scale_floor_{changes['sigma'][0]:.2f}"
    if "mu" in changes:
        return "median_cap_400ms"
    if "rates" in changes:
        return "rate_cap_0.15"
    return "scale_floor_0.08"


def run(name):
    paths = sorted([
        *Path("m41-sensitivity").glob(f"*/{name}.json"),
        *Path("m41-pilot").glob(f"direct-*/{name}.json"),
        *Path("m41-pilot").glob(f"legacy_direct-*/{name}.json"),
        *Path("m41-pilot").glob(f"em_direct-*/{name}.json"),
        *Path("m41-pilot").glob(f"direct_em-*/{name}.json"),
        Path(f"pilot/{name}.json"),
    ])
    code = [Path(__file__), *(Path("ddm_project") / f"{module}.py" for module in
                             ("adaptive_mixture", "adaptive_pilot", "ddm", "mixture", "mle"))]
    identity = {str(path): sha256(path.read_bytes()).hexdigest() for path in [*paths, *code]}
    output = OUTPUT / f"{name}.json"
    if output.exists():
        result = json.loads(output.read_text())
        if result["identity"] != identity:
            raise ValueError(f"Cross-initialization input identity changed for {name}")
        if result.get("complete"):
            return name
    else:
        result = {"identity": identity, "warm_starts": {}}

    source = json.loads(Path(f"pilot/{name}.json").read_text())
    trials = pd.DataFrame(source["observations"])
    if sha256(trials.to_csv(index=False).encode()).hexdigest() != source["dataset_sha256"]:
        raise ValueError(f"Observation checksum mismatch for {name}")
    model = AdaptiveLikelihood(trials)
    boxes, original, candidates = {}, {}, []

    def candidate(values, origin):
        params = AdaptiveParameters.from_vector(values)
        return {"estimate": params.vector().tolist(), "origin": origin,
                "log_likelihood": model.log_likelihood(params)}

    for path in paths:
        if path.parent.name == "pilot":
            continue
        old = json.loads(path.read_text())
        if old["observations"] != source["observations"]:
            raise ValueError(f"Inconsistent observations in {path}")
        changes = old["configuration"].get("bounds", {})
        key = box_name(changes)
        winner = candidate([old["summary"]["estimate"][p] for p in NAMES], str(path))
        if abs(winner["log_likelihood"] - old["summary"]["log_likelihood"]) > TOLERANCE:
            raise ValueError(f"Inconsistent stored likelihood in {path}")
        candidates.append(winner)
        if path.parent.name.startswith("direct-"):
            boxes[key], original[key] = AdaptiveBounds(**changes), winner
        nested = old["reference"]["estimate"]
        if nested is not None:
            candidates.append(candidate(nested, "ordinary_ddm"))
        for index, attempt in enumerate(old["attempts"]):
            if attempt["result"] is not None:
                values = [attempt["result"]["estimate"][p] for p in NAMES]
                candidates.append(candidate(values, f"{path} start {index + 1}"))

    # Use the best improving feasible vector from each source configuration.
    # Keep nested and all original candidates in the common selection pool.
    historical = list(candidates)
    for target, bounds in boxes.items():
        by_source = {}
        for item in historical:
            origin = item["origin"].split(" start ")[0]
            if (item["log_likelihood"] > original[target]["log_likelihood"] + TOLERANCE
                    and feasible(np.array(item["estimate"]), bounds)
                    and item["log_likelihood"] > by_source.get(origin, {}).get("log_likelihood", -np.inf)):
                by_source[origin] = item
        for start in sorted(by_source.values(), key=lambda item: -item["log_likelihood"]):
            key = target + ":" + sha256(np.array(start["estimate"]).tobytes()).hexdigest()[:16]
            if key not in result["warm_starts"]:
                fit = fit_direct(trials, bounds=bounds,
                                 starts=[AdaptiveParameters.from_vector(start["estimate"])])
                attempt = fit.attempts[0]
                result["warm_starts"][key] = {
                    "target": target, "initial": start, "candidate": (
                        None if fit.best is None else candidate(attempt.estimate.vector(), key)),
                    "success": attempt.success, "status": attempt.status, "seconds": attempt.seconds,
                    "evaluations": attempt.observed_evaluations,
                }
                checkpoint(output, result)
            warm = result["warm_starts"][key]["candidate"]
            if warm is not None:
                candidates.append(warm)

    # Reuse exact feasible candidates across boxes, even if Powell fails to
    # improve on them. This makes the selection pool common to all nested boxes.
    result["fits"] = {}
    for target, bounds in boxes.items():
        best = max((item for item in candidates if feasible(np.array(item["estimate"]), bounds)),
                   key=lambda item: item["log_likelihood"])
        values = best["estimate"]
        result["fits"][target] = {
            "bounds": bounds.array().tolist(), "original": original[target], "selected": best,
            "gain": best["log_likelihood"] - original[target]["log_likelihood"],
            "bound_hits": bound_hits(values, bounds.array(), NAMES),
            "delta_t0_ms": (values[4] - values[3]) * 1000, "delta_a": values[2] - values[1],
        }
    result["nested_inequalities"] = []
    for outer in boxes:
        for inner in boxes:
            if outer != inner and includes(boxes[outer], boxes[inner]):
                gap = (result["fits"][outer]["selected"]["log_likelihood"]
                       - result["fits"][inner]["selected"]["log_likelihood"])
                if gap < -TOLERANCE:
                    raise ValueError(f"{outer} trails its subset {inner} in {name} by {-gap:g}")
                result["nested_inequalities"].append({"outer": outer, "inner": inner, "gap": gap})
    result.update(complete=True, tolerance=TOLERANCE)
    checkpoint(output, result)
    return name


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = ("clean-40", "separated-00", "lognormal-00", "greater-00", "greater-40")
    with ProcessPoolExecutor(max_workers=int(argv[1]) if len(argv) > 1 else 1) as pool:
        for name in pool.map(run, datasets):
            print(f"{name} complete", flush=True)
