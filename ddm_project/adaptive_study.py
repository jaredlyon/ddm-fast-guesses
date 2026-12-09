"""Checkpointed optimization studies for frozen pilot data and deterministic simulations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from dataclasses import asdict
from fcntl import flock, LOCK_EX
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from .adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, default_starts
from .adaptive_optimization import Search, coordinate_probe, mle_candidate, production_starts, staged_search
from .adaptive_pilot import (COMMON_WINDOW, bound_hits, classification, distribution_summary, frozen,
                             checkpoint)
from .adaptive_simulation import GuessGenerator, generate
from .ddm import CONDITIONS, DDMParameters, SolverSettings
from .mixture import MixtureLikelihood, fit_direct as uniform_direct
from .mle import PARAMETER_NAMES
from .regularized_study import finish_m42, input_artifact

NAMES = (*PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")


def plain(value):
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return plain(value.item())
    return None if isinstance(value, float) and not np.isfinite(value) else value


def digest(value):
    return sha256(json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def provenance():
    return {"source": {path.name: sha256(path.read_bytes()).hexdigest()
                       for path in sorted(Path(__file__).parent.glob("*.py"))},
            "environment": {package: version(package)
                            for package in ("numpy", "scipy", "pandas", "pyddm")},
            "python": platform.python_version(), "platform": platform.platform(),
            "threads": {name: os.environ.get(name) for name in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def planned_pilot(directory):
    paths = sorted(directory.glob("*.json"))
    if len(paths) != 12:
        raise ValueError("Expected the 12 original pilot checkpoints")
    priority = ["clean", "greater", "lognormal", "gamma", "separated", "partial"]
    return sorted(paths, key=lambda p: (priority.index(p.stem.split("-")[0]), p.stem))


def dataset(spec):
    if "path" in spec:
        cell = json.loads(Path(spec["path"]).read_text())
        trials = pd.DataFrame(cell["observations"])
        if sha256(trials.to_csv(index=False).encode()).hexdigest() != cell["dataset_sha256"]:
            raise ValueError(f"Original observation checksum mismatch for {spec['path']}")
        return trials, np.array(cell["is_guess"], dtype=bool), cell["generation"], cell["fits"]
    phase, index, replicate = spec["phase"], spec["index"], spec["replicate"]
    truth = DDMParameters(**spec["truth"])
    trials, labels, generation = generate(
        truth, spec["counts"], spec["rates"], GuessGenerator(**spec["distribution"]),
        seed=[spec["seed"], ("calibration", "evaluation").index(phase), index, replicate],
        settings=SolverSettings(**spec.get("generation_settings", {})))
    return trials, labels, generation, {}


def reuse_mle(historical, key, settings, bounds):
    record = historical.get(key)
    if record is None or settings != SolverSettings() or bounds.ddm != AdaptiveBounds().ddm:
        return None
    values = [record["estimates"][key] for key in PARAMETER_NAMES] if record["estimates"] else None
    return (values, record["status"], record["success"], 0)


def fit_state(score, success):
    if score is None or not np.isfinite(score):
        return "failed"
    return "converged" if success else "finite_incumbent"


def metrics(estimate, score, success, trials, labels, truth, model, bounds, reference):
    values = estimate.vector()
    posterior = model.responsibilities(estimate)[1]
    return {"state": fit_state(score, success), "log_likelihood": score,
            "gain_over_nested": None if reference is None else score - reference,
            "estimate": dict(zip(NAMES, values)),
            "bound_hits": bound_hits(values, bounds.array(), NAMES),
            "delta_t0_ms": 1000 * estimate.ddm.delta_t0,
            "delta_a": values[2] - values[1],
            "ddm_errors": dict(zip(PARAMETER_NAMES, values[:5] -
                                   np.array([getattr(truth, name) for name in PARAMETER_NAMES]))),
            "t0_error_ms": 1000 * (estimate.ddm.delta_t0 - truth.delta_t0),
            "delta_a_error": values[2] - values[1] - (truth.a_accuracy - truth.a_speed),
            "distribution": distribution_summary(
                frozen(GuessGenerator("lognormal", (estimate.guess.mu, estimate.guess.sigma))),
                truth) if any(estimate.rates) else None,
            "posterior": posterior.tolist(), "classification": classification(posterior, labels)}


def run_job(job, *, reuse_root=None):
    spec, config, path, source = job
    identity = {"config": digest(config), "source": digest(source["source"]),
                "environment": digest({k: v for k, v in source.items() if k != "source"})}
    trials, labels, generation, historical = dataset(spec)
    artifact = input_artifact(spec, config, reuse_root=reuse_root)
    identity["dataset"] = digest([spec, trials.to_dict("records"), labels, generation, historical])
    identity["reused_fit"] = digest(artifact)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if path.exists():
            result = json.loads(path.read_text())
            if result["identity"] != identity:
                raise ValueError(f"Checkpoint identity mismatch at {path}")
            if result["complete"]:
                return path, result["summary"]
        else:
            result = {"identity": identity, "provenance": source, "configuration": config,
                      "dataset": spec, "generation": generation,
                      "labels": labels.tolist(), "observations": trials.to_dict("records"),
                      "attempts": [], "complete": False, "load_start": os.getloadavg()}
            checkpoint(path, plain(result))
        if config["method"] in {"map", "mle", "mle_trim250", "uniform_mle"}:
            summary = finish_m42(path, result, config, trials, labels, generation, historical, artifact)
            result.update(summary=summary, complete=True, load_finish=os.getloadavg())
            checkpoint(path, plain(result))
            return path, summary
        return finish_job(path, result, config, trials, labels, generation, historical)


def finish_job(path, result, config, trials, labels, generation, historical):
    settings = SolverSettings(**config.get("settings", {}))
    bounds = AdaptiveBounds(**config.get("bounds", {}))
    model = AdaptiveLikelihood(trials, settings)
    truth = DDMParameters(**generation["parameters"])
    method = config["method"]
    if method == "legacy_em" and "adaptive" in historical and not config.get("rerun", False):
        old = historical["adaptive"]
        legacy_bounds = AdaptiveBounds(**old["bounds"])
        expected_options = {"max_iterations": config["search"]["em_iterations"],
                            "tolerance": config["search"]["em_tolerance"]}
        if (old["options"] == expected_options and settings == SolverSettings()
                and digest(asdict(legacy_bounds)) == digest(asdict(bounds))):
            result["historical"] = old
    if "reference" not in result:
        nested, reference = mle_candidate(trials, model, bounds,
                                          reuse_mle(historical, "mle", settings, bounds))
        result["reference"] = reference
        if nested is not None:
            result["reference"]["delta_t0_ms"] = 1000 * nested.ddm.delta_t0
            result["reference"]["delta_a"] = nested.ddm.a_accuracy - nested.ddm.a_speed
        checkpoint(path, plain(result))
    reference = result["reference"]["log_likelihood"]
    nested_values = result["reference"]["estimate"]
    if "historical" in result:
        old = result["historical"]
        values = [old["estimates"][key] for key in NAMES]
        estimate = AdaptiveParameters.from_vector(values)
        summary = metrics(estimate, model.log_likelihood(estimate), old["success"],
                          trials, labels, truth, model, bounds, reference)
        summary.update(seconds=old["seconds"], reused=True, status=old["status"])
    elif method == "matched_uniform":
        started = perf_counter()
        fit = uniform_direct(trials, COMMON_WINDOW, settings, bounds.ddm, rate_bounds=bounds.rates)
        summary = {"state": fit_state(fit.log_likelihood, fit.success), "seconds": perf_counter() - started,
                   "status": fit.status, "log_likelihood": fit.log_likelihood,
                   "gain_over_nested": None if reference is None else fit.log_likelihood - reference,
                   "attempts": [asdict(a) for a in fit.attempts]}
        if fit.parameters is not None:
            posterior = MixtureLikelihood(trials, COMMON_WINDOW, settings).guess_posterior(
                fit.parameters, fit.guess_rates)
            summary.update(estimate={**asdict(fit.parameters), **dict(zip(NAMES[5:7], fit.guess_rates))},
                           delta_t0_ms=1000 * fit.delta_t0,
                           delta_a=fit.parameters.a_accuracy - fit.parameters.a_speed,
                           posterior=posterior.tolist(), classification=classification(posterior, labels))
    else:
        search = Search(method, **config.get("search", {}))
        if "starts" not in result:
            if method.startswith("legacy"):
                starts, init = list(default_starts(model, bounds)), {}
            else:
                nested = None if nested_values is None else AdaptiveParameters.from_vector(nested_values)
                starts, init = production_starts(trials, model, bounds, nested,
                                                 reuse_mle(historical, "mle_trim250", settings, bounds))
            result.update(starts=[s.vector().tolist() for s in starts], initialization=init)
            checkpoint(path, plain(result))
        for vector in result["starts"][len(result["attempts"]):]:
            start = AdaptiveParameters.from_vector(vector)
            stages, best = next(staged_search(trials, model, bounds, search, [start]))
            attempt = {"stages": [asdict(stage) for stage in stages], "result": None}
            if best is not None:
                attempt["result"] = metrics(best.estimate, best.log_likelihood, best.success,
                                            trials, labels, truth, model, bounds, reference)
                attempt["result"]["status"] = best.status
                if config.get("probe", False):
                    attempt["coordinate_probe"] = coordinate_probe(model, bounds, best)
            result["attempts"].append(attempt)
            checkpoint(path, plain(result))
        finite = [a["result"] for a in result["attempts"] if a["result"] is not None]
        summary = dict(max(finite, key=lambda r: r["log_likelihood"], default={"state": "failed"}))
        stages = [stage for a in result["attempts"] for stage in a["stages"]]
        summary["optimizer_terminated_successfully"] = summary["state"] == "converged"
        if finite:
            best_attempt = max((a for a in result["attempts"] if a["result"] is not None),
                               key=lambda a: a["result"]["log_likelihood"])
            if "coordinate_probe" in best_attempt:
                summary["coordinate_probe"] = best_attempt["coordinate_probe"]
        result["adaptive_incumbent"] = dict(summary)
        nested_is_feasible = nested_values is not None and all(pair[0] == 0 for pair in bounds.rates)
        if nested_is_feasible and (not finite or reference >= summary["log_likelihood"] - 1e-7):
            nested_estimate = AdaptiveParameters.from_vector(nested_values)
            summary = metrics(nested_estimate, reference, result["reference"]["success"],
                              trials, labels, truth, model, bounds, reference)
            summary.update(state="nested_fallback", status=result["reference"]["status"],
                           selected="nested", optimizer_terminated_successfully=result["reference"]["success"])
        else:
            summary["selected"] = "adaptive" if finite else "failed"
        summary.update(seconds=sum(a["seconds"] for a in stages),
                       observed_evaluations=sum(a["observed_evaluations"] for a in stages),
                       weighted_evaluations=sum(
                           sum(o["evaluations"] for o in a["optimizations"]) for a in stages if a["trace"]),
                       responsibility_evaluations=sum(len(a["trace"]) for a in stages),
                       weighted_seconds=sum(t["weighted_seconds"] for a in stages for t in a["trace"]))
    result.update(summary=summary, complete=True, load_finish=os.getloadavg())
    checkpoint(path, plain(result))
    return path, summary


def generated_specs(plan):
    phases = ("calibration", "evaluation")
    if "scenarios" in plan:
        if any(f"{phase}_scenarios" in plan for phase in phases):
            raise ValueError("Choose either shared historical scenarios or separate phase scenarios")
        scenarios = dict.fromkeys(phases, plan["scenarios"])
    else:
        scenarios = {phase: plan.get(f"{phase}_scenarios", []) for phase in phases}
        for phase in phases:
            if plan["replicates"][phase] and not scenarios[phase]:
                raise ValueError(f"{phase} replicates require explicit scenario specifications")
        for scenario in scenarios["calibration"]:
            if any(scenario["rates"]) or DDMParameters(**scenario["truth"]).delta_t0 != 0:
                raise ValueError("Calibration scenarios must be clean null datasets")
    return [
        (f"{phase}-{i:03d}-{r:04d}", dict(scenario, seed=plan["seed"], phase=phase,
                                          index=i, replicate=r))
        for phase in phases
        for i, scenario in enumerate(scenarios[phase])
        for r in range(plan["replicates"][phase])
    ]


def run(plan, output, workers, *, pilot_dir=None, reuse_root=None):
    source = provenance()
    jobs = []
    if "pilot" in plan:
        directory = pilot_dir if pilot_dir is not None else Path(plan["pilot"])
        dataset_specs = [(p.stem, {"path": str(p.resolve())}) for p in planned_pilot(directory)]
    else:
        dataset_specs = generated_specs(plan)
    for name, spec in dataset_specs:
        for config in plan["optimizers"]:
            if "datasets" in config and name not in config["datasets"]:
                continue
            configuration_id = f"{config['method']}-{digest(config)[:16]}"
            jobs.append((spec, config, output / configuration_id / f"{name}.json", source))
    fit_job = partial(run_job, reuse_root=reuse_root)
    if workers == 1:
        for job in jobs:
            print_result(fit_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(fit_job, jobs):
                print_result(result)


def print_result(result):
    path, summary = result
    print(path.parent.name, path.stem, summary["state"], round(summary["seconds"], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--pilot-dir", type=Path, help="Location of the frozen pilot cells")
    parser.add_argument("--reuse-root", type=Path, help="Root containing the archived optimization fit directories")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between one and eight")
    run(json.loads(args.plan.read_text()), args.output, args.workers,
        pilot_dir=args.pilot_dir, reuse_root=args.reuse_root)


if __name__ == "__main__":
    main()
