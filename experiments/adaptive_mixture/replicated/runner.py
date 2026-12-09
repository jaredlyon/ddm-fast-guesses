"""Run the frozen Milestone 4.3 grid with one worker and one reference per dataset."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import (
    AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, default_starts,
)
from ddm_project.adaptive_study import digest, plain, provenance
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.adaptive_pilot import bound_hits, frozen
from ddm_project.ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings, ddm_parameters
from ddm_project.mixture import MixtureLikelihood, fit_direct
from ddm_project.mle import PARAMETER_NAMES, fit_mle
from ddm_project.regularized_mixture import (
    MixturePrior, MAPLikelihood, NESTED_TOLERANCE, fit_powell_start, nested_attempt, select_map,
)
from ddm_project.regularized_study import (
    NEAR_GAP, PROBE_TOLERANCE, attempt_record, common_metrics, load_attempt, near_optimal,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
GENERATED = REPO / "generated/adaptive_mixture/replicated"
ARCHIVED = REPO / "archive/records/adaptive_mixture/replicated"
PLAN = ROOT / "plan.json"
COLUMNS = ["condition", "rt_s", "choice"]
NAMES = (*PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class Dataset:
    phase: str
    n: int
    scenario: str
    contrast_ms: int
    replicate: int

    @property
    def key(self):
        return f"{self.phase}/n{self.n}/{self.scenario}-{self.contrast_ms:02}-{self.replicate:03}"


def load_plan():
    raw = PLAN.read_bytes()
    expected = (ROOT / "PLAN.sha256").read_text().split()[0]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Frozen experiment plan hash mismatch")
    return json.loads(raw), expected


def grid(plan, phase, sizes=None):
    for n in plan["sizes"] if sizes is None else sizes:
        if phase == "preflight":
            cells, reps = plan["preflight"]["cells"], 1
        elif phase == "calibration":
            cells, reps = [("clean", 0)], plan["calibration_repetitions"]
        elif phase == "evaluation":
            cells = [(s, d) for s in plan["scenarios"] for d in plan["contrasts_ms"]]
            reps = plan["evaluation_repetitions"]
        else:
            raise ValueError(f"Unknown phase {phase}")
        for scenario, contrast in cells:
            for repeat in range(reps):
                yield Dataset(phase, n, scenario, contrast, repeat)


def methods(plan, spec):
    result = plan["primary"].copy()
    if spec.phase != "evaluation" or spec.replicate < plan["secondary"]["evaluation_first_repetitions"]:
        result["fixed_broad"] = plan["secondary"]["fixed_broad"]
    return result


def seed_for(plan, spec, holdout=False):
    domain = ({"preflight": "preflight_holdout", "evaluation": "holdout"}[spec.phase]
              if holdout else spec.phase)
    return [plan["seed"], plan["seed_domains"][domain], spec.n,
            list(plan["scenarios"]).index(spec.scenario), spec.contrast_ms, spec.replicate]


def fit_settings(plan):
    config = plan["fit"]
    bounds = AdaptiveBounds(config["ddm_bounds"], config["rate_bounds"], **config["shape_bounds"])
    return SolverSettings(**config["settings"]), bounds


def source_record(plan_hash):
    return {**provenance(), "plan_sha256": plan_hash,
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "interpreter": sys.executable}


def write(path, identity, payload):
    body = plain({"identity": identity, "payload": payload})
    checksum = digest(body)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({**body, "sha256": checksum}, allow_nan=False,
                               separators=(",", ":")) + "\n")
    temp.replace(path)
    return checksum


def read(path, identity=None):
    body = json.loads(path.read_text())
    checksum = body.pop("sha256")
    if digest(body) != checksum:
        raise ValueError(f"Checkpoint checksum mismatch at {path}")
    if identity is not None and body["identity"] != plain(identity):
        raise ValueError(f"Checkpoint identity mismatch at {path}")
    return body["payload"], checksum


def observations(path, plan, spec, identity, *, holdout=False):
    kind = "holdout" if holdout else "training"
    seed = seed_for(plan, spec, holdout)
    identity = {**identity, "kind": kind, "seed": seed}
    if path.exists():
        result, checksum = read(path, identity)
    else:
        settings, _ = fit_settings(plan)
        count = plan["heldout_per_condition"] if holdout else spec.n
        truth = DDMParameters(**{**plan["truth"], "t0_accuracy": (300 + spec.contrast_ms) / 1000})
        scenario = plan["scenarios"][spec.scenario]
        trials, labels, generation = generate(
            truth, dict.fromkeys(CONDITIONS, count), scenario["rates"],
            GuessGenerator(**scenario["distribution"]), seed=seed, settings=settings,
        )
        rows = trials[COLUMNS].values.tolist()
        result = {"observations": rows, "labels": labels, "generation": generation,
                  "observations_sha256": digest(rows)}
        checksum = write(path, identity, result)
    return (pd.DataFrame(result["observations"], columns=COLUMNS),
            np.asarray(result["labels"], dtype=bool), result, checksum)


def mle_record(trials, settings, bounds):
    started = perf_counter()
    details = {}
    fit = fit_mle(trials, settings, bounds.ddm, diagnostics=details, free_drift=bounds.free_drift)
    return plain({"estimate": None if fit.parameters is None else list(asdict(fit.parameters).values()),
                  "log_likelihood": fit.log_likelihood, "success": fit.success, "status": fit.status,
                  "likelihood_rows": len(trials), "seconds": perf_counter() - started,
                  "effective_bounds": fit.bounds, "details": details,
                  "attempts": [asdict(a) for a in fit.attempts],
                  "evaluations": sum(a.evaluations for a in fit.attempts)})


def ordinary_reference(path, data_identity, trials, settings, bounds):
    identity = {**data_identity, "role": "ordinary_reference",
                "settings": asdict(settings), "ddm_bounds": bounds.ddm}
    if path.exists():
        return read(path, identity)
    result = mle_record(trials, settings, bounds)
    return result, write(path, identity, result)


def adaptive_record(path, identity, trials, config, reference, settings, bounds):
    started = perf_counter()
    mixture = AdaptiveLikelihood(trials, settings)
    prior = MixturePrior.from_config(config["prior"])
    prior.validate_for_fit(bounds)
    model = MAPLikelihood(mixture, bounds, prior)
    if path.exists():
        result, checksum = read(path, identity)
        if result["complete"]:
            return result, checksum
    else:
        starts = [start.vector().tolist() for start in default_starts(mixture, bounds)]
        if len(starts) != 3:
            raise ValueError("Milestone 4.3 requires the three archived starts")
        estimate = reference["estimate"]
        ordinary = None if estimate is None else AdaptiveParameters(
            ddm_parameters(estimate), (0., 0.), prior.shape_mode(bounds))
        nested = nested_attempt(model, ordinary, success=reference["success"], status=reference["status"])
        nested_info = None if nested is None else plain(attempt_record(nested, model))
        if nested is not None and not np.isclose(
                nested.scores.log_likelihood, reference["log_likelihood"], atol=1e-7, rtol=0):
            raise ValueError("Adaptive nested likelihood disagrees with ordinary reference")
        result = {"complete": False, "starts": starts, "attempts": [],
                  "nested_candidate": nested_info, "initialization_seconds": perf_counter() - started}
        write(path, identity, result)
    for start in result["starts"][len(result["attempts"]):]:
        attempt = fit_powell_start(model, AdaptiveParameters.from_vector(start))
        result["attempts"].append(plain(attempt_record(attempt, model)))
        write(path, identity, result)
    attempts = [load_attempt(record) for record in result["attempts"]]
    nested_info = result["nested_candidate"]
    nested = None if nested_info is None else load_attempt(nested_info)
    selection = select_map(attempts, nested)
    best = selection.best
    incumbent = select_map(attempts, None).best
    selected_record = None if best is None else attempt_record(best, model, probe=True)
    incumbent_record = selected_record
    if selection.selected == "nested" and incumbent is not None:
        incumbent_record = attempt_record(incumbent, model, probe=True)
    neighborhood = [*result["attempts"], *([nested_info] if nested_info is not None else [])]
    probes = [record["coordinate_probe"] for record in (selected_record, incumbent_record)
              if record is not None]
    if selected_record is incumbent_record:
        probes = probes[:1]
    result.update(complete=True, selected=selection.selected, winner=selected_record,
                  adaptive_incumbent=incumbent_record if incumbent is not None else None,
                  search_seconds=sum(attempt.seconds for attempt in attempts),
                  likelihood_evaluations=sum(attempt.observed_evaluations for attempt in attempts),
                  probe_seconds=sum(probe["seconds"] for probe in probes),
                  probe_evaluations=sum(probe["evaluations"] for probe in probes),
                  near_optimal=None if best is None else near_optimal(neighborhood, best.scores.map_objective))
    result = plain(result)
    return result, write(path, identity, result)


def uniform_record(trials, config, reference, settings, bounds):
    started = perf_counter()
    details = {}
    window = config["window"]
    fit = fit_direct(trials, window, settings, bounds.ddm, rate_bounds=bounds.rates,
                     diagnostics=details, free_drift=bounds.free_drift)
    elapsed = perf_counter() - started
    init = details["initialization_seconds"]
    model = MixtureLikelihood(trials, window, settings)
    def with_rates(ddm, rates):
        return [*ddm[:5], *rates, *ddm[5:]]
    estimate = None if fit.parameters is None else with_rates(
        list(asdict(fit.parameters).values()), fit.guess_rates)
    incumbent = None if estimate is None else {
        "estimate": estimate, "log_likelihood": fit.log_likelihood, "success": fit.success,
        "status": fit.status, "posterior": model.guess_posterior(fit.parameters, fit.guess_rates),
    }
    nested = None
    if reference["estimate"] is not None:
        ddm = ddm_parameters(reference["estimate"])
        rates = (0., 0.)
        ll = model.log_likelihood(ddm, rates)
        if not np.isclose(ll, reference["log_likelihood"], atol=1e-7, rtol=0):
            raise ValueError("Fixed-uniform nested likelihood disagrees with ordinary reference")
        nested = {"estimate": with_rates(reference["estimate"], rates), "log_likelihood": ll,
                  "success": reference["success"], "status": reference["status"],
                  "posterior": model.guess_posterior(ddm, rates)}
    select_nested = nested is not None and nested["log_likelihood"] >= fit.log_likelihood - NESTED_TOLERANCE
    winner = nested if select_nested else incumbent
    near = None
    if winner is not None:
        scores = [(a.log_likelihood, candidate["estimate"])
                  for a, candidate in zip(fit.attempts, details["candidates"])]
        if nested is not None:
            scores.append((nested["log_likelihood"], nested["estimate"]))
        vectors = np.array([values for ll, values in scores if np.isfinite(ll)
                            and winner["log_likelihood"] - ll <= NEAR_GAP + NESTED_TOLERANCE])
        posteriors = [model.guess_posterior(ddm_parameters([*v[:5], *v[7:]]), v[5:7]) for v in vectors]
        near = {"count": len(vectors), "gap": NEAR_GAP,
                "parameter_ranges": dict(zip((*NAMES[:7], "drift_accuracy"), np.ptp(vectors, axis=0))),
                "delta_t0_range_ms": 1000 * np.ptp(vectors[:, 4] - vectors[:, 3]),
                "delta_a_range": np.ptp(vectors[:, 2] - vectors[:, 1]),
                "max_trial_posterior_range": np.ptp(posteriors, axis=0).max()}
    return {"complete": True, "winner": winner, "selected": "nested" if select_nested else
            "failed" if winner is None else "estimator", "nested_candidate": nested,
            "uniform_incumbent": incumbent, "attempts": [asdict(attempt) for attempt in fit.attempts],
            "details": details, "initialization_seconds": elapsed if init is None else init,
            "search_seconds": 0. if init is None else elapsed - init, "near_optimal": near,
            "likelihood_evaluations": sum(attempt.evaluations for attempt in fit.attempts)}


def baseline_record(trials, config, reference, settings, bounds):
    trimmed = config["method"] == "trimmed"
    keep = trials.rt_s >= config.get("cutoff_s", 0.)
    result = mle_record(trials.loc[keep], settings, bounds) if trimmed else reference
    fit = result.copy()
    estimate = fit["estimate"]
    fit["estimate"] = None if estimate is None else [*estimate[:5], 0., 0., *estimate[5:]]
    fit["posterior"] = (~keep).to_numpy(dtype=float)
    init = result["details"]["initialization_seconds"] if trimmed else 0.
    return {"complete": True, "winner": None if estimate is None else fit,
            "selected": "failed" if estimate is None else "estimator", "attempts": result["attempts"],
            "initialization_seconds": init, "search_seconds": result["seconds"] - init if trimmed else 0.,
            "likelihood_evaluations": result["evaluations"] if trimmed else 0,
            "likelihood_rows": result["likelihood_rows"], "details": result["details"]}


def fit_method(path, identity, trials, config, reference, settings, bounds):
    if config["method"] == "map":
        return adaptive_record(path, identity, trials, config, reference, settings, bounds)
    if path.exists():
        return read(path, identity)
    if config["method"] == "uniform":
        fit = uniform_record(trials, config, reference, settings, bounds)
    else:
        fit = baseline_record(trials, config, reference, settings, bounds)
    fit = plain(fit)
    return fit, write(path, identity, fit)


def log_density(trials, config, values, settings):
    if config["method"] == "uniform":
        return MixtureLikelihood(trials, config["window"], settings).log_density(
            ddm_parameters([*values[:5], *values[7:]]), values[5:7])
    if config["method"] == "map":
        return np.logaddexp(*AdaptiveLikelihood(trials, settings).components(
            AdaptiveParameters.from_vector(values)))
    return DDMLikelihood(trials, settings).log_density(ddm_parameters([*values[:5], *values[7:]]))


def score_holdout(trials, config, values, settings):
    started = perf_counter()
    logp = log_density(trials, config, values, settings)
    if np.isnan(logp).any() or np.isposinf(logp).any():
        raise ValueError("Invalid predictive log density")
    zeros = int(np.isneginf(logp).sum())
    return {"n": len(logp), "zero_density_trials": zeros,
            "log_likelihood": "-Infinity" if zeros else float(logp.sum()),
            "finite_log_likelihood_sum": float(logp[np.isfinite(logp)].sum()),
            "seconds": perf_counter() - started}


def diagnostics(fit, reference, config, trials, labels, generation, heldout, settings, bounds):
    winner = fit["winner"]
    summary = {key: fit.get(key, 0) for key in (
        "selected", "initialization_seconds", "search_seconds", "likelihood_evaluations",
        "probe_seconds", "probe_evaluations")}
    summary.update(attempts=len(fit["attempts"]), finite_starts=sum(
        attempt["log_likelihood"] is not None for attempt in fit["attempts"]),
        successful_starts=sum(attempt["success"] for attempt in fit["attempts"]),
        state=("failed" if winner is None else
               "optimizer_terminated" if winner["success"] else "finite_incumbent"),
        reference_seconds=reference["seconds"],
        reference_evaluations=reference["evaluations"],
        unresolved_reference=reference["estimate"] is None,
        likelihood_rows=fit.get("likelihood_rows", len(trials)),
        near_optimal=fit.get("near_optimal"))
    if winner is None:
        summary["status"] = "no finite candidate"
        return summary
    values = winner["estimate"]
    rates = values[5:7]
    mixture = config["method"] in {"uniform", "map"}
    family = "uniform" if config["method"] == "uniform" else "lognormal"
    dist = frozen(GuessGenerator(family, config["window"] if family == "uniform" else values[7:])) if mixture and any(rates) else None
    summary.update(common_metrics(values[:5], rates, winner["posterior"], trials, labels, generation, dist))
    if config["method"] == "map":
        summary["estimate"].update(zip(NAMES[7:], values[7:]))
    if config["method"] == "trimmed":
        # The trim rule is a classifier, whereas the fitted DDM has no rate parameter.
        summary["excluded_rates"] = {c: float((trials.loc[trials.condition == c, "rt_s"] <
                                                config["cutoff_s"]).mean()) for c in CONDITIONS}
    ll = winner["log_likelihood"]
    nested_ll = reference["log_likelihood"]
    summary.update(log_likelihood=ll, log_prior=winner.get("log_prior"),
                   map_objective=winner.get("map_objective"), status=winner["status"],
                   optimizer_terminated_successfully=winner["success"],
                   likelihood_gain_over_nested=ll - nested_ll if mixture and nested_ll is not None else None,
                   inactive_components=dict(zip(CONDITIONS, [rate == 0 for rate in rates])) if mixture else None,
                   bound_hits=bound_hits(values, bounds.array(), NAMES),
                   coordinate_probe=winner.get("coordinate_probe"),
                   incumbent_probe=(fit.get("adaptive_incumbent") or {}).get("coordinate_probe"),
                   heldout=None if heldout is None else score_holdout(heldout, config, values, settings))
    return summary


def run_dataset(root, plan, source, spec):
    directory = root / spec.key
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"dataset": asdict(spec), "provenance_sha256": digest(source)}
    with (directory / "dataset.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        return process_dataset(directory, plan, spec, identity)


def process_dataset(directory, plan, spec, identity):
    settings, bounds = fit_settings(plan)
    trials, labels, training, _ = observations(directory / "training.json", plan, spec, identity)
    data_identity = {**identity, "training_sha256": training["observations_sha256"]}
    reference, reference_sha = ordinary_reference(
        directory / "reference.json", data_identity, trials, settings, bounds)
    fits = {}
    for label, config in methods(plan, spec).items():
        fit_identity = {**data_identity, "configuration": config, "method": label}
        if config["method"] != "trimmed":
            fit_identity["reference_sha256"] = reference_sha
        fits[label] = fit_method(directory / f"{label}.fit.json", fit_identity,
                                 trials, config, reference, settings, bounds)
    # Evaluation observations and labels enter only after all estimators have finished fitting.
    heldout, heldout_sha = None, None
    if spec.phase != "calibration":
        heldout, _, heldout_record, _ = observations(
            directory / "holdout.json", plan, spec, identity, holdout=True)
        heldout_sha = heldout_record["observations_sha256"]
    summaries = {}
    for label, config in methods(plan, spec).items():
        fit, fit_sha = fits[label]
        path = directory / f"{label}.result.json"
        result_identity = {**data_identity, "configuration": config, "method": label,
                           "fit_sha256": fit_sha, "holdout_sha256": heldout_sha}
        if path.exists():
            summaries[label], _ = read(path, result_identity)
        else:
            summaries[label] = diagnostics(fit, reference, config, trials, labels,
                                           training["generation"], heldout, settings, bounds)
            write(path, result_identity, summaries[label])
    return {"dataset": spec.key, "reference_seconds": reference["seconds"],
            "methods": {label: {key: row.get(key) for key in (
                "state", "selected", "initialization_seconds", "search_seconds", "probe_seconds",
                "likelihood_evaluations", "heldout", "near_optimal")} for label, row in summaries.items()}}


def verify_design(plan):
    settings, bounds = fit_settings(plan)
    if not np.array_equal(bounds.array(), AdaptiveBounds().array()) or settings != SolverSettings():
        raise ValueError("Fit settings differ from the archived defaults")
    if (plan["fit"]["additional_starts"] != 0 or plan["fit"]["nested_tolerance"] != NESTED_TOLERANCE
            or plan["fit"]["near_gap"] != NEAR_GAP or plan["fit"]["probe_tolerance"] != PROBE_TOLERANCE):
        raise ValueError("Unexpected search or selection configuration")
    archived = json.loads((REPO / "experiments/regularization/configs/independent-panel.json").read_text())
    priors = {row["label"]: row["prior"] for row in archived["optimizers"] if "prior" in row}
    for name in ("beta_1_9", "combined_9"):
        if plan["primary"][name]["prior"] != priors[name]:
            raise ValueError(f"Prior changed for {name}")
    for name in ("lognormal", "gamma"):
        matched = next(row for row in archived["evaluation_scenarios"] if row["label"].startswith(name))
        if plan["scenarios"][name]["distribution"] != matched["distribution"]:
            raise ValueError(f"Generating distribution changed for {name}")
    counts, obs = {}, []
    for phase in ("preflight", "calibration", "evaluation"):
        specs = list(grid(plan, phase))
        counts[phase] = {"datasets": len(specs), "primary_fits": 6 * len(specs),
                         "secondary_fits": sum(len(methods(plan, spec)) - 6 for spec in specs)}
        obs.extend(tuple(seed_for(plan, spec)) for spec in specs)
        obs.extend(tuple(seed_for(plan, spec, True)) for spec in specs if phase != "calibration")
        if len({spec.key for spec in specs}) != len(specs):
            raise ValueError("Duplicate dataset paths")
    if counts != {"preflight": {"datasets": 8, "primary_fits": 48, "secondary_fits": 8},
                  "calibration": {"datasets": 400, "primary_fits": 2400, "secondary_fits": 400},
                  "evaluation": {"datasets": 480, "primary_fits": 2880, "secondary_fits": 120}}:
        raise ValueError(f"Unexpected design counts {counts}")
    seed_ids = {tuple(np.random.SeedSequence(seed).generate_state(4)) for seed in obs}
    if len(seed_ids) != len(obs):
        raise ValueError("Seed collision")
    return {"phases": counts, "distinct_training_and_holdout_seed_streams": len(seed_ids),
            "heldout_trials_per_evaluation_condition": plan["heldout_per_condition"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("design", "preflight", "calibration", "evaluation", "stage"))
    parser.add_argument("--n", type=int, choices=(100, 400))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=GENERATED / "checkpoints")
    args = parser.parse_args()
    plan, plan_hash = load_plan()
    design = verify_design(plan)
    if args.phase == "design":
        print(json.dumps(design, indent=2))
        return
    if any(os.environ.get(name) != "1" for name in THREADS):
        parser.error("Set all three numerical thread variables to 1")
    if not 1 <= args.workers <= min(plan["preflight"]["worker_limit"], len(os.sched_getaffinity(0))):
        parser.error("Worker count exceeds the preflight limit or CPU affinity")
    if args.phase == "stage" and args.n is None:
        parser.error("Choose one sample size for a stage")
    source = source_record(plan_hash)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "provenance.json"
    if path.exists():
        read(path, source)
    else:
        write(path, source, design)
    phases = ("calibration", "evaluation") if args.phase == "stage" else (args.phase,)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase in phases:
            futures = [pool.submit(run_dataset, args.output, plan, source, spec)
                       for spec in grid(plan, phase, [args.n] if args.n is not None else None)]
            try:
                for future in as_completed(futures):
                    result = future.result()
                    print(json.dumps(plain(result), separators=(",", ":")), flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


if __name__ == "__main__":
    main()
