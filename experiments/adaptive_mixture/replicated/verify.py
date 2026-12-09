"""Audit checkpoint identity, numerical replay and preflight timing against the frozen plan."""

import argparse
import json
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.ddm import CONDITIONS, DDMParameters, DDMLikelihood
from ddm_project.mixture import MixtureLikelihood
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior, NESTED_TOLERANCE, select_map
from ddm_project.regularized_study import load_attempt
from experiments.adaptive_mixture.replicated import runner
from tools.evidence import checksum


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def close(left, right, detail):
    require(np.allclose(left, right, atol=1e-7, rtol=0), f"{detail}: replay discrepancy")


def verify_data(path, base, plan, spec, holdout=False):
    seed = runner.seed_for(plan, spec, holdout)
    data, _ = runner.read(path, {**base, "kind": "holdout" if holdout else "training", "seed": seed})
    records = data["observations"]
    require(runner.digest(records) == data["observations_sha256"], f"{path}: bad observations hash")
    settings, _ = runner.fit_settings(plan)
    truth = DDMParameters(**{**plan["truth"], "t0_accuracy": (300 + spec.contrast_ms) / 1000})
    n = plan["heldout_per_condition"] if holdout else spec.n
    scenario = plan["scenarios"][spec.scenario]
    fresh, labels, generation = generate(truth, dict.fromkeys(CONDITIONS, n), scenario["rates"],
                                         GuessGenerator(**scenario["distribution"]), seed=seed,
                                         settings=settings)
    trials = pd.DataFrame(records, columns=runner.COLUMNS)
    require(trials.equals(fresh), f"{path}: regeneration mismatch")
    require(np.array_equal(data["labels"], labels), f"{path}: label regeneration mismatch")
    require(runner.plain(generation) == data["generation"], f"{path}: inconsistent simulator provenance")
    return trials, data["observations_sha256"]


def verify_candidate(config, fit, reference, summary, trials, heldout, settings, bounds, detail):
    require(fit["complete"], f"{detail}: incomplete fit")
    require(fit["selected"] == summary["selected"], f"{detail}: selected fit changed")
    winner = fit["winner"]
    method = config["method"]
    if method == "map":
        require(len(fit["attempts"]) == len(fit["starts"]) == 3, f"{detail}: wrong adaptive start count")
        model = MAPLikelihood(AdaptiveLikelihood(trials, settings), bounds, MixturePrior.from_config(config["prior"]))
        for candidate in (*fit["attempts"], fit["nested_candidate"]):
            if candidate is None or candidate["map_objective"] is None:
                continue
            estimate = AdaptiveParameters.from_vector(candidate["estimate"])
            score = model.evaluate(estimate)
            close([score.log_likelihood, score.log_prior, score.map_objective],
                  [candidate["log_likelihood"], candidate["log_prior"], candidate["map_objective"]], detail)
            close(model.model.responsibilities(estimate)[1], candidate["posterior"], detail)
        nested = None if fit["nested_candidate"] is None else load_attempt(fit["nested_candidate"])
        selection = select_map([load_attempt(a) for a in fit["attempts"]], nested)
        require(selection.selected == fit["selected"], f"{detail}: MAP selection mismatch")
        if winner is not None:
            close(selection.best.estimate.vector(), winner["estimate"], detail)
    elif method == "uniform":
        incumbent, nested = fit["uniform_incumbent"], fit["nested_candidate"]
        if nested is not None:
            select_nested = (incumbent is None or nested["log_likelihood"] >=
                             incumbent["log_likelihood"] - NESTED_TOLERANCE)
            require((fit["selected"] == "nested") == select_nested, f"{detail}: wrong uniform selection")
        model = MixtureLikelihood(trials, config["window"], settings)
        for attempt, candidate in zip(fit["attempts"], fit["details"]["candidates"]):
            if attempt["log_likelihood"] is not None:
                values = candidate["estimate"]
                close(model.log_likelihood(DDMParameters(*values[:5]), values[5:7]),
                      attempt["log_likelihood"], detail)
    data = trials.loc[trials.rt_s >= config["cutoff_s"]] if method == "trimmed" else trials
    if method in {"mle", "trimmed"} and fit["attempts"]:
        model = DDMLikelihood(data, settings)
        require(len(fit["attempts"]) == len(fit["details"]["candidates"]),
                f"{detail}: missing ordinary MLE start candidate")
        for attempt, candidate in zip(fit["attempts"], fit["details"]["candidates"]):
            if attempt["log_likelihood"] is not None:
                close(model.log_likelihood(DDMParameters(**candidate["estimate"])),
                      attempt["log_likelihood"], detail)
    if winner is None:
        require(summary["state"] == "failed", f"{detail}: missing failure status")
        return
    values = winner["estimate"]
    close(runner.log_density(data, config, values, settings).sum(), winner["log_likelihood"], detail)
    close(winner["log_likelihood"], summary["log_likelihood"], detail)
    require(len(winner["posterior"]) == len(trials), f"{detail}: bad posterior length")
    if method == "map":
        posterior = model.model.responsibilities(AdaptiveParameters.from_vector(values))[1]
        close(posterior, summary["posterior"], detail)
    elif method == "uniform":
        posterior = model.guess_posterior(DDMParameters(*values[:5]), values[5:7])
        close(posterior, summary["posterior"], detail)
    if method in {"map", "uniform"} and reference["log_likelihood"] is not None:
        close(summary["likelihood_gain_over_nested"], winner["log_likelihood"] - reference["log_likelihood"],
              detail)
    if heldout is not None:
        replay = runner.score_holdout(heldout, config, values, settings)
        archived = summary["heldout"]
        require(replay["zero_density_trials"] == archived["zero_density_trials"],
                f"{detail}: zero-density mismatch")
        if replay["zero_density_trials"]:
            require(archived["log_likelihood"] == "-Infinity", f"{detail}: lost -Infinity")
        else:
            close(replay["log_likelihood"], archived["log_likelihood"], detail)
        close(replay["finite_log_likelihood_sum"], archived["finite_log_likelihood_sum"], detail)


def audit(output, plan, source, spec):
    directory = output / spec.key
    base = {"dataset": asdict(spec), "provenance_sha256": runner.digest(source)}
    trials, train_sha = verify_data(directory / "training.json", base, plan, spec)
    data = {**base, "training_sha256": train_sha}
    settings, bounds = runner.fit_settings(plan)
    reference, reference_sha = runner.read(directory / "reference.json", {
        **data, "role": "ordinary_reference", "settings": asdict(settings), "ddm_bounds": bounds.ddm,
    })
    if reference["estimate"] is not None:
        close(DDMLikelihood(trials, settings).log_likelihood(DDMParameters(*reference["estimate"])),
              reference["log_likelihood"], f"{spec.key} reference")
    heldout, holdout_sha = None, None
    if spec.phase != "calibration":
        heldout, holdout_sha = verify_data(directory / "holdout.json", base, plan, spec, holdout=True)
        require(train_sha != holdout_sha, f"{spec.key}: reused held-out observations")
    matches = runner.methods(plan, spec)
    for name in ("fit", "result"):
        observed = {path.name.removesuffix(f".{name}.json") for path in directory.glob(f"*.{name}.json")}
        require(observed == set(matches), f"{spec.key}: incomplete or unexpected {name} files")
    summaries = {}
    for label, config in matches.items():
        fit_identity = {**data, "configuration": config, "method": label}
        if config["method"] != "trimmed":
            fit_identity["reference_sha256"] = reference_sha
        fit, fit_sha = runner.read(directory / f"{label}.fit.json", fit_identity)
        result, _ = runner.read(directory / f"{label}.result.json", {
            **data, "configuration": config, "method": label, "fit_sha256": fit_sha, "holdout_sha256": holdout_sha,
        })
        verify_candidate(config, fit, reference, result, trials, heldout, settings, bounds, f"{spec.key} {label}")
        summaries[label] = result
    return reference, summaries


def verify_inherited(store):
    checked = 0
    for line in (runner.ROOT / "INHERITED.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        require(checksum(store / expected) == expected, f"{relative}: inherited file changed")
        checked += 1
    return checked


def timing_record(plan, spec, reference, summaries):
    timings = {"dataset": spec.key, "phase": spec.phase, "n": spec.n, "scenario": spec.scenario,
               "contrast_ms": spec.contrast_ms, "replicate": spec.replicate,
               "reference_seconds": reference["seconds"],
               "reference_initialization_seconds": reference["details"]["initialization_seconds"]}
    for key in ("initialization_seconds", "search_seconds", "probe_seconds", "predictive_seconds"):
        for group in ("primary", "secondary"):
            timings[f"{group}_{key}"] = sum(
                (row.get("heldout") or {}).get("seconds", 0.) if key == "predictive_seconds" else row[key]
                for label, row in summaries.items() if (label in plan["primary"]) == (group == "primary"))
    timings["primary_total_seconds"] = reference["seconds"] + sum(timings[f"primary_{key}"] for key in (
        "initialization_seconds", "search_seconds", "probe_seconds", "predictive_seconds"))
    timings["secondary_total_seconds"] = sum(timings[f"secondary_{key}"] for key in (
        "initialization_seconds", "search_seconds", "probe_seconds", "predictive_seconds"))
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "stage"))
    parser.add_argument("--n", type=int, choices=(100, 400))
    parser.add_argument("--output", type=Path, default=runner.ARCHIVED / "checkpoints")
    parser.add_argument("--store", type=Path, help="Verify the archived source identity using these SHA-256 objects")
    args = parser.parse_args()
    plan, plan_sha = runner.load_plan()
    provenance = args.output / "provenance.json"
    if args.store is None:
        source = runner.source_record(plan_sha)
        inherited = None
    else:
        source = json.loads(provenance.read_text())["identity"]
        require(source["plan_sha256"] == plan_sha, "Archived plan hash mismatch")
        for expected in [*source["source"].values(), source["runner_sha256"]]:
            require(checksum(args.store / expected) == expected, f"Archived source mismatch: {expected}")
        inherited = verify_inherited(args.store)
    runner.read(provenance, source)
    if args.phase == "stage" and args.n is None:
        parser.error("Stage verification needs one sample size")
    phases = ("calibration", "evaluation") if args.phase == "stage" else ("preflight",)
    sizes = plan["sizes"] if args.n is None else [args.n]
    timings, issues = [], []
    evidence = {"phase": args.phase, "plan_sha256": plan_sha, "provenance_sha256": runner.digest(source),
                "inherited_files_verified": inherited, "datasets": 0, "fits": 0, "complete_failures": [],
                "selected_finite_incumbents": 0, "nested": 0, "optimizer_terminated": 0}
    for phase in phases:
        for spec in runner.grid(plan, phase, sizes):
            reference, summaries = audit(args.output, plan, source, spec)
            timings.append(timing_record(plan, spec, reference, summaries))
            evidence["datasets"] += 1
            evidence["fits"] += len(summaries)
            for name, summary in summaries.items():
                if summary["state"] == "failed":
                    evidence["complete_failures"].append({"dataset": spec.key, "method": name})
                evidence["selected_finite_incumbents"] += summary["state"] == "finite_incumbent"
                evidence["nested"] += summary["selected"] == "nested"
                evidence["optimizer_terminated"] += summary["state"] == "optimizer_terminated"
    budget = {}
    for n in sizes:
        rows = [row for row in timings if row["n"] == n]
        primary = mean(row["primary_total_seconds"] for row in rows)
        limit = (plan["preflight"]["archive_budget_primary_seconds"][str(n)] *
                 plan["preflight"]["max_budget_multiplier"])
        budget[str(n)] = {"primary_mean_seconds": primary, "stop_above_seconds": limit,
                          "secondary_mean_seconds": mean(row["secondary_total_seconds"] for row in rows)}
        if primary > limit:
            issues.append(f"n={n} primary mean {primary:.1f}s exceeds the prespecified {limit:.1f}s gate")
    if args.phase == "preflight" and evidence["complete_failures"]:
        issues.append("At least one preflight fit has no finite candidate")
    evidence.update(timing=timings if args.phase == "preflight" else None,
                    timing_budget=budget, issues=issues, passed=not issues)
    print(json.dumps(evidence, indent=2, allow_nan=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
