"""Resumable full-data and within-participant predictive fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import fcntl
import numpy as np

from ddm_project.adaptive_study import provenance
from ddm_project.ez import fit_ez
from experiments.empirical_analysis.data import DESIGN, MANIFESTS, ROOT, checksum, load
from experiments.adaptive_mixture.replicated.runner import (PLAN, THREADS, fit_method, fit_settings, load_plan, log_density,
                        mle_record, read, write)

RUNS = Path(os.environ.get("DDM_EMPIRICAL_RUNS", ROOT / "generated/empirical_analysis/runs")).resolve()
COLUMNS = ["condition", "rt_s", "choice"]


def configuration():
    design = json.loads(DESIGN.read_text())
    plan, _ = load_plan()
    settings, bounds = fit_settings(plan)
    methods = {
        **plan["primary"],
        **{name: {"method": "uniform", "window": window}
           for name, window in design["windows"].items()},
    }
    return design, settings, bounds, methods


def runtime_identity():
    return {
        **provenance(), "interpreter": sys.executable,
        "manifest": checksum(MANIFESTS / "empirical.json"),
        "fitter": checksum(Path(__file__)),
        "m43_runner": checksum(PLAN.with_name("runner.py")),
    }


def jobpath(participant, drift, fold):
    stage = "full" if fold is None else f"cv/fold-{fold + 1}"
    return RUNS / stage / drift / f"p{participant:02}"


def run_job(rows, participant, drift, fold, phase, runtime):
    began = perf_counter()
    design, settings, bounds, config = configuration()
    bounds = replace(bounds, free_drift=drift == "free")
    methods = design["full_methods"] if fold is None else design["cv_primary"]
    if phase == "cv-rate":
        methods = design["cv_extension"]
    train = rows if fold is None else rows[rows.fold != fold]
    held = None if fold is None else rows[rows.fold == fold]
    train = train.reset_index(drop=True)
    directory = jobpath(participant, drift, fold)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        **runtime, "participant": participant, "drift": drift, "fold": fold,
        "train_ids": train.trial_id.tolist(), "settings": asdict(settings), "bounds": asdict(bounds),
    }

    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "reference.json"
        if path.exists():
            reference, reference_hash = read(path, identity)
        else:
            reference = mle_record(train, settings, bounds)
            reference_hash = write(path, identity, reference)
        if fold is None and drift == "shared":
            path = directory / "ez.fit.json"
            if path.exists():
                read(path, identity)
            else:
                began_ez = perf_counter()
                result = fit_ez(train)
                write(path, identity, {**asdict(result), "success": result.success,
                                       "seconds": perf_counter() - began_ez})

        for name in methods:
            method = config[name]
            fit_id = {**identity, "estimator": name, "config": method, "reference": reference_hash}
            path = directory / f"{name}.fit.json"
            was_complete = path.exists() and read(path, fit_id)[0]["complete"]
            result, fit_hash = fit_method(path, fit_id, train, method, reference, settings, bounds)
            winner = result["winner"]
            if not was_complete:
                print(f"{directory.relative_to(RUNS)}/{name} {result['selected']}"
                      f" ll={None if winner is None else round(winner['log_likelihood'], 6)}"
                      f" search={result['search_seconds']:.2f}s", flush=True)
            if held is None:
                continue
            score_id = {"fit": fit_hash, "held_ids": held.trial_id.tolist()}
            score_path = directory / f"{name}.score.json"
            if score_path.exists():
                read(score_path, score_id)
                continue
            start_score = perf_counter()
            values = None if winner is None else log_density(held, method, winner["estimate"], settings)
            if values is not None and (np.isnan(values).any() or np.isposinf(values).any()):
                raise ValueError(f"Unexpected predictive density for {score_path}")
            detail = None if values is None else [
                "-Infinity" if np.isneginf(value) else float(value) for value in values]
            zeros = None if values is None else int(np.isneginf(values).sum())
            score = None if values is None else ("-Infinity" if zeros else float(values.sum()))
            write(score_path, score_id, {"n": len(held), "score": score, "zeros": zeros,
                                         "log_density": detail, "seconds": perf_counter() - start_score})
    return str(directory.relative_to(RUNS)), perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["preflight", "full", "cv", "cv-rate"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or any(os.environ.get(key) != "1" for key in THREADS):
        parser.error("Use one to eight workers and set all three numerical thread limits to 1")
    data, manifest = load()
    design, _, _, _ = configuration()
    subset = "preflight_participants" if args.phase == "preflight" else "participants"
    predictive = args.phase.startswith("cv")
    drifts = [design["cv_drift"]] if predictive else design["drifts"]
    folds = range(design["folds"]) if predictive else [None]
    runtime = runtime_identity()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_job, data.loc[data.participant == p], p, drift, fold,
                            args.phase, runtime)
                for p in manifest[subset] for fold in folds for drift in drifts]
        for future in as_completed(jobs):
            path, seconds = future.result()
            print(f"Completed {path} in {seconds:.2f}s", flush=True)
    print(f"Completed {args.phase} in {perf_counter() - started:.2f}s with {args.workers} workers",
          flush=True)


if __name__ == "__main__":
    main()
