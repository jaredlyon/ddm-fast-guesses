"""Refit the team's existing shared-drift variability model on frozen training folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.empirical_analysis.data import checksum, load
from experiments.empirical_analysis.fit import RUNS, configuration, jobpath, runtime_identity
from ddm_project import dutilh
from ddm_project.ddm import CONDITIONS, SolverSettings
from experiments.adaptive_mixture.replicated.runner import THREADS, read, write

METHOD = "mix_wide_var"


def heldout_log_density(trials, estimates, window, settings=SolverSettings()):
    """Row-aligned form of the archived direct likelihood, preserving exact zeros."""
    values = np.zeros(len(trials))
    for condition in CONDITIONS:
        take = trials.condition.eq(condition).to_numpy()
        rows = trials.loc[take]
        if rows.empty:
            continue
        rt = rows.rt_s.to_numpy()
        t0 = estimates[f"t0_{condition}"]
        if np.any(rt - t0 > settings.horizon):
            raise ValueError("Decision RT exceeds the legacy solver horizon")
        grid, pdf = dutilh.variable_decision_pdf(estimates[f"a_{condition}"], estimates["drift"],
                                                 estimates["sv"], settings)
        choice_pdf = dutilh.rt_density(grid, pdf, rt, t0, estimates["st0"])
        pi = estimates[f"pi_{condition}"]
        low, high = window
        contaminant = ((rt >= low) & (rt <= high)) / (2 * (high - low))
        values[take] = (1 - pi) * choice_pdf[1 - rows.choice.to_numpy(), np.arange(len(rt))] + pi * contaminant
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Invalid legacy density")
    logp = np.full(len(trials), -np.inf)
    np.log(values, out=logp, where=values > 0)
    return logp


def score_record(held, estimates, window):
    began = perf_counter()
    if estimates is None:
        return {"n": len(held), "score": None, "zeros": None, "log_density": None, "seconds": 0}
    logp = heldout_log_density(held, estimates, window)
    zeros = int(np.isneginf(logp).sum())
    return {"n": len(held), "score": "-Infinity" if zeros else float(logp.sum()), "zeros": zeros,
            "log_density": ["-Infinity" if np.isneginf(x) else float(x) for x in logp],
            "seconds": perf_counter() - began}


def fit_fold(rows, participant, fold, identity):
    directory = jobpath(participant, "shared", fold)
    directory.mkdir(parents=True, exist_ok=True)
    train = rows[rows.fold.ne(fold)].reset_index(drop=True)
    held = rows[rows.fold.eq(fold)].reset_index(drop=True)
    run_id = {**identity, "participant": participant, "drift": "shared", "fold": fold,
              "train_ids": train.trial_id.tolist()}
    path = directory / f"{METHOD}.fit.json"
    began = perf_counter()
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if path.exists():
            record, fit_hash = read(path, run_id)
        else:
            original = dutilh.fit_one(participant, METHOD, train)
            estimates = original["estimates"]
            if estimates is not None:
                score = heldout_log_density(train, estimates, original["window"]).sum()
                np.testing.assert_allclose(score, original["log_likelihood"], atol=1e-6, rtol=0)
            record = {"complete": True, "selected": "failed" if estimates is None else "estimator",
                      "winner": None if estimates is None else original,
                      "failed_fit": original if estimates is None else None,
                      "search_seconds": original["seconds"], "archived_implementation": METHOD}
            fit_hash = write(path, run_id, record)
        score_id = {"fit": fit_hash, "held_ids": held.trial_id.tolist()}
        score_path = directory / f"{METHOD}.score.json"
        if score_path.exists():
            read(score_path, score_id)
        else:
            winner = record["winner"]
            result = score_record(held, None if winner is None else winner["estimates"], dutilh.WIDE_WINDOW)
            write(score_path, score_id, result)
    return str(path.relative_to(RUNS)), perf_counter() - began


def audit_fold(rows, participant, fold):
    directory = jobpath(participant, "shared", fold)
    fit_path = directory / f"{METHOD}.fit.json"
    fit, fit_hash = read(fit_path)
    identity = json.loads(fit_path.read_text())["identity"]
    assert identity["train_ids"] == rows.loc[rows.fold.ne(fold), "trial_id"].tolist(), fit_path
    held = rows[rows.fold.eq(fold)]
    result, _ = read(directory / f"{METHOD}.score.json", {"fit": fit_hash, "held_ids": held.trial_id.tolist()})
    winner = fit["winner"]
    fresh = score_record(held, None if winner is None else winner["estimates"], dutilh.WIDE_WINDOW)
    for key in ("log_density", "n", "score", "zeros"):
        assert fresh[key] == result[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["pilot", "fit", "audit"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or any(os.environ.get(key) != "1" for key in THREADS):
        parser.error("Use at most eight workers and set all three numerical thread limits to 1")
    data, manifest = load()
    design, _, _, _ = configuration()
    participants = manifest["preflight_participants"] if args.phase == "pilot" else manifest["participants"]
    folds = [0] if args.phase == "pilot" else range(design["folds"])
    cases = [(data[data.participant.eq(p)], p, fold) for p in participants for fold in folds]
    if args.phase == "audit":
        for case in cases:
            audit_fold(*case)
        print(f"Replayed {len(cases)} archived-implementation predictive scores")
        return
    identity = {**runtime_identity(), "legacy_cv_source": checksum(Path(__file__)),
                "historical_source": {p.name: checksum(p) for p in Path(dutilh.__file__).parent.glob("*.py")}}
    began = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(fit_fold, *case, identity) for case in cases]
        for task in as_completed(tasks):
            path, seconds = task.result()
            print(f"Completed {path} in {seconds:.2f}s", flush=True)
    print(f"Completed legacy CV {args.phase} in {perf_counter() - began:.2f}s", flush=True)


if __name__ == "__main__":
    main()
