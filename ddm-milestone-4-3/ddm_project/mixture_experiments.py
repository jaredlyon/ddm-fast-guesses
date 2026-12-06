"""Benchmark EZ, clean MLE, and mixture EM on matched contaminated datasets."""

import argparse
from dataclasses import asdict
import json
from time import perf_counter

import numpy as np

from .ddm import CONDITIONS, NULL, POSITIVE_CONTROL, SolverSettings, simulate_clean
from .experiments import _ez_values, _mle_values
from .ez import fit_ez
from .mixture import (
    DEFAULT_GUESS_RATES, FAST_WINDOW, OVERLAP_WINDOW, MixtureLikelihood,
    contaminate_trials, fit_direct, fit_em,
)
from .mle import fit_mle


def _values(fit, method):
    if fit.parameters is None:
        return None
    values = _mle_values(fit)
    if method != "mle":
        values.update({f"pi_{c}": rate for c, rate in zip(CONDITIONS, fit.guess_rates)})
    return values


def _fit_record(method, trials, window):
    start = perf_counter()
    if method == "ez":
        fit = fit_ez(trials)
        elapsed = perf_counter() - start
        status = {c: getattr(fit, c).status for c in CONDITIONS}
        return fit, _record(fit.success, status, elapsed, _ez_values(fit) if fit.success else None)
    estimator = {"mle": fit_mle, "em": fit_em, "direct": fit_direct}[method]
    fit = estimator(trials) if method == "mle" else estimator(trials, window)
    elapsed = perf_counter() - start
    record = _record(fit.success, fit.status, elapsed, _values(fit, method))
    record["log_likelihood"] = fit.log_likelihood if np.isfinite(fit.log_likelihood) else None
    record["attempts"] = [asdict(attempt) for attempt in fit.attempts]
    for attempt in record["attempts"]:
        if "log_likelihood" in attempt and not np.isfinite(attempt["log_likelihood"]):
            attempt["log_likelihood"] = None
    return fit, record


def _record(success, status, seconds, estimates):
    if estimates is not None:
        estimates["delta_a"] = estimates["a_accuracy"] - estimates["a_speed"]
    return {"success": success, "status": status, "seconds": seconds, "estimates": estimates}


def _summarize(runs, truth):
    successful = [run["estimates"] for run in runs if run["success"]]
    metrics = {}
    if successful:
        for parameter in successful[0]:
            values = np.array([run[parameter] for run in successful])
            errors = values - truth[parameter]
            metrics[parameter] = {"mean": float(values.mean()), "bias": float(errors.mean()),
                                  "rmse": float(np.sqrt(np.mean(errors**2)))}
    seconds = [run["seconds"] for run in runs]
    return {"failures": len(runs) - len(successful), "metrics": metrics,
            "mean_seconds": float(np.mean(seconds)), "median_seconds": float(np.median(seconds)),
            "max_seconds": max(seconds)}


def _diagnostics(clean, contaminated, window, fitted):
    observed = contaminated.trials
    details = {
        "realized_guess_rates": {
            c: float(contaminated.is_guess[observed.condition == c].mean()) for c in CONDITIONS
        },
        "minimum_speed_rt": float(observed.loc[observed.condition == "speed", "rt_s"].min()),
        "ordinary_trials_in_guess_window": int(
            ((~contaminated.is_guess) & clean.rt_s.between(*window)).sum()
        ),
    }
    if fitted.parameters is not None:
        posterior = MixtureLikelihood(observed, window).guess_posterior(
            fitted.parameters, fitted.guess_rates)
        for name, selected in (("guesses", contaminated.is_guess),
                               ("ordinary", ~contaminated.is_guess)):
            details[f"mean_guess_posterior_{name}"] = (
                float(posterior[selected].mean()) if selected.any() else None
            )
    return details


def _comparison(em, direct):
    if np.isfinite(em.log_likelihood) and np.isfinite(direct.log_likelihood):
        return direct.log_likelihood - em.log_likelihood
    return None


def run_pilot(repetitions=5, n_per_condition=500, seed=275):
    root = np.random.SeedSequence(seed)
    counts = dict.fromkeys(CONDITIONS, n_per_condition)
    report = {"seed": seed, "repetitions": repetitions, "n_per_condition": n_per_condition,
              "settings": asdict(SolverSettings()), "window": FAST_WINDOW,
              "generating_guess_rates": dict(zip(CONDITIONS, DEFAULT_GUESS_RATES)),
              "scenarios": {}}
    for name, params in (("null", NULL), ("positive_control", POSITIVE_CONTROL)):
        truth = {**asdict(params), "delta_t0": params.delta_t0,
                 "delta_a": params.a_accuracy - params.a_speed}
        for c, rate in zip(CONDITIONS, DEFAULT_GUESS_RATES):
            truth.update({f"drift_{c}": params.drift, f"pi_{c}": rate})
        runs = []
        for index, child in enumerate(root.spawn(repetitions)):
            clean_seed, guess_seed = child.spawn(2)
            clean = simulate_clean(params, counts, np.random.default_rng(clean_seed)).trials
            contaminated = contaminate_trials(clean, np.random.default_rng(guess_seed))
            estimators = {}
            for method in ("ez", "mle", "em"):
                fit, estimators[method] = _fit_record(method, contaminated.trials, FAST_WINDOW)
            data = _diagnostics(clean, contaminated, FAST_WINDOW, fit)
            if index == 0:
                direct, data["direct"] = _fit_record("direct", contaminated.trials, FAST_WINDOW)
                data["direct_minus_em_log_likelihood"] = _comparison(fit, direct)
            runs.append({"replicate": index + 1, "data": data, "fits": estimators})
        report["scenarios"][name] = {
            "truth": truth, "runs": runs,
            "summary": {method: _summarize([run["fits"][method] for run in runs], truth)
                        for method in ("ez", "mle", "em")},
        }
    report["validation"] = {}
    clean_seed, guess_seed = root.spawn(2)
    clean = simulate_clean(POSITIVE_CONTROL, counts, np.random.default_rng(clean_seed)).trials
    for name, window, rates in (("zero", FAST_WINDOW, (0, 0)),
                                ("overlap", OVERLAP_WINDOW, DEFAULT_GUESS_RATES)):
        contaminated = contaminate_trials(clean, np.random.default_rng(guess_seed), rates, window)
        em, em_record = _fit_record("em", contaminated.trials, window)
        comparator = "direct" if name == "overlap" else "mle"
        other, other_record = _fit_record(comparator, contaminated.trials, window)
        report["validation"][name] = {
            "window": window, "data": _diagnostics(clean, contaminated, window, em),
            "em": em_record, comparator: other_record,
            f"{comparator}_minus_em_log_likelihood": _comparison(em, other),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--n-per-condition", type=int, default=500)
    parser.add_argument("--seed", type=int, default=275)
    args = parser.parse_args()
    if args.repetitions < 1 or args.n_per_condition < 1 or args.seed < 0:
        parser.error("counts must be positive and seed must be nonnegative")
    print(json.dumps(run_pilot(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
