"""Run or resume one-repetition adaptive-mixture pilot cells."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import stats

from . import adaptive_mixture as adaptive
from .adaptive_simulation import GuessGenerator, generate
from .benchmark import trim_trials
from .ddm import CONDITIONS, NULL, POSITIVE_CONTROL
from .mixture import MixtureLikelihood
from .mle import PARAMETER_NAMES
from .mixture_experiments import _fit_record

COMMON_WINDOW = (.170, .270)
SCENARIOS = {
    "clean": None,
    "separated": GuessGenerator("uniform", (.150, .250)),
    "partial": GuessGenerator("uniform", (.150, .350)),
    "greater": GuessGenerator("uniform", (.330, .500)),
    "lognormal": GuessGenerator("lognormal", (np.log(.225), .22)),
    "gamma": GuessGenerator("gamma", (20., .0114)),
}
QUANTILES = [.05, .25, .50, .75, .95]
ADAPTIVE_OPTIONS = {"max_iterations": 40, "tolerance": 1e-4}


def frozen(generator):
    first, second = generator.parameters
    if generator.family == "uniform":
        return stats.uniform(loc=first, scale=second - first)
    if generator.family == "lognormal":
        return stats.lognorm(second, scale=np.exp(first))
    return stats.gamma(first, scale=second)


def distribution_summary(distribution, truth):
    if distribution is None:
        return None
    return {"quantile_probabilities": QUANTILES,
            "quantile_s": distribution.ppf(QUANTILES).tolist(),
            "mean_s": distribution.mean(), "sd_s": distribution.std(),
            "mass_below_true_onsets": {
                c: distribution.cdf(getattr(truth, f"t0_{c}")) for c in CONDITIONS}}


def classification(posterior, labels):
    predicted = posterior >= .5
    n_true = labels.sum()
    n_ordinary = len(labels) - n_true
    ranks = stats.rankdata(posterior)
    auc = ((ranks[labels].sum() - n_true * (n_true + 1) / 2) /
           (n_true * n_ordinary) if n_true and n_ordinary else None)
    return {
        "tp": int((labels & predicted).sum()), "fp": int((~labels & predicted).sum()),
        "tn": int((~labels & ~predicted).sum()), "fn": int((labels & ~predicted).sum()),
        "mean_posterior_guesses": float(posterior[labels].mean()) if n_true else None,
        "mean_posterior_ordinary": float(posterior[~labels].mean()) if n_ordinary else None,
        "auc": auc,
    }


def bound_hits(vector, bounds, names):
    return {name: side for value, pair, name in zip(vector, bounds, names)
            for side, endpoint in zip(("lower", "upper"), pair)
            if np.isclose(value, endpoint, atol=1e-5, rtol=0)}


def adaptive_record(trials, labels, truth, estimator, generated, options):
    start = perf_counter()
    fit = (adaptive.fit_em(trials, **options) if estimator == "adaptive"
           else adaptive.fit_direct(trials))
    record = {"seconds": perf_counter() - start, "options": (
        options if estimator == "adaptive" else {}),
        "attempts": [asdict(attempt) for attempt in fit.attempts], "success": False,
        "status": "no finite fit", "estimates": None, "bounds": asdict(fit.bounds)}
    if fit.best is None:
        return record
    best = fit.best
    est = best.estimate
    posterior = adaptive.AdaptiveLikelihood(trials).responsibilities(est)[1]
    fitted = frozen(GuessGenerator("lognormal", (est.guess.mu, est.guess.sigma)))
    summary = distribution_summary(fitted, truth)
    record.update(success=best.success, status=best.status, log_likelihood=best.log_likelihood,
                  iterations=len(best.history) - 1 if estimator == "adaptive" else None,
                  estimates={**asdict(est.ddm), "delta_t0": est.ddm.delta_t0,
                             "delta_a": est.ddm.a_accuracy - est.ddm.a_speed,
                             **dict(zip(("pi_speed", "pi_accuracy"), est.rates)),
                             **asdict(est.guess)},
                  fitted_distribution=summary if any(est.rates) else None,
                  classification=classification(posterior, labels),
                  guess_posteriors=posterior.tolist(),
                  bound_hits=bound_hits(est.vector(), fit.bounds.array(), (
                      *PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")))
    if generated is not None and any(est.rates):
        record["median_error_s"] = summary["quantile_s"][2] - generated["quantile_s"][2]
        record["quantile_errors_s"] = (np.asarray(summary["quantile_s"])
                                      - generated["quantile_s"]).tolist()
    return record


def baseline_record(trials, labels, truth, method, window):
    base = "em" if method.startswith("fixed") else method.removesuffix("_trim250")
    selected = trim_trials(trials, .250) if method.endswith("_trim250") else trials
    fit, record = _fit_record(base, selected, window)
    if base == "mle":
        record["bounds"] = fit.bounds
        if fit.parameters is not None:
            record["bound_hits"] = bound_hits(adaptive._vector(fit.parameters), fit.bounds,
                                             PARAMETER_NAMES)
    if method.endswith("_trim250"):
        record["removed"] = {c: int(((trials.condition == c) & (trials.rt_s < .250)).sum())
                             for c in CONDITIONS}
        record["classification"] = classification((trials.rt_s < .250).to_numpy(), labels)
    if base == "em" and fit.parameters is not None:
        posterior = MixtureLikelihood(trials, window).guess_posterior(fit.parameters, fit.guess_rates)
        best = max(fit.attempts, key=lambda a: (a.log_likelihood, a.success))
        record.update(window=window, iterations=len(best.log_likelihood_history) - 1,
                      fitted_distribution=distribution_summary(
                          frozen(GuessGenerator("uniform", window)), truth),
                      classification=classification(posterior, labels),
                      guess_posteriors=posterior.tolist(),
                      bound_hits=bound_hits(
                          np.r_[adaptive._vector(fit.parameters), fit.guess_rates],
                          (*adaptive.DEFAULT_BOUNDS, (0, 1), (0, 1)),
                          (*PARAMETER_NAMES, "pi_speed", "pi_accuracy")))
    if base == "em":
        record["window"] = window
    return record


def checkpoint(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def run_scenario(scenario, delta, output, *, include_direct=False, selected=None,
                 adaptive_options=ADAPTIVE_OPTIONS):
    generator = SCENARIOS[scenario]
    truth = NULL if delta == 0 else POSITIVE_CONTROL
    seed = [275, delta]  # Common random numbers across scenarios at the same contrast.
    trials, labels, metadata = generate(
        truth, dict.fromkeys(CONDITIONS, 100), (0., 0.) if generator is None else (.05, 0.),
        generator or SCENARIOS["separated"], seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{scenario}-{delta:02d}.json"
    digest = sha256(trials.to_csv(index=False).encode()).hexdigest()
    if path.exists():
        cell = json.loads(path.read_text())
        if digest != cell["dataset_sha256"]:
            raise ValueError(f"Dataset changed for {path}")
    else:
        cell = {"scenario": scenario, "delta_ms": delta, "dataset_sha256": digest,
                "generation": metadata, "generated_distribution": distribution_summary(
                    frozen(generator) if generator else None, truth),
                "realized_rates": {c: float(labels[trials.condition == c].mean())
                                   for c in CONDITIONS},
                "observations": trials.to_dict("records"), "is_guess": labels.tolist(),
                "fits": {}}
        checkpoint(path, cell)
    methods = ["ez", "mle", "mle_trim250", "fixed_common"]
    if generator and generator.family == "uniform":
        methods.append("fixed_oracle")
    methods.append("adaptive")
    if include_direct:
        methods.append("adaptive_direct")
    if selected is not None:
        unsupported = set(selected) - set(methods)
        if unsupported:
            raise ValueError(f"Methods unavailable in this cell: {sorted(unsupported)}")
        methods = [method for method in methods if method in selected]
    for method in methods:
        if method in cell["fits"]:
            continue
        if method.startswith("adaptive"):
            record = adaptive_record(trials, labels, truth, method,
                                     cell["generated_distribution"], adaptive_options)
        else:
            window = generator.parameters if method == "fixed_oracle" else COMMON_WINDOW
            record = baseline_record(trials, labels, truth, method, window)
        cell["fits"][method] = record
        checkpoint(path, cell)
        print(scenario, delta, method, round(record["seconds"], 2), record["status"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("delta", choices=(0, 40), type=int)
    parser.add_argument("--output", type=Path, default=Path("pilot"))
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--method", action="append",
                        help="Run only the named method, repeat to select several")
    parser.add_argument("--max-iterations", type=int, default=ADAPTIVE_OPTIONS["max_iterations"])
    args = parser.parse_args()
    options = {**ADAPTIVE_OPTIONS, "max_iterations": args.max_iterations}
    run_scenario(args.scenario, args.delta, args.output, include_direct=args.direct,
                 selected=args.method, adaptive_options=options)


if __name__ == "__main__":
    main()
