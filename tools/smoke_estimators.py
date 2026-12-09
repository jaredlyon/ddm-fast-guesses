"""Run small deterministic estimator fits for cross-version numerical comparison."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.benchmark import trim_trials
from ddm_project.ddm import DDMLikelihood, POSITIVE_CONTROL
from ddm_project.ez import fit_ez
from ddm_project.mixture import fit_em, fit_direct
from ddm_project.mle import fit_mle
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior, fit_powell_start


def record(fit):
    result = {
        "parameters": asdict(fit.parameters) if fit.parameters is not None else None,
        "log_likelihood": float(fit.log_likelihood),
        "success": bool(fit.success),
    }
    if hasattr(fit, "guess_rates"):
        result["guess_rates"] = fit.guess_rates
    return result


def main():
    truth = POSITIVE_CONTROL
    trials, labels, _ = generate(
        truth, {"speed": 28, "accuracy": 28}, (.10, 0.),
        GuessGenerator("uniform", (.15, .25)), seed=[275, 8])
    clean = trials.loc[~labels]
    trimmed = trim_trials(trials, .25)
    bounds = AdaptiveBounds()
    start = AdaptiveParameters.from_vector([1.5, 1., 1.45, .30, .34, .08, .02, -1.55, .25])
    mixture = AdaptiveLikelihood(trials)
    fits = {}
    for name, prior in {
        "adaptive": MixturePrior(),
        "map": MixturePrior.from_config({"rates": [[1, 9], [1, 9]]}),
    }.items():
        fit = fit_powell_start(MAPLikelihood(mixture, bounds, prior), start)
        fits[name] = {"estimate": fit.estimate.vector().tolist(), "scores": asdict(fit.scores),
                      "success": bool(fit.success)}
    result = {
        "trial_sha256": sha256(trials.to_csv(index=False).encode()).hexdigest(),
        "guess_count": int(labels.sum()),
        "truth_log_likelihood_clean": float(DDMLikelihood(clean).log_likelihood(truth)),
        "ez": asdict(fit_ez(clean)),
        "ordinary": record(fit_mle(trials)),
        "trimmed": record(fit_mle(trimmed)),
        "uniform_em": record(fit_em(trials, starts=[(truth, (.10, .01))], max_iterations=3)),
        "uniform_direct": record(fit_direct(trials)),
        **fits,
    }
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
