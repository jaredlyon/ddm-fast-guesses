"""Measure likelihood kernel costs for 100 and 400 trials per condition."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from ddm_project.adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters, Lognormal
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.ddm import DDMParameters, POSITIVE_CONTROL
from ddm_project.regularized_mixture import BetaPrior, MAPLikelihood, MixturePrior, NormalPrior


def profile(n, prior, solver_updates):
    generator = GuessGenerator("uniform", (.15, .35))
    trials, _, _ = generate(POSITIVE_CONTROL, {"speed": n, "accuracy": n}, (.12, 0.),
                            generator, seed=[275042, n])
    model = MAPLikelihood(AdaptiveLikelihood(trials), prior=prior)
    sizes = []
    for _ in range(5):
        started = perf_counter()
        for i in range(400):
            drift = 1.5 + .03 * (i % 17) if solver_updates else 1.5
            parameters = AdaptiveParameters(
                DDMParameters(drift, 1., 1.45, .3, .34 + i % 11 * .0001),
                (.10, .03), Lognormal(np.log(.23), .30))
            score = model.evaluate(parameters).map_objective
            if not np.isfinite(score):
                raise ValueError("Profile score was not finite")
        sizes.append((perf_counter() - started) / 400)
    return median(sizes)


if __name__ == "__main__":
    prior = MixturePrior((BetaPrior(1, 19), BetaPrior(1, 19)),
                         NormalPrior(np.log(.25), .4), NormalPrior(.35, .15))
    result = {str(n): {"uncached_seconds_per_eval": profile(n, prior, True),
                       "cached_seconds_per_eval": profile(n, prior, False)}
              for n in (100, 400)}
    output = Path(__file__).resolve().parents[2] / "generated/regularization/objective-profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
