"""Data-driven starts and staged searches of the original adaptive likelihood."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .adaptive_mixture import (
    AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, default_starts,
    fit_direct, fit_em,
)
from .mle import fit_mle


@dataclass(frozen=True)
class Search:
    method: str
    em_iterations: int = 3
    em_tolerance: float = 1e-5

    def __post_init__(self):
        if self.method not in {"legacy_em", "legacy_direct", "direct", "em_direct", "direct_em"}:
            raise ValueError(f"Unknown search method {self.method}")
        if (not isinstance(self.em_iterations, int) or self.em_iterations < 1
                or not np.isfinite(self.em_tolerance) or self.em_tolerance < 0):
            raise ValueError("Invalid EM budget or tolerance")


def mle_candidate(trials, model, bounds, recorded=None):
    """Return an exact nested likelihood reference, including its fitting cost."""
    started = perf_counter()
    if recorded is None:
        mle = fit_mle(trials, model.ddm.settings, bounds.ddm)
        values = None if mle.parameters is None else [
            mle.parameters.drift, mle.parameters.a_speed, mle.parameters.a_accuracy,
            mle.parameters.t0_speed, mle.parameters.t0_accuracy]
        status, success = mle.status, mle.success
        evaluations = sum(attempt.evaluations for attempt in mle.attempts)
    else:
        values, status, success, evaluations = recorded
    estimate, score = None, -np.inf
    if values is not None:
        estimate = AdaptiveParameters.from_vector(
            np.r_[values, 0., 0., np.mean(bounds.mu), np.mean(bounds.sigma)])
        score = model.log_likelihood(estimate)
        evaluations += 1
    return estimate, {"log_likelihood": score, "success": success, "status": status,
                      "evaluations": evaluations, "reused": recorded is not None,
                      "seconds": perf_counter() - started,
                      "estimate": None if estimate is None else estimate.vector().tolist()}


def production_starts(trials, model, bounds, nested, trimmed=None):
    """Three starts. A full MLE, a fixed 250 ms trim, and a later onset start."""
    started = perf_counter()
    clipped = bounds.array()
    retained = trials.loc[trials.rt_s >= .250]
    estimate = diagnostics = None
    if len(retained) == len(trials):
        estimate = nested
    elif set(retained.condition) == {"speed", "accuracy"}:
        estimate, diagnostics = mle_candidate(retained, AdaptiveLikelihood(retained, model.ddm.settings),
                                              bounds, trimmed)
    quantiles = np.array([np.quantile(model.ddm.rt[model.condition == i], [.05, .12, .22])
                          for i in range(2)])
    early = np.log(model.ddm.rt[np.logical_or.reduce(
        [(model.condition == i) & (model.ddm.rt <= quantiles[i, 1]) for i in range(2)])])
    mu = float(np.median(early))
    sigma = float(np.std(early))
    defaults = list(default_starts(model, bounds))
    starts = []
    for i, candidate in enumerate((nested, estimate, None)):
        values = defaults[i].vector() if candidate is None else candidate.vector()
        if candidate is None:
            values[3:5] = np.where(clipped[5:7, 1] > 0, quantiles[:, i], values[3:5])
        values[5:7] = [.04, .08, .16][i]
        values[7:] = [mu, [max(.35, sigma), max(.20, sigma), .10][i]]
        starts.append(AdaptiveParameters.from_vector(np.clip(values, *clipped.T)))
    return starts, {"trimmed_mle": diagnostics, "seconds": perf_counter() - started,
                    "trim_threshold_s": .250, "retained": len(retained)}


def coordinate_probe(model, bounds, attempt, *, objective=None, multiscale=False):
    """Observe remaining gains near the incumbent and across early RT support."""
    objective = model.log_likelihood if objective is None else objective
    center = attempt.estimate.vector()
    box = bounds.array()
    best = center.copy()
    score = attempt.log_likelihood
    evaluations = 0
    steps = (.02, .01, .01, .002, .002, .01, .01, .02, .02)
    if bounds.free_drift:
        steps += (.02,)
    for i, step in enumerate(steps):
        offsets = (step, step / 10, step / 100) if multiscale else (step,)
        values = [center[i] + sign * delta for delta in offsets for sign in (-1, 1)]
        values.extend(box[i])
        if i in (3, 4):
            rts = model.ddm.rt[model.condition == i - 3]
            values.extend(np.unique(rts)[:12] + model.ddm.settings.dt)
        for value in np.unique(np.clip(values, *box[i])):
            if value == center[i]:
                continue
            candidate = center.copy()
            candidate[i] = value
            evaluations += 1
            try:
                tested = objective(AdaptiveParameters.from_vector(candidate))
            except ValueError:
                continue
            if tested > score:
                best, score = candidate, tested
    return {"gain": score - attempt.log_likelihood, "evaluations": evaluations,
            "changed_coordinates": np.flatnonzero(best != center).tolist(),
            "estimate": best.tolist()}


def staged_search(trials, model, bounds, search, starts):
    """One independent pipeline per supplied start, with all stages retained."""
    def run(method, start):
        fit = (fit_em(trials, model.ddm.settings, bounds, starts=[start],
                      max_iterations=search.em_iterations, tolerance=search.em_tolerance)
               if method == "em" else
               fit_direct(trials, model.ddm.settings, bounds, starts=[start]))
        return fit.attempts[0]

    methods = {"legacy_em": ("em",), "legacy_direct": ("direct",), "direct": ("direct",),
               "em_direct": ("em", "direct"), "direct_em": ("direct", "em")}[search.method]
    for start in starts:
        stages = [run(methods[0], start)]
        if len(methods) == 2:
            stages.append(run(methods[1], stages[0].estimate))
        finite = [stage for stage in stages if np.isfinite(stage.log_likelihood)]
        yield stages, max(finite, key=lambda a: (a.log_likelihood, a.success), default=None)
