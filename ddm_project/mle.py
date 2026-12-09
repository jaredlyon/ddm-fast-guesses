"""Bounded joint maximum likelihood for the two-condition DDM."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings, ddm_parameters


PARAMETER_NAMES = ("drift", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy")
DEFAULT_BOUNDS = ((-4.0, 4.0), (0.25, 2.5), (0.25, 2.5), (0.0, 0.8), (0.0, 0.8))


@dataclass(frozen=True)
class OptimizationAttempt:
    success: bool
    message: str
    evaluations: int
    log_likelihood: float


@dataclass(frozen=True)
class MLEFit:
    parameters: DDMParameters | None
    log_likelihood: float
    success: bool
    status: str
    attempts: tuple[OptimizationAttempt, ...]
    bounds: tuple[tuple[float, float], ...]

    @property
    def delta_t0(self):
        return self.parameters.delta_t0 if self.parameters is not None else None


def fit_mle(trials, settings=SolverSettings(), bounds=DEFAULT_BOUNDS, *, diagnostics=None, free_drift=False):
    """Fit one shared drift and separate separations and continuous t0 shifts."""
    started = perf_counter()
    likelihood = DDMLikelihood(trials, settings)
    bounds = np.asarray(bounds, dtype=float).copy()
    if (bounds.shape != (5, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or np.any(bounds[1:3, 0] <= 0) or np.any(bounds[3:, 0] < 0)):
        raise ValueError("Expected five finite increasing bounds in parameter order")

    def result(parameters, log_likelihood, success, status, attempts=()):
        if diagnostics is not None:
            diagnostics.setdefault("initialization_seconds", perf_counter() - started)
        return MLEFit(parameters, log_likelihood, success, status, tuple(attempts),
                      tuple(map(tuple, bounds.tolist())))

    if set(trials["condition"]) != set(CONDITIONS):
        return result(None, -np.inf, False, "both conditions are required")

    for index, condition in enumerate(CONDITIONS, start=3):
        rt = trials.loc[trials["condition"] == condition, "rt_s"]
        bounds[index, 0] = max(bounds[index, 0], rt.max() - settings.horizon)
        bounds[index, 1] = min(bounds[index, 1], np.nextafter(rt.min(), -np.inf))
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        return result(None, -np.inf, False, "no feasible RT support within bounds")

    if free_drift:
        bounds = np.vstack((bounds, bounds[0]))
    lower = bounds[:, 0]
    width = bounds[:, 1] - lower

    def unpack(unit):
        return ddm_parameters(lower + width * unit)

    def objective(unit):
        try:
            loss = -likelihood.log_likelihood(unpack(unit))
        except ValueError:
            return np.inf
        return loss

    # Scale the search to the unit box and initialize away from the RT onset.
    starts = (
        np.array([0.65, 0.35, 0.55, 0.85, 0.85]),
        np.array([0.50, 0.60, 0.65, 0.60, 0.60]),
    )
    if free_drift:
        starts = tuple(np.r_[start, start[0]] for start in starts)
    if diagnostics is not None:
        diagnostics.update(initialization_seconds=perf_counter() - started, candidates=[])
    attempts = []
    best = None
    for start in starts:
        if not np.isfinite(objective(start)):
            attempts.append(OptimizationAttempt(False, "invalid starting density", 1, -np.inf))
            if diagnostics is not None:
                diagnostics["candidates"].append({"initial": asdict(unpack(start)), "estimate": None})
            continue
        fit = minimize(objective, start, method="Powell", bounds=[(0.0, 1.0)] * len(start),
                       options={"xtol": 1e-5, "ftol": 1e-9, "maxiter": 100})
        valid = bool(np.isfinite(fit.fun))
        attempts.append(OptimizationAttempt(
            bool(fit.success and valid), str(fit.message), fit.nfev + 1, -float(fit.fun)
        ))
        if diagnostics is not None:
            diagnostics["candidates"].append({"initial": asdict(unpack(start)),
                                              "estimate": asdict(unpack(fit.x)) if valid else None})
        if valid and (best is None or fit.fun < best.fun):
            best = fit

    if best is None:
        return result(None, -np.inf, False, "no finite fit", attempts)
    return result(unpack(best.x), -float(best.fun), bool(best.success),
                  str(best.message), attempts)
