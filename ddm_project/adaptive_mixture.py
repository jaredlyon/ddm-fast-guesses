"""Generalized EM for a shared lognormal fast-response component."""

from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np

from .ddm import DDMLikelihood, DDMParameters, SolverSettings, ddm_parameters
from .mixture import _bounds, _maximize, _rates, _support_bounds, _vector, fit_weighted_ddm
from .mle import DEFAULT_BOUNDS, OptimizationAttempt


@dataclass(frozen=True)
class Lognormal:
    """Location and standard deviation of log(RT in seconds)."""

    mu: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.mu, self.sigma]).all() or self.sigma <= 0:
            raise ValueError("Lognormal requires finite mu and positive finite sigma")

    @property
    def median(self):
        return float(np.exp(self.mu))

    @property
    def mean(self):
        return float(np.exp(self.mu + self.sigma**2 / 2))

    @property
    def sd(self):
        return float(self.mean * np.sqrt(np.expm1(self.sigma**2)))

    def log_joint_from_log_rt(self, log_rt):
        return (-.5 * ((log_rt - self.mu) / self.sigma)**2 - log_rt
                - np.log(self.sigma) - .5 * np.log(2 * np.pi) - np.log(2))

    def log_joint(self, rt):
        rt = np.asarray(rt, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(rt > 0, self.log_joint_from_log_rt(np.log(rt)), -np.inf)


@dataclass(frozen=True)
class AdaptiveBounds:
    ddm: tuple = DEFAULT_BOUNDS
    rates: tuple = ((0., .5), (0., .5))
    mu: tuple = (np.log(.05), np.log(.8))
    sigma: tuple = (.08, 1.)

    free_drift: bool = False

    def __post_init__(self):
        _bounds(self.ddm)
        rates = np.asarray(self.rates)
        if (rates.shape != (2, 2) or not np.isfinite(rates).all()
                or np.any(rates[:, 0] > rates[:, 1])
                or np.any(rates < 0) or np.any(rates > 1)):
            raise ValueError("Rate bounds must be ordered pairs in [0, 1]")
        for pair in (self.mu, self.sigma):
            if len(pair) != 2 or not np.isfinite(pair).all() or pair[0] >= pair[1]:
                raise ValueError("Lognormal bounds must be finite and increasing")
        if self.sigma[0] <= 0:
            raise ValueError("The scale floor must be strictly positive")

    def array(self):
        box = (*self.ddm, *self.rates, self.mu, self.sigma)
        if self.free_drift:
            box += (self.ddm[0],)
        return np.asarray(box, dtype=float)


@dataclass(frozen=True)
class AdaptiveParameters:
    ddm: DDMParameters
    rates: tuple[float, float]
    guess: Lognormal

    def vector(self):
        values = np.r_[_vector(self.ddm), self.rates, self.guess.mu, self.guess.sigma]
        if hasattr(self.ddm, "drift_accuracy"):
            values = np.r_[values, self.ddm.drift_accuracy]
        return values

    @classmethod
    def from_vector(cls, values):
        ddm = ddm_parameters([*values[:5], *values[9:]])
        return cls(ddm, tuple(values[5:7]), Lognormal(*values[7:9]))


class AdaptiveLikelihood:
    def __init__(self, trials, settings=SolverSettings()):
        self.ddm = DDMLikelihood(trials, settings)
        self.log_rt = np.log(self.ddm.rt)
        self.condition = (trials.condition == "accuracy").to_numpy(dtype=int)

    def components(self, parameters):
        pi = _rates(parameters.rates)[self.condition]
        with np.errstate(divide="ignore"):
            ddm = np.log1p(-pi) + self.ddm.log_density(parameters.ddm, active=pi < 1)
            guess = np.log(pi) + parameters.guess.log_joint_from_log_rt(self.log_rt)
        return ddm, guess

    def log_likelihood(self, parameters):
        return float(np.logaddexp(*self.components(parameters)).sum())

    def responsibilities(self, parameters):
        ddm, guess = self.components(parameters)
        total = np.logaddexp(ddm, guess)
        if not np.isfinite(total).all():
            raise ValueError("Posterior undefined for a trial with zero mixture density")
        return np.exp(ddm - total), np.exp(guess - total)


def update_rates(weights, conditions, bounds):
    means = [weights[conditions == i].mean() for i in range(2)]
    return tuple(np.clip(means, *np.asarray(bounds).T))


def update_lognormal(log_rt, weights, previous, bounds, *, negligible=1e-10):
    """Retain the incumbent for tiny effective counts, otherwise solve exactly."""
    total = weights.sum()
    if total <= negligible:
        return previous, "zero responsibility" if total == 0 else "negligible responsibility"
    normalized = weights / total
    mu = float(np.clip(normalized @ log_rt, *bounds.mu))
    variance = normalized @ (log_rt - mu)**2
    sigma = float(np.clip(np.sqrt(variance), *bounds.sigma))
    return Lognormal(mu, sigma), "updated"


@dataclass(frozen=True)
class AdaptiveAttempt:
    initial: AdaptiveParameters
    estimate: AdaptiveParameters
    history: tuple[float, ...]
    success: bool
    status: str
    optimizations: tuple[OptimizationAttempt, ...]
    guess_updates: tuple[str, ...] = ()
    seconds: float = 0.
    observed_evaluations: int = 0
    trace: tuple[dict, ...] = ()

    @property
    def log_likelihood(self):
        return self.history[-1] if self.history else -np.inf


@dataclass(frozen=True)
class AdaptiveFit:
    best: AdaptiveAttempt | None
    attempts: tuple[AdaptiveAttempt, ...]
    bounds: AdaptiveBounds


def default_starts(model, bounds):
    box = bounds.array()
    for quantile, fraction, rate, median, sigma in (
        (0., .85, .03, .20, .20),
        (.06, 1., .10, .28, .35),
        (.15, 1., .20, .40, .55),
    ):
        onsets = []
        for i in range(2):
            rt = model.ddm.rt[model.condition == i]
            onsets.append(max(rt.max() - model.ddm.settings.horizon,
                              fraction * np.quantile(rt, quantile)))
        values = np.r_[1.5, 1., 1.45, onsets, rate, rate, np.log(median), sigma]
        if bounds.free_drift:
            values = np.r_[values, values[0]]
        yield AdaptiveParameters.from_vector(np.clip(values, *box.T))


def _run_em(model, bounds, initial, max_iterations, tolerance, monotonic_tolerance):
    started = perf_counter()
    evaluations = 0
    trace = []
    previous_weights = None
    estimate = initial
    history, optimizations, guess_updates = [], [], []
    success, status = False, "iteration limit reached"
    try:
        if np.any(initial.vector() != np.clip(initial.vector(), *bounds.array().T)):
            raise ValueError("initial parameters outside bounds")
        evaluations += 1
        current = model.log_likelihood(estimate)
        if not np.isfinite(current):
            raise ValueError("initial mixture likelihood is not finite")
        history.append(current)
        for _ in range(max_iterations):
            ddm_weights, guess_weights = model.responsibilities(estimate)
            rates = update_rates(guess_weights, model.condition, bounds.rates)
            guess, update = update_lognormal(model.log_rt, guess_weights, estimate.guess, bounds)
            guess_updates.append(update)
            support = _support_bounds(model.ddm, bounds.array()[:5], ddm_weights > 0)
            step = {"weighted_t0_ceiling": support[3:, 1].tolist(),
                    "weighted_t0_floor": support[3:, 0].tolist(),
                    "min_positive_ddm_weight": float(ddm_weights[ddm_weights > 0].min(initial=1)),
                    "responsibility_max_change": (None if previous_weights is None else
                                                  float(np.max(np.abs(guess_weights - previous_weights))))}
            previous_weights = guess_weights
            trace.append(step)
            weighted_start = perf_counter()
            weighted = fit_weighted_ddm(model.ddm, ddm_weights, estimate.ddm, bounds.ddm)
            step["weighted_seconds"] = perf_counter() - weighted_start
            optimizations.extend(weighted.attempts)
            if not weighted.success:
                status = f"weighted DDM optimizer failed: {weighted.status}"
                break
            candidate = AdaptiveParameters(weighted.parameters, rates, guess)
            evaluations += 1
            updated = model.log_likelihood(candidate)
            step.update(candidate=candidate.vector().tolist(), likelihood=updated)
            gain = updated - history[-1]
            if not np.isfinite(updated) or gain < -monotonic_tolerance:
                status = f"rejected observed log likelihood change ({gain:.6g})"
                break
            estimate = candidate
            history.append(updated)
            if gain <= tolerance:
                success, status = True, "converged"
                break
    except ValueError as error:
        status = str(error)
    return AdaptiveAttempt(initial, estimate, tuple(history), success, status,
                           tuple(optimizations), tuple(guess_updates),
                           perf_counter() - started, evaluations, tuple(trace))


def _finish(attempts, bounds):
    finite = [attempt for attempt in attempts if np.isfinite(attempt.log_likelihood)]
    best = max(finite, key=lambda attempt: (attempt.log_likelihood, attempt.success), default=None)
    return AdaptiveFit(best, tuple(attempts), bounds)


def _starts(model, bounds, starts):
    if np.unique(model.condition).size != 2:
        raise ValueError("both conditions are required")
    return default_starts(model, bounds) if starts is None else starts


def fit_em(trials, settings=SolverSettings(), bounds=AdaptiveBounds(), *,
           starts=None, max_iterations=200, tolerance=1e-5, monotonic_tolerance=1e-7):
    """Retain the highest finite likelihood and all per-start diagnostics."""
    if (not isinstance(max_iterations, Integral) or isinstance(max_iterations, bool)
            or max_iterations < 1 or not np.isfinite([tolerance, monotonic_tolerance]).all()
            or min(tolerance, monotonic_tolerance) < 0):
        raise ValueError("Require positive iteration limit and finite nonnegative tolerances")
    if all(pair == (0., 0.) for pair in map(tuple, bounds.rates)) and starts is None:
        from .mle import fit_mle

        mle = fit_mle(trials, settings, bounds.ddm)
        if mle.parameters is None:
            return AdaptiveFit(None, (), bounds)
        estimate = AdaptiveParameters(mle.parameters, (0., 0.),
                                      Lognormal(float(np.mean(bounds.mu)),
                                                float(np.mean(bounds.sigma))))
        attempt = AdaptiveAttempt(estimate, estimate, (mle.log_likelihood,), mle.success,
                                  mle.status, mle.attempts, ("zero responsibility",))
        return _finish([attempt], bounds)
    model = AdaptiveLikelihood(trials, settings)
    attempts = [_run_em(model, bounds, start, max_iterations, tolerance, monotonic_tolerance)
                for start in _starts(model, bounds, starts)]
    return _finish(attempts, bounds)


def fit_direct(trials, settings=SolverSettings(), bounds=AdaptiveBounds(), *, starts=None):
    """Direct bounded Powell searches, including exact endpoint checks."""
    model = AdaptiveLikelihood(trials, settings)
    box = bounds.array()
    ddm_required = box[5:7, 1][model.condition] == 0
    box[:5] = _support_bounds(model.ddm, box[:5], ddm_required)
    free = box[:, 0] < box[:, 1]
    attempts = []

    def objective(values):
        return model.log_likelihood(AdaptiveParameters.from_vector(values))

    for start in _starts(model, bounds, starts):
        started = perf_counter()
        values = np.clip(start.vector(), *box.T)

        def free_objective(candidate):
            full = values.copy()
            full[free] = candidate
            return objective(full)

        if np.any(box[:, 0] > box[:, 1]):
            attempt = OptimizationAttempt(False, "no feasible support", 0, -np.inf)
        else:
            values[free], attempt = _maximize(free_objective, values[free], box[free])
        optimizations = [attempt]
        best = attempt.log_likelihood
        if np.isfinite(best):
            for i in np.flatnonzero(free):
                for endpoint in box[i]:
                    candidate = values.copy()
                    candidate[i] = endpoint
                    try:
                        score = objective(candidate)
                    except ValueError:
                        score = -np.inf
                    if score >= best:
                        best, values = score, candidate
            optimizations.append(OptimizationAttempt(
                True, "coordinate endpoint checks", 2 * int(free.sum()), best))
        attempts.append(AdaptiveAttempt(start, AdaptiveParameters.from_vector(values),
                                        (best,) if np.isfinite(best) else (),
                                        attempt.success, attempt.message, tuple(optimizations),
                                        seconds=perf_counter() - started,
                                        observed_evaluations=sum(o.evaluations for o in optimizations)))
    return _finish(attempts, bounds)
