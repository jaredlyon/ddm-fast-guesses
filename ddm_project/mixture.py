"""Fast-guess replacement and joint DDM/guess maximum likelihood."""

from dataclasses import dataclass
from time import perf_counter
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings, ddm_parameters, validate_trials
from .mle import DEFAULT_BOUNDS, PARAMETER_NAMES, MLEFit, OptimizationAttempt


DEFAULT_GUESS_RATES = (0.05, 0.0)
FAST_WINDOW = (0.150, 0.250)
OVERLAP_WINDOW = (0.330, 0.500)
_LOCAL_SWEEP = "nondecreasing local coordinate sweep"


def _rates(rates):
    if hasattr(rates, "keys"):
        if set(rates) != set(CONDITIONS):
            raise ValueError("Provide guess rates for both conditions")
        rates = [rates[c] for c in CONDITIONS]
    rates = np.asarray(rates, dtype=float)
    if rates.shape != (2,) or not np.isfinite(rates).all() or np.any((rates < 0) | (rates > 1)):
        raise ValueError("Expected two guess rates in [0, 1], in speed/accuracy order")
    return rates


def _window(window):
    low, high = map(float, window)
    if not np.isfinite([low, high]).all() or not 0 < low < high:
        raise ValueError("Guess window must have positive finite increasing endpoints")
    return low, high


@dataclass(frozen=True)
class Contamination:
    trials: pd.DataFrame
    is_guess: np.ndarray


def contaminate_trials(trials, rng, rates=DEFAULT_GUESS_RATES, window=FAST_WINDOW):
    """Independently replace each row with its condition's Bernoulli probability."""
    validate_trials(trials)
    rates = _rates(rates)
    low, high = _window(window)
    observed = trials.loc[:, ["condition", "rt_s", "choice"]].copy()
    labels = rng.random(len(trials)) < rates[(observed.condition == "accuracy").to_numpy(dtype=int)]
    if labels.any():
        observed["rt_s"] = observed["rt_s"].astype(float)
        observed["choice"] = observed["choice"].astype(int)
        observed.loc[labels, "rt_s"] = rng.uniform(low, high, labels.sum())
        observed.loc[labels, "choice"] = rng.integers(0, 2, labels.sum())
    return Contamination(observed, labels)


class MixtureLikelihood:
    """Joint continuous RT and binary choice density, with a known guess window."""

    def __init__(self, trials, window=FAST_WINDOW, settings=SolverSettings()):
        self.ddm = DDMLikelihood(trials, settings)
        self.condition = (trials.condition == "accuracy").to_numpy(dtype=int)
        low, high = _window(window)
        self.in_window = (self.ddm.rt >= low) & (self.ddm.rt <= high)
        self.log_guess = np.where(self.in_window, -np.log(high - low) - np.log(2), -np.inf)

    def _components(self, params, rates):
        pi = _rates(rates)[self.condition]
        with np.errstate(divide="ignore"):
            ddm = np.log1p(-pi) + self.ddm.log_density(params, active=pi < 1)
            guess = np.log(pi) + self.log_guess
        return ddm, guess

    def log_density(self, params, rates):
        return np.logaddexp(*self._components(params, rates))

    def log_likelihood(self, params, rates):
        return float(self.log_density(params, rates).sum())

    def _responsibilities(self, params, rates):
        ddm, guess = self._components(params, rates)
        total = np.logaddexp(ddm, guess)
        if not np.isfinite(total).all():
            raise ValueError("Posterior undefined for a trial with zero mixture density")
        return np.exp(ddm - total), np.exp(guess - total)

    def guess_posterior(self, params, rates):
        return self._responsibilities(params, rates)[1]


def _bounds(bounds):
    bounds = np.asarray(bounds, dtype=float).copy()
    if (bounds.shape != (5, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or np.any(bounds[1:3, 0] <= 0) or np.any(bounds[3:, 0] < 0)):
        raise ValueError("Expected five finite increasing DDM parameter bounds")
    return bounds


def _support_bounds(ddm, bounds, active):
    bounds = bounds.copy()
    for index, condition in enumerate(CONDITIONS, start=3):
        rows = np.concatenate([ddm.indices[condition, choice] for choice in (0, 1)])
        rt = ddm.rt[rows[active[rows]]]
        if rt.size:
            bounds[index, 0] = max(bounds[index, 0], rt.max() - ddm.settings.horizon)
            bounds[index, 1] = min(bounds[index, 1], np.nextafter(rt.min(), -np.inf))
    return bounds


def _vector(params):
    return np.array([getattr(params, name) for name in PARAMETER_NAMES])


def _maximize(log_likelihood, start, bounds, *, retry_local=False):
    lower, upper = bounds.T
    width = upper - lower
    start = np.clip(start, lower, upper)

    def objective(unit):
        try:
            value = log_likelihood(lower + width * unit)
        except ValueError:
            return 1e100
        return -value if np.isfinite(value) else 1e100

    if np.any(width <= 0):
        return start, OptimizationAttempt(False, "no feasible RT support within bounds", 0, -np.inf)
    unit = (start - lower) / width
    initial = objective(unit)
    if initial == 1e100:
        return start, OptimizationAttempt(False, "invalid starting density", 1, -np.inf)
    options = {"xtol": 1e-6, "ftol": 1e-10, "maxiter": 100}
    fit = minimize(objective, unit, method="Powell", bounds=[(0., 1.)] * len(unit),
                   options=options)
    evaluations = fit.nfev + 1
    if retry_local and fit.fun > initial + 1e-6:
        # Keep the incumbent in each line search near interpolation knots.
        best = unit.copy()
        loss = initial
        for index, center in enumerate(unit):
            candidate = best.copy()

            def line(value):
                candidate[index] = value
                return objective(candidate)

            retry = minimize_scalar(line, method="bounded",
                                    bounds=(max(0., center - .01), min(1., center + .01)),
                                    options={"xatol": 1e-8})
            evaluations += retry.nfev
            if not retry.success:
                return start, OptimizationAttempt(False, str(retry.message),
                                                  evaluations, -initial)
            if retry.fun < loss:
                best[index] = retry.x
                loss = retry.fun
        return lower + width * best, OptimizationAttempt(
            True, _LOCAL_SWEEP, evaluations, -loss)
    if fit.fun > initial:
        return start, OptimizationAttempt(
            bool(fit.success and fit.fun - initial <= 1e-6),
            f"retained incumbent after objective loss of {fit.fun - initial:.6g}",
            evaluations, -initial)
    return (lower + width * fit.x,
            OptimizationAttempt(bool(fit.success), str(fit.message), evaluations,
                                -float(fit.fun)))


def fit_weighted_ddm(likelihood, weights, initial, bounds=DEFAULT_BOUNDS):
    """Optimize the weighted DDM log likelihood from a feasible DDMParameters start."""
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != likelihood.rt.shape or not np.isfinite(weights).all()
            or np.any(weights < 0)):
        raise ValueError("Weights must be finite, nonnegative, and one per trial")
    bounds = _support_bounds(likelihood, _bounds(bounds), weights > 0)
    if np.any(weights):
        estimate, attempt = _maximize(
            lambda values: likelihood.log_likelihood(DDMParameters(*values), weights),
            _vector(initial), bounds, retry_local=True)
    else:
        estimate = np.clip(_vector(initial), *bounds.T)
        attempt = OptimizationAttempt(True, "zero total DDM responsibility", 0, 0.)
    params = DDMParameters(*estimate) if np.isfinite(attempt.log_likelihood) else None
    return MLEFit(params, attempt.log_likelihood, attempt.success, attempt.message,
                  (attempt,), tuple(map(tuple, bounds.tolist())))


@dataclass(frozen=True)
class EMAttempt:
    initial_parameters: DDMParameters
    initial_rates: tuple[float, float]
    parameters: DDMParameters
    guess_rates: tuple[float, float]
    log_likelihood_history: tuple[float, ...]
    success: bool
    status: str

    @property
    def log_likelihood(self):
        return self.log_likelihood_history[-1] if self.log_likelihood_history else -np.inf


@dataclass(frozen=True)
class MixtureFit:
    parameters: DDMParameters | None
    guess_rates: tuple[float, float] | None
    log_likelihood: float
    success: bool
    status: str
    attempts: tuple[EMAttempt | OptimizationAttempt, ...]

    @property
    def delta_t0(self):
        return self.parameters.delta_t0 if self.parameters is not None else None


def _starts(model, bounds):
    for exclude_window, rate, fraction in ((True, .05, .85), (False, .15, .85),
                                            (False, 0., .85)):
        active = ~model.in_window if exclude_window else np.ones_like(model.in_window)
        support = _support_bounds(model.ddm, bounds, active)
        t0 = support[3:, 0] + fraction * np.maximum(0, support[3:, 1] - support[3:, 0])
        values = np.clip(np.r_[1.5, 1., 1.45, t0], *bounds.T)
        yield DDMParameters(*values), (rate, rate)


def _em_attempt(model, bounds, initial, rates, max_iterations, tolerance, monotonic_tolerance):
    params = initial
    rates = tuple(_rates(rates))
    initial_rates = rates
    history = []
    status = "iteration limit reached"
    success = False
    try:
        if np.any((_vector(params) < bounds[:, 0]) | (_vector(params) > bounds[:, 1])):
            raise ValueError("initial DDM parameters are outside bounds")
        current = model.log_likelihood(params, rates)
        if not np.isfinite(current):
            raise ValueError("initial mixture likelihood is not finite")
        history.append(current)
        previous_weights = None
        for _ in range(max_iterations):
            ddm_weights, guess_weights = model._responsibilities(params, rates)
            next_rates = tuple(float(np.clip(guess_weights[model.condition == i].mean(), 0, 1))
                               for i in range(2))
            next_params = params
            if not np.array_equal(ddm_weights, previous_weights):
                weighted = fit_weighted_ddm(model.ddm, ddm_weights, params, bounds)
                if not weighted.success:
                    status = f"weighted DDM optimizer failed: {weighted.status}"
                    break
                next_params = weighted.parameters
                # A single fallback sweep can still improve at the same weights.
                previous_weights = ddm_weights if weighted.status != _LOCAL_SWEEP else None
            updated = model.log_likelihood(next_params, next_rates)
            if not np.isfinite(updated):
                raise ValueError("updated mixture likelihood is not finite")
            gain = updated - history[-1]
            if gain < -monotonic_tolerance:
                status = f"observed log likelihood decreased by {-gain:.6g}"
                break
            params, rates = next_params, next_rates
            history.append(updated)
            if gain <= tolerance:
                success, status = True, "converged"
                break
    except ValueError as error:
        status = str(error)
    return EMAttempt(initial, initial_rates, params, rates, tuple(history), success, status)


def fit_em(trials, window=FAST_WINDOW, settings=SolverSettings(), bounds=DEFAULT_BOUNDS,
           *, starts=None, max_iterations=200, tolerance=1e-5, monotonic_tolerance=1e-7):
    """Fit by multistart EM, retaining likelihood histories and failures per start."""
    if (not isinstance(max_iterations, Integral) or max_iterations < 1
            or not np.isfinite([tolerance, monotonic_tolerance]).all()
            or min(tolerance, monotonic_tolerance) < 0):
        raise ValueError("Require a positive iteration limit and finite nonnegative tolerances")
    model = MixtureLikelihood(trials, window, settings)
    bounds = _bounds(bounds)
    if np.unique(model.condition).size != 2:
        return MixtureFit(None, None, -np.inf, False, "both conditions are required", ())
    starts = _starts(model, bounds) if starts is None else starts
    attempts = tuple(_em_attempt(model, bounds, params, rates, max_iterations, tolerance,
                                 monotonic_tolerance) for params, rates in starts)
    finite = [attempt for attempt in attempts if np.isfinite(attempt.log_likelihood)]
    if not finite:
        return MixtureFit(None, None, -np.inf, False, "no finite EM start", attempts)
    best = max(finite, key=lambda run: (run.log_likelihood, run.success))
    return MixtureFit(best.parameters, best.guess_rates, best.log_likelihood,
                      best.success, best.status, attempts)


def fit_direct(trials, window=FAST_WINDOW, settings=SolverSettings(), bounds=DEFAULT_BOUNDS,
               *, rate_bounds=((0., 1.), (0., 1.)), diagnostics=None, free_drift=False):
    """Optimize the observed mixture likelihood directly from independent starts."""
    started = perf_counter()
    if diagnostics is not None:
        diagnostics.update(initialization_seconds=None, candidates=[])
    model = MixtureLikelihood(trials, window, settings)
    bounds = _bounds(bounds)
    if np.unique(model.condition).size != 2:
        return MixtureFit(None, None, -np.inf, False, "both conditions are required", ())
    rate_bounds = np.asarray(rate_bounds, dtype=float)
    if (rate_bounds.shape != (2, 2) or not np.isfinite(rate_bounds).all()
            or np.any(rate_bounds < 0) or np.any(rate_bounds > 1)
            or np.any(rate_bounds[:, 0] >= rate_bounds[:, 1])):
        raise ValueError("Expected two increasing rate bounds in [0, 1]")
    required = ~model.in_window | (rate_bounds[:, 1][model.condition] == 0)
    search = _support_bounds(model.ddm, bounds, required)
    joint_bounds = np.vstack([search, rate_bounds, *([bounds[0:1]] if free_drift else [])])

    def objective(values):
        return model.log_likelihood(ddm_parameters([*values[:5], *values[7:]]), values[5:7])

    starts = _starts(model, bounds)
    if diagnostics is not None:
        starts = tuple(starts)
        diagnostics["initialization_seconds"] = perf_counter() - started
    candidates = []
    for params, rates in starts:
        initial = np.r_[_vector(params), rates]
        if free_drift:
            initial = np.r_[initial, params.drift]
        values, attempt = _maximize(objective, initial, joint_bounds)
        if np.isfinite(attempt.log_likelihood):
            # Powell searches the interior of each line. Check exact endpoints too.
            for index in (5, 6):
                for endpoint in rate_bounds[index - 5]:
                    candidate = values.copy()
                    candidate[index] = endpoint
                    attempt_evaluations = attempt.evaluations + 1
                    try:
                        likelihood = objective(candidate)
                    except ValueError:
                        likelihood = -np.inf
                    if likelihood >= attempt.log_likelihood:
                        values = candidate
                    attempt = OptimizationAttempt(attempt.success, attempt.message,
                                                  attempt_evaluations,
                                                  max(likelihood, attempt.log_likelihood))
        candidates.append((values, attempt))
        if diagnostics is not None:
            diagnostics["candidates"].append({"initial": initial, "estimate": values})
    values, best = max(candidates, key=lambda pair: pair[1].log_likelihood)
    attempts = tuple(attempt for _, attempt in candidates)
    if not np.isfinite(best.log_likelihood):
        return MixtureFit(None, None, -np.inf, False, "no finite direct fit", attempts)
    return MixtureFit(ddm_parameters([*values[:5], *values[7:]]), tuple(values[5:7]), best.log_likelihood,
                      best.success, best.message, attempts)
