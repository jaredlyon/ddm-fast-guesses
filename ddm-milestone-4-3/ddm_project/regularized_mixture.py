"""MAP and penalized fitting for the existing joint adaptive mixture likelihood."""

from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.special import betainc, betaincc, xlog1py, xlogy
from scipy.stats import truncnorm

from .adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, Lognormal, default_starts
from .adaptive_optimization import mle_candidate
from .ddm import SolverSettings
from .mixture import _maximize, _support_bounds, fit_weighted_ddm
from .mle import OptimizationAttempt


NESTED_TOLERANCE = 1e-7


@dataclass(frozen=True)
class BetaPrior:
    alpha: float = 1.
    beta: float = 1.

    def __post_init__(self):
        if not np.isfinite([self.alpha, self.beta]).all() or min(self.alpha, self.beta) <= 0:
            raise ValueError("Beta shapes must be positive and finite")

    def log_density(self, rate, bounds=(0., 1.), *, normalized=False):
        lower, upper = bounds
        if not 0 <= lower <= upper <= 1:
            raise ValueError("Rate bounds must be ordered within [0, 1]")
        if not lower <= rate <= upper:
            return -np.inf
        if lower == upper:
            return 0.  # Point mass on a coordinate fixed by the model.
        result = float(xlogy(self.alpha - 1, rate) + xlog1py(self.beta - 1, -rate))
        return result + self.log_normalizer(bounds) if normalized else result

    def log_normalizer(self, bounds):
        lower, upper = bounds
        if lower == upper:
            return 0.
        a, b = self.alpha, self.beta
        from scipy.special import betaln

        # Use the tail with the smaller subtracted cumulative probability.
        cdf = betainc(a, b, upper)
        cdf_difference = cdf - betainc(a, b, lower)
        survival_difference = betaincc(a, b, lower) - betaincc(a, b, upper)
        mass = cdf_difference if cdf <= .5 else survival_difference
        if mass <= 0:
            raise ValueError("Truncated Beta mass is below numerical resolution")
        return float(-betaln(a, b) - np.log(mass))


@dataclass(frozen=True)
class NormalPrior:
    """Normal kernel with respect to the fitted coordinate (mu or sigma)."""

    mean: float
    sd: float

    def __post_init__(self):
        if not np.isfinite([self.mean, self.sd]).all() or self.sd <= 0:
            raise ValueError("Normal prior requires a finite mean and positive finite SD")

    def mode(self, bounds):
        return float(np.clip(self.mean, *bounds))

    def kernel(self, value):
        return -.5 * ((value - self.mean) / self.sd)**2

    def log_normalizer(self, bounds):
        a, b = (np.asarray(bounds) - self.mean) / self.sd
        mode = self.mode(bounds)
        return float(truncnorm.logpdf(mode, a, b, loc=self.mean, scale=self.sd)
                     - self.kernel(mode))


@dataclass(frozen=True)
class MixturePrior:
    rates: tuple[BetaPrior, BetaPrior] = (BetaPrior(), BetaPrior())
    location: NormalPrior | None = None
    scale: NormalPrior | None = None

    def __post_init__(self):
        if len(self.rates) != 2 or not all(isinstance(rate, BetaPrior) for rate in self.rates):
            raise ValueError("Supply one Beta prior per condition")
        if any(prior is not None and not isinstance(prior, NormalPrior)
               for prior in (self.location, self.scale)):
            raise ValueError("Shape priors must be NormalPrior instances")

    @classmethod
    def from_config(cls, config):
        rates = tuple(BetaPrior(*shapes) for shapes in config.get("rates", ((1, 1), (1, 1))))
        location = NormalPrior(**config["location"]) if "location" in config else None
        scale = NormalPrior(**config["scale"]) if "scale" in config else None
        return cls(rates, location, scale)

    def shape_mode(self, bounds):
        return Lognormal(self.location.mode(bounds.mu) if self.location else float(np.mean(bounds.mu)),
                         self.scale.mode(bounds.sigma) if self.scale else float(np.mean(bounds.sigma)))

    def log_normalizer(self, bounds):
        result = sum(prior.log_normalizer(pair) for prior, pair in zip(self.rates, bounds.rates))
        for prior, pair in ((self.location, bounds.mu), (self.scale, bounds.sigma)):
            result += prior.log_normalizer(pair) if prior else -np.log(pair[1] - pair[0])
        return float(result)

    def log_prior(self, estimate, bounds=AdaptiveBounds(), *, normalized=False):
        if not (bounds.mu[0] <= estimate.guess.mu <= bounds.mu[1]
                and bounds.sigma[0] <= estimate.guess.sigma <= bounds.sigma[1]):
            return -np.inf
        terms = [prior.log_density(rate, pair) for rate, prior, pair
                 in zip(estimate.rates, self.rates, bounds.rates)]
        if np.isneginf(terms).any() and np.isposinf(terms).any():
            raise ValueError("The joint prior limit at this corner depends on the path")
        if self.location:
            terms.append(self.location.kernel(estimate.guess.mu))
        if self.scale:
            terms.append(self.scale.kernel(estimate.guess.sigma))
        value = sum(terms)
        return value + self.log_normalizer(bounds) if normalized else value

    def validate_for_fit(self, bounds):
        for prior, (lower, upper) in zip(self.rates, bounds.rates):
            if lower < upper and ((lower == 0 and prior.alpha < 1)
                                  or (upper == 1 and prior.beta < 1)):
                raise ValueError("A singular Beta endpoint is incompatible with finite-objective fitting")


@dataclass(frozen=True)
class Objective:
    log_likelihood: float
    log_prior: float

    @property
    def map_objective(self):
        return self.log_likelihood + self.log_prior


class MAPLikelihood:
    def __init__(self, model, bounds=AdaptiveBounds(), prior=MixturePrior(), *, normalized=False):
        self.model = model
        self.bounds = bounds
        self.prior = prior
        self.normalizer = prior.log_normalizer(bounds) if normalized else 0.
        self.box = bounds.array()

    def evaluate(self, estimate):
        vector = estimate.vector()
        if not np.array_equal(vector, np.clip(vector, *self.box.T)):
            return Objective(-np.inf, -np.inf)
        penalty = self.prior.log_prior(estimate, self.bounds) + self.normalizer
        return Objective(self.model.log_likelihood(estimate), penalty)

    def objective(self, values):
        return self.evaluate(AdaptiveParameters.from_vector(values)).map_objective


def rate_maximizer(guess_weight, ordinary_weight, prior=BetaPrior(), bounds=(0., 1.), *, previous=None):
    """Maximize A log(pi) + B log(1-pi), including extended-real endpoints."""
    if (not np.isfinite([guess_weight, ordinary_weight]).all()
            or min(guess_weight, ordinary_weight) < 0):
        raise ValueError("Effective counts must be finite and nonnegative")
    lower, upper = bounds
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Rate bounds must be ordered within [0, 1]")
    a = guess_weight + prior.alpha - 1
    b = ordinary_weight + prior.beta - 1
    candidates = [lower, upper]
    if previous is not None and lower <= previous <= upper:
        candidates.insert(0, previous)
    if a > 0 and b > 0:
        candidates.insert(0, float(np.clip(a / (a + b), lower, upper)))
    return max(candidates, key=lambda pi: xlogy(a, pi) + xlog1py(b, -pi))


def shape_update(log_rt, weights, previous, prior, bounds):
    """One conditional location and scale sweep of the expected log joint."""
    total = weights.sum()
    if total == 0:
        mode = prior.shape_mode(bounds)
        return Lognormal(mode.mu if prior.location else previous.mu,
                         mode.sigma if prior.scale else previous.sigma)
    sigma = previous.sigma
    if prior.location:
        precision = 1 / prior.location.sd**2
        mu = ((weights @ log_rt) / sigma**2 + precision * prior.location.mean
              ) / (total / sigma**2 + precision)
    else:
        mu = (weights @ log_rt) / total
    mu = float(np.clip(mu, *bounds.mu))
    squares = weights @ (log_rt - mu)**2
    if prior.scale is None:
        return Lognormal(mu, float(np.clip(np.sqrt(squares / total), *bounds.sigma)))
    scale = prior.scale
    roots = np.roots([1., -scale.mean, total * scale.sd**2, 0., -squares * scale.sd**2])
    candidates = [sigma, *bounds.sigma]
    candidates.extend(float(root.real) for root in roots if abs(root.imag) < 1e-8
                      and bounds.sigma[0] <= root.real <= bounds.sigma[1])
    sigma = max(candidates, key=lambda s: -total * np.log(s) - squares / (2 * s**2)
                + scale.kernel(s))
    return Lognormal(mu, sigma)


@dataclass(frozen=True)
class MAPAttempt:
    initial: AdaptiveParameters
    estimate: AdaptiveParameters
    scores: Objective
    success: bool
    status: str
    seconds: float
    observed_evaluations: int
    history: tuple[float, ...] = ()
    weighted_evaluations: int = 0
    optimization: OptimizationAttempt | None = None


@dataclass(frozen=True)
class MAPFit:
    best: MAPAttempt | None
    attempts: tuple[MAPAttempt, ...]
    nested: MAPAttempt | None
    selected: str


def fit_powell_start(model, start):
    """Match the original scaled Powell search and its coordinate endpoints."""
    started = perf_counter()
    box = model.box.copy()
    ddm_required = box[5:7, 1][model.model.condition] == 0
    box[:5] = _support_bounds(model.model.ddm, box[:5], ddm_required)
    free = box[:, 0] < box[:, 1]
    values = np.clip(start.vector(), *model.box.T)
    current = Objective(-np.inf, -np.inf)
    evaluations = 0

    def evaluate(vector):
        nonlocal evaluations
        evaluations += 1
        try:
            return model.evaluate(AdaptiveParameters.from_vector(vector))
        except ValueError:
            return Objective(-np.inf, -np.inf)

    if np.any(box[:, 0] > box[:, 1]):
        attempt = OptimizationAttempt(False, "no feasible support", 0, -np.inf)
    else:
        values = np.clip(values, *box.T)

        def free_objective(candidate):
            full = values.copy()
            full[free] = candidate
            return evaluate(full).map_objective

        values[free], attempt = _maximize(free_objective, values[free], box[free])
        current = evaluate(values)
        if np.isfinite(current.map_objective):
            for i in np.flatnonzero(free):
                for endpoint in box[i]:
                    candidate = values.copy()
                    candidate[i] = endpoint
                    tested = evaluate(candidate)
                    if tested.map_objective >= current.map_objective:
                        current, values = tested, candidate
    return MAPAttempt(start, AdaptiveParameters.from_vector(values), current, attempt.success,
                      attempt.message, perf_counter() - started, evaluations, optimization=attempt)


def fit_em_start(model, start, *, max_iterations=25, tolerance=1e-5):
    """Generalized MAP-EM with a weighted DDM step and monotonic acceptance."""
    if (not isinstance(max_iterations, Integral) or isinstance(max_iterations, bool)
            or max_iterations < 1 or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Invalid MAP-EM iteration limit or tolerance")
    started = perf_counter()
    estimate = start
    current = Objective(-np.inf, -np.inf)
    history = []
    success, status = False, "iteration limit reached"
    evaluations, weighted_evaluations = 1, 0
    mixture, prior, bounds = model.model, model.prior, model.bounds
    try:
        current = model.evaluate(estimate)
        if not np.isfinite(current.map_objective):
            raise ValueError("initial MAP objective is not finite")
        history.append(current.map_objective)
        for _ in range(max_iterations):
            ddm_weights, guess_weights = mixture.responsibilities(estimate)
            rates = tuple(rate_maximizer(guess_weights[mixture.condition == i].sum(),
                                         ddm_weights[mixture.condition == i].sum(), prior.rates[i],
                                         bounds.rates[i], previous=estimate.rates[i])
                          for i in range(2))
            guess = shape_update(mixture.log_rt, guess_weights, estimate.guess, prior, bounds)
            fit = fit_weighted_ddm(mixture.ddm, ddm_weights, estimate.ddm, bounds.ddm)
            weighted_evaluations += 1 + sum(a.evaluations for a in fit.attempts)
            old_weighted = mixture.ddm.log_likelihood(estimate.ddm, ddm_weights)
            ddm = fit.parameters if fit.parameters is not None and fit.log_likelihood >= old_weighted else estimate.ddm
            candidate = AdaptiveParameters(ddm, rates, guess)
            evaluations += 1
            proposed = model.evaluate(candidate)
            gain = proposed.map_objective - current.map_objective
            if not np.isfinite(gain) or gain < 0:
                status = f"rejected MAP objective change ({gain:.6g})"
                break
            current, estimate = proposed, candidate
            history.append(current.map_objective)
            if gain <= tolerance:
                success, status = True, "MAP-EM increment within tolerance"
                break
    except ValueError as error:
        status = str(error)
    return MAPAttempt(start, estimate, current, success, status, perf_counter() - started,
                      evaluations, tuple(history), weighted_evaluations)


def nested_attempt(model, estimate, *, success, status, seconds=0., evaluations=0):
    if estimate is None or any(lower > 0 for lower, _ in model.bounds.rates):
        return None
    estimate = AdaptiveParameters(estimate.ddm, (0., 0.), model.prior.shape_mode(model.bounds))
    return MAPAttempt(estimate, estimate, model.evaluate(estimate), success, status, seconds,
                      evaluations + 1)


def select_map(attempts, nested, *, tolerance=NESTED_TOLERANCE):
    """Prefer the exact nested candidate on objective ties within tolerance."""
    attempts = tuple(attempts)
    best = max((a for a in attempts if np.isfinite(a.scores.map_objective)),
               key=lambda a: (a.scores.map_objective, a.success), default=None)
    if nested is not None and np.isfinite(nested.scores.map_objective):
        if best is None or nested.scores.map_objective >= best.scores.map_objective - tolerance:
            return MAPFit(nested, attempts, nested, "nested")
    return MAPFit(best, attempts, nested, "adaptive" if best is not None else "failed")


def fit_map(trials, settings=SolverSettings(), bounds=AdaptiveBounds(), prior=MixturePrior(), *,
            starts=None, method="powell", normalized=False, em_options=None):
    """Fit the three legacy starts and compare with the profiled ordinary DDM."""
    prior.validate_for_fit(bounds)
    likelihood = AdaptiveLikelihood(trials, settings)
    if np.unique(likelihood.condition).size != 2:
        raise ValueError("both conditions are required")
    model = MAPLikelihood(likelihood, bounds, prior, normalized=normalized)
    ordinary, info = mle_candidate(trials, likelihood, bounds)
    nested = nested_attempt(model, ordinary, success=info["success"], status=info["status"],
                            seconds=info["seconds"], evaluations=info["evaluations"])
    starts = default_starts(likelihood, bounds) if starts is None else starts
    if method == "powell":
        attempts = [fit_powell_start(model, start) for start in starts]
    elif method == "em":
        attempts = [fit_em_start(model, start, **(em_options or {})) for start in starts]
    else:
        raise ValueError(f"Unknown MAP method {method}")
    return select_map(attempts, nested)
