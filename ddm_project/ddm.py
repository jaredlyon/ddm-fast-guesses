"""Clean midpoint DDM and its joint choice/RT likelihood."""

from dataclasses import dataclass, replace
from numbers import Integral, Real

import numpy as np
import pandas as pd
import pyddm
from scipy.integrate import trapezoid

CONDITIONS = ("speed", "accuracy")
CHOICES = ("correct", "error")


@dataclass(frozen=True)
class DDMParameters:
    drift: float = 1.50
    a_speed: float = 1.00
    a_accuracy: float = 1.45
    t0_speed: float = 0.300
    t0_accuracy: float = 0.300

    def __post_init__(self):
        values = (self.drift, self.a_speed, self.a_accuracy,
                  self.t0_speed, self.t0_accuracy)
        if not all(isinstance(value, Real) and np.isfinite(value) for value in values):
            raise ValueError("DDM parameters must be finite real numbers")
        if min(self.a_speed, self.a_accuracy) <= 0:
            raise ValueError("Total separations must be positive")
        if min(self.t0_speed, self.t0_accuracy) < 0:
            raise ValueError("Non-decision times must be nonnegative")

    @property
    def delta_t0(self):
        return self.t0_accuracy - self.t0_speed


@dataclass(frozen=True)
class FreeDriftParameters(DDMParameters):
    # The inherited drift coordinate is the speed drift.
    drift_accuracy: float = 1.50

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.drift_accuracy, Real) or not np.isfinite(self.drift_accuracy):
            raise ValueError("Accuracy drift must be finite")


def ddm_parameters(values):
    constructor = FreeDriftParameters if len(values) == 6 else DDMParameters
    return constructor(*values)


NULL = DDMParameters()
POSITIVE_CONTROL = replace(NULL, t0_accuracy=0.340)


@dataclass(frozen=True)
class SolverSettings:
    dt: float = 0.001
    horizon: float = 16.0
    mass_tolerance: float = 2e-5

    def __post_init__(self):
        if not all(isinstance(value, Real) and np.isfinite(value) and value > 0
                   for value in (self.dt, self.horizon, self.mass_tolerance)):
            raise ValueError("Solver settings must be positive and finite")
        steps = self.horizon / self.dt
        if steps < 2 or not np.isclose(steps, round(steps), rtol=0, atol=1e-8):
            raise ValueError("Horizon must span an integer number of at least two steps")
        if self.mass_tolerance >= 1:
            raise ValueError("Mass tolerance must be less than one")


def decision_model(separation, drift, settings=SolverSettings()):
    """Build the zero-shift DDM, whose bound is half the total separation."""
    if (not isinstance(separation, Real) or not np.isfinite(separation)
            or separation <= 0 or not isinstance(drift, Real) or not np.isfinite(drift)):
        raise ValueError("Decision model requires positive separation and finite drift")
    return pyddm.gddm(
        drift=drift, bound=separation / 2, noise=1, starting_position=0,
        nondecision=0, mixture_coef=0, dt=settings.dt, T_dur=settings.horizon,
        choice_names=CHOICES,
    )


def _solve_decision(separation, drift, settings):
    solution = decision_model(separation, drift, settings).solve_analytical()
    grid = solution.t_domain
    pdf = np.stack([solution.pdf(choice) for choice in CHOICES])
    mass = trapezoid(pdf.sum(axis=0), x=grid)
    grid_mass = pdf.sum() * settings.dt
    if (not np.isfinite(pdf).all() or (pdf < 0).any()
            or abs(mass - 1) > settings.mass_tolerance
            or abs(grid_mass - 1) > settings.mass_tolerance):
        raise ValueError("Unreliable DDM density: check time step and horizon")
    return solution, pdf


@dataclass(frozen=True)
class Simulation:
    trials: pd.DataFrame
    parameters: DDMParameters
    trial_ids: np.ndarray


def simulate_clean(params, n_by_condition, rng, settings=SolverSettings()):
    """Generate exactly the requested trials or raise if any are undecided."""
    if set(n_by_condition) != set(CONDITIONS):
        raise ValueError("Provide trial counts for speed and accuracy")
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n <= 0
           for n in n_by_condition.values()):
        raise ValueError("Trial counts must be positive integers")
    frames = []
    for condition in CONDITIONS:
        solution, _ = _solve_decision(getattr(params, f"a_{condition}"),
                                      params.drift, settings)
        seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        sample = solution.sample(k=n_by_condition[condition], seed=seed)
        if sample.undecided:
            raise ValueError("Simulation produced undecided trials; increase horizon")
        frame = sample.to_pandas_dataframe(rt_column_name="rt_s")
        frame["rt_s"] += getattr(params, f"t0_{condition}")
        frame["condition"] = condition
        frames.append(frame[["condition", "rt_s", "choice"]])
    trials = pd.concat(frames, ignore_index=True)
    trials = trials.iloc[rng.permutation(len(trials))].reset_index(drop=True)
    validate_trials(trials)
    return Simulation(trials, params, np.arange(len(trials)))


def validate_trials(trials):
    """Validate the observed schema. RT units are declared by the rt_s column."""
    required = {"condition", "rt_s", "choice"}
    if not isinstance(trials, pd.DataFrame) or not required.issubset(trials.columns):
        raise ValueError("Expected a DataFrame with condition, rt_s (seconds), and choice")
    if trials.empty or not trials["condition"].isin(CONDITIONS).all():
        raise ValueError("Trials must use speed or accuracy conditions")
    rt = trials["rt_s"]
    if (not pd.api.types.is_numeric_dtype(rt) or pd.api.types.is_bool_dtype(rt)
            or pd.api.types.is_complex_dtype(rt)
            or not np.isfinite(rt.to_numpy(dtype=float, na_value=np.nan)).all()
            or not (rt > 0).all()):
        raise ValueError("rt_s must contain positive, finite numeric seconds")
    if not trials["choice"].isin([0, 1]).all():
        raise ValueError("Choice must be 1 (correct) or 0 (error)")


class DDMLikelihood:
    """Repeated evaluation of joint densities in input row order."""

    def __init__(self, trials, settings=SolverSettings()):
        validate_trials(trials)
        self.settings = settings
        self.rt = trials["rt_s"].to_numpy(dtype=float, copy=True)
        choices = trials["choice"].to_numpy(dtype=int)
        conditions = trials["condition"].to_numpy()
        self._last_solution = {}
        self.indices = {
            (condition, choice): np.flatnonzero(
                (conditions == condition) & (choices == choice)
            )
            for condition in CONDITIONS for choice in (1, 0)
        }

    def density(self, params, *, active=None):
        density = np.zeros(len(self.rt))
        for condition in CONDITIONS:
            groups = [self.indices[condition, choice] for choice in (1, 0)]
            if active is not None:
                groups = [indices[active[indices]] for indices in groups]
            if not any(len(indices) for indices in groups):
                continue
            t0 = getattr(params, f"t0_{condition}")
            decision_times = [self.rt[indices] - t0 for indices in groups]
            if any(np.any(times > self.settings.horizon) for times in decision_times):
                raise ValueError("Decision RT exceeds solver horizon; check units or horizon")
            drift = getattr(params, f"drift_{condition}", params.drift)
            key = (getattr(params, f"a_{condition}"), drift)
            # Changing t0 only moves the query points on the same grid.
            cached = self._last_solution.get(condition)
            if cached is None or cached[0] != key:
                solution, pdf = _solve_decision(*key, self.settings)
                cached = (key, solution.t_domain, pdf)
                self._last_solution[condition] = cached
            _, grid, pdf = cached
            for row, indices in enumerate(groups):
                density[indices] = np.interp(
                    decision_times[row], grid, pdf[row], left=0, right=0
                )
        return density

    def log_density(self, params, *, active=None):
        density = self.density(params, active=active)
        result = np.full(density.shape, -np.inf)
        np.log(density, out=result, where=density > 0)
        return result

    def log_likelihood(self, params, weights=None):
        if weights is None:
            return float(self.log_density(params).sum())
        weights = np.asarray(weights, dtype=float)
        if (weights.shape != self.rt.shape or not np.isfinite(weights).all()
                or (weights < 0).any()):
            raise ValueError("Weights must be finite, nonnegative, and one per trial")
        positive = weights > 0
        return float(weights[positive] @ self.log_density(params, active=positive)[positive])
