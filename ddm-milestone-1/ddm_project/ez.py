"""Original EZ diffusion estimator with a unit diffusion noise scale."""

from dataclasses import dataclass
import math

from .ddm import CONDITIONS, validate_trials


@dataclass(frozen=True)
class EZEstimate:
    drift: float | None = None
    separation: float | None = None
    t0: float | None = None
    status: str = "ok"


@dataclass(frozen=True)
class EZFit:
    speed: EZEstimate
    accuracy: EZEstimate

    @property
    def success(self):
        return self.speed.status == self.accuracy.status == "ok"

    @property
    def delta_t0(self):
        return self.accuracy.t0 - self.speed.t0 if self.success else None


def ez_from_moments(accuracy, mean_rt, variance_rt, n_correct):
    """Use correct-trial moments in seconds and seconds squared."""
    if n_correct < 2:
        return EZEstimate(status="insufficient correct trials")
    if (not all(math.isfinite(value) for value in (accuracy, mean_rt, variance_rt))
            or not 0 <= accuracy <= 1 or mean_rt <= 0):
        return EZEstimate(status="invalid moments")
    if accuracy == 1:
        return EZEstimate(status="perfect accuracy")
    if accuracy <= 0.5:
        return EZEstimate(status="chance or below-chance accuracy")
    if variance_rt <= 0:
        return EZEstimate(status="nonpositive correct RT variance")

    half_logit = (math.log(accuracy) - math.log1p(-accuracy)) / 2
    tanh = math.tanh(half_logit)
    # The direct expression cancels at small log odds.
    if half_logit < 1e-3:
        term = half_logit**3 * (2 / 3 - (8 / 15) * half_logit**2)
    else:
        term = tanh - half_logit * (1 - tanh**2)
    try:
        drift = math.exp((math.log(half_logit) + math.log(term)
                          - math.log(variance_rt)) / 4)
        separation = 2 * half_logit / drift
        t0 = mean_rt - separation * tanh / (2 * drift)
    except (OverflowError, ValueError, ZeroDivisionError):
        return EZEstimate(status="nonfinite estimates")
    if not all(math.isfinite(value) for value in (drift, separation, t0)):
        return EZEstimate(status="nonfinite estimates")
    return EZEstimate(drift, separation, t0)


def fit_ez(trials):
    validate_trials(trials)
    estimates = {}
    for condition in CONDITIONS:
        rows = trials.loc[trials["condition"] == condition]
        correct = rows.loc[rows["choice"] == 1, "rt_s"]
        estimates[condition] = ez_from_moments(
            float(rows["choice"].mean()), float(correct.mean()),
            float(correct.var(ddof=1)), len(correct),
        )
    return EZFit(**estimates)
