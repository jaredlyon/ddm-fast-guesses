"""Reproducible Bernoulli replacement using three RT generating families."""

from dataclasses import asdict, dataclass
from importlib.metadata import version

import numpy as np

from .adaptive_mixture import Lognormal
from .ddm import CONDITIONS, SolverSettings, simulate_clean
from .mixture import _rates, _window, contaminate_trials


@dataclass(frozen=True)
class GuessGenerator:
    """Parameters are uniform endpoints, lognormal mu/sigma, or gamma shape/scale."""

    family: str
    parameters: tuple[float, float]

    def __post_init__(self):
        first, second = self.parameters
        if self.family == "uniform":
            _window(self.parameters)
        elif self.family == "lognormal":
            Lognormal(first, second)
        elif self.family != "gamma" or not np.isfinite([first, second]).all() or min(first, second) <= 0:
            raise ValueError("Expected uniform, lognormal, or gamma with valid parameters")


def generate(params, counts, rates, distribution, *, seed, settings=SolverSettings()):
    """Return observations, row-aligned truth labels, and replay metadata.

    seed is an integer or a sequence of nonnegative integer entropy values.
    """
    rates = tuple(_rates(rates))
    root = np.random.SeedSequence(seed)
    clean_seed, guess_seed = root.spawn(2)
    clean = simulate_clean(params, counts, np.random.default_rng(clean_seed), settings).trials
    rng = np.random.default_rng(guess_seed)
    if distribution.family == "uniform":
        contamination = contaminate_trials(clean, rng, rates, distribution.parameters)
        observed, labels = contamination.trials, contamination.is_guess
    else:
        observed = clean.copy()
        condition = (observed.condition == "accuracy").to_numpy(dtype=int)
        labels = rng.random(len(observed)) < np.asarray(rates)[condition]
        if labels.any():
            sample = getattr(rng, distribution.family)
            observed.loc[labels, "rt_s"] = sample(*distribution.parameters, size=labels.sum())
            observed.loc[labels, "choice"] = rng.integers(0, 2, labels.sum())
    metadata = {
        "seed": root.entropy, "rng": type(rng.bit_generator).__name__,
        "clean_seed": clean_seed.state, "guess_seed": guess_seed.state,
        "parameters": asdict(params), "counts": dict(counts),
        "rates": dict(zip(CONDITIONS, rates)), "distribution": asdict(distribution),
        "settings": asdict(settings),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyddm")},
    }
    return observed, labels, metadata
