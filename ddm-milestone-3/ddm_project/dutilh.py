"""Fit every estimator to each Dutilh et al. (2019) participant and check model fit."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from .benchmark import ROOT, THREAD_LIMITS, fit_record, split_method, trim_trials


SOURCE_URL = "https://osf.io/download/ktmhu/"
SHA256 = "9e653b85936ae7061139ded6b70792b6e1b45d35e8cafb945934d88616961283"
DATA = ROOT / "data" / "dutilh" / "raw_factorial_data.csv"
SIM_WINDOW = (0.150, 0.250)
WIDE_WINDOW = (0.001, 0.300)
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
METHODS = ("ez", "mle", "ez_trim200", "mle_trim200", "ez_trim250", "mle_trim250", "em", "em_wide",
           "mle_freev", "em_wide_freev", "mix_wide", "mle_var", "mix_wide_var")
NULL_METHODS = METHODS[:10]
VAR_NULL_SOURCE = "mix_wide_var"
VAR_NULL_METHODS = ("em_wide", "mix_wide", "mix_wide_var")
VAR_NULL_SEED = 27507
SV_BOUNDS = (0.0, 3.0)
ST0_BOUNDS = (0.002, 0.6)
PI_BOUNDS = (0.0, 0.5)
LABELS = {"ez": "EZ", "mle": "MLE", "ez_trim200": "EZ\ntrim 200", "mle_trim200": "MLE\ntrim 200",
          "ez_trim250": "EZ\ntrim 250", "mle_trim250": "MLE\ntrim 250",
          "em": "EM\n150-250 ms", "em_wide": "EM\n1-300 ms",
          "mle_freev": "MLE\nfree drift", "em_wide_freev": "EM 1-300 ms\nfree drift",
          "mix_wide": "Mixture 1-300 ms\ndirect", "mle_var": "MLE\nsv + st0",
          "mix_wide_var": "Mixture 1-300 ms\nsv + st0"}
NULL_SOURCE = "em_wide_freev"
NULL_SEED = 27506
MIN_QUANTILE_TRIALS = 10


def load_trials(path=DATA):
    """Hard, unbiased trials as participant, condition, rt_s, choice. Slow responses are kept."""
    import pandas as pd

    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dutilh CSV does not match the pinned SHA-256")
    raw = pd.read_csv(path)
    raw = raw.loc[(raw["ease"] == 1) & (raw["bias"] == "no")]
    return pd.DataFrame({
        "participant": raw["pp"].astype(int),
        "condition": raw["sa"].map({1: "speed", 2: "accuracy"}),
        "rt_s": raw["rt"].astype(float),
        "choice": raw["correct"].astype(int),
    }).reset_index(drop=True)


def prepare(method, trials):
    """Return the base estimator, the trials it is fitted to, and its guess window."""
    if method == "em":
        # The 150-250 ms window cannot explain faster responses; drop them as anticipations.
        return "em", trim_trials(trials, SIM_WINDOW[0]), SIM_WINDOW
    if method in ("em_wide", "em_wide_freev"):
        return method.replace("_wide", ""), trials, WIDE_WINDOW
    if method in ("mix_wide", "mix_wide_var"):
        return method, trials, WIDE_WINDOW
    base, cutoff = split_method(method)
    return base, trim_trials(trials, cutoff) if cutoff is not None else trials, None


def _variable_pdf(grid, zero_pdf, separation, drift, sv):
    import numpy as np

    h = separation / 2
    denominator = 1 + sv * sv * grid
    exponent = (sv * sv * h * h
                + np.array([1, -1])[:, None] * (2 * drift * h)
                - drift * drift * grid) / (2 * denominator)
    pdf = zero_pdf * np.exp(exponent) / np.sqrt(denominator)
    pdf[:, 0] = 0
    return pdf


def _solve_zero_decision(separation, settings):
    import numpy as np

    from .ddm import _solve_decision

    solution, pdf = _solve_decision(separation, 0.0, settings)
    grid = solution.t_domain
    # PyDDM's image series cancels the positive long-time tail to zero.
    tail = grid >= .25 * separation * separation
    scaled = np.pi * np.pi * grid[tail] / (2 * separation * separation)
    odd = np.array([1, 3, 5, 7])[:, None]
    pdf[:, tail] = (np.pi / (separation * separation)
                    * (np.array([1, -1, 1, -1])[:, None] * odd
                       * np.exp(-odd * odd * scaled)).sum(axis=0))
    return grid, pdf


def variable_decision_pdf(separation, drift, sv, settings):
    """Integrate normal across-trial drift variability analytically at each bound."""
    grid, zero_pdf = _solve_zero_decision(separation, settings)
    return grid, _variable_pdf(grid, zero_pdf, separation, drift, sv)


def rt_density(grid, pdf, rt, ter, st0):
    """Shift by Ter and, when present, convolve with uniform non-decision time."""
    import numpy as np

    if st0 is None or st0 == 0:
        return np.array([np.interp(rt - ter, grid, row, left=0, right=0) for row in pdf])
    cumulative = np.cumsum(pdf, axis=1) * (grid[1] - grid[0])
    return np.array([
        (np.interp(rt - ter, grid, f, left=0, right=f[-1])
         - np.interp(rt - ter - st0, grid, f, left=0, right=f[-1])) / st0
        for f in cumulative
    ])


class DirectMixtureLikelihood:
    """Observed joint likelihood with shared drift, sv and st0 and optional guesses."""

    def __init__(self, trials, window, settings):
        import numpy as np

        from .ddm import CONDITIONS, validate_trials
        from .mixture import _window

        validate_trials(trials)
        self.settings = settings
        self.window = _window(window) if window is not None else None
        self._last_solution = {}
        self.groups = {}
        for condition in CONDITIONS:
            rows = trials.loc[trials["condition"] == condition]
            rt = rows["rt_s"].to_numpy(dtype=float)
            choice = 1 - rows["choice"].to_numpy(dtype=int)
            guess = np.zeros(len(rt))
            if self.window is not None:
                low, high = self.window
                guess = ((rt >= low) & (rt <= high)) / (2 * (high - low))
            self.groups[condition] = (rt, choice, guess)

    def log_likelihood(self, estimates_like):
        import numpy as np

        from .ddm import _solve_decision

        e = estimates_like
        total = 0.0
        for condition, (rt, choice, guess) in self.groups.items():
            if not len(rt):
                continue
            ter = e[f"t0_{condition}"]
            if np.any(rt - ter > self.settings.horizon):
                raise ValueError("Decision RT exceeds solver horizon; check units or horizon")
            separation = e[f"a_{condition}"]
            variable = "sv" in e
            key = separation if variable else (separation, e["drift"])
            cached = self._last_solution.get(condition)
            if cached is None or cached[0] != key:
                if variable:
                    grid, pdf = _solve_zero_decision(separation, self.settings)
                else:
                    solution, pdf = _solve_decision(separation, e["drift"], self.settings)
                    grid = solution.t_domain
                cached = (key, grid, pdf)
                self._last_solution[condition] = cached
            _, grid, pdf = cached
            if variable:
                pdf = _variable_pdf(grid, pdf, separation, e["drift"], e["sv"])
            densities = rt_density(grid, pdf, rt, ter, e.get("st0"))
            pi = e.get(f"pi_{condition}", 0.0) if self.window is not None else 0.0
            density = (1 - pi) * densities[choice, np.arange(len(rt))] + pi * guess
            if np.any(density <= 0) or not np.isfinite(density).all():
                return -np.inf
            total += float(np.log(density).sum())
        return total


def _direct_bounds(trials, window, variability, settings):
    import numpy as np

    from .ddm import CONDITIONS
    from .mle import DEFAULT_BOUNDS, PARAMETER_NAMES

    names = list(PARAMETER_NAMES)
    bounds = list(DEFAULT_BOUNDS)
    if variability:
        names.extend(("sv", "st0"))
        bounds.extend((SV_BOUNDS, ST0_BOUNDS))
    if window is not None:
        names.extend(("pi_speed", "pi_accuracy"))
        bounds.extend((PI_BOUNDS, PI_BOUNDS))
    bounds = np.array(bounds, dtype=float)
    for index, condition in enumerate(CONDITIONS, start=3):
        rt = trials.loc[trials["condition"] == condition, "rt_s"]
        outside = rt if window is None else rt.loc[~rt.between(*window)]
        bounds[index, 0] = max(bounds[index, 0], rt.max() - settings.horizon)
        if len(outside):
            bounds[index, 1] = min(bounds[index, 1], np.nextafter(outside.min(), -np.inf))
    return names, bounds


def fit_direct(trials, window, variability, starts, settings=None):
    """Fit the observed likelihood from full estimate dictionaries in a unit box."""
    import numpy as np
    from scipy.optimize import minimize

    from .ddm import SolverSettings

    began = perf_counter()
    settings = settings or SolverSettings()
    likelihood = DirectMixtureLikelihood(trials, window, settings)
    names, bounds = _direct_bounds(trials, window, variability, settings)
    lower, upper = bounds.T
    width = upper - lower
    attempts = []
    best = None
    best_evaluation = None

    def unpack(unit):
        return dict(zip(names, map(float, lower + width * unit)))

    def objective(unit):
        nonlocal best_evaluation
        try:
            loss = -likelihood.log_likelihood(unpack(unit))
            if not np.isfinite(loss):
                return np.inf
            if best_evaluation is None or loss < best_evaluation[1]:
                best_evaluation = (unit.copy(), float(loss))
            return loss
        except ValueError:
            return np.inf

    if np.all(width > 0):
        for index, start in enumerate(starts):
            best_evaluation = None
            unit = (np.clip([start[name] for name in names], lower, upper) - lower) / width
            if not np.isfinite(objective(unit)):
                attempts.append({"start": str(index), "success": False,
                                 "message": "invalid starting density", "evaluations": 1,
                                 "log_likelihood": -1e308})
                continue
            fit = minimize(objective, unit, method="Powell", bounds=[(0.0, 1.0)] * len(names),
                           options={"xtol": 1e-5, "ftol": 1e-9, "maxiter": 200})
            if not np.isfinite(fit.fun):
                fit.x, fit.fun = best_evaluation
                fit.success = False
                fit.message = "Powell returned a non-finite point; best finite evaluation retained"
            finite = bool(np.isfinite(fit.fun))
            attempts.append({"start": str(index), "success": bool(fit.success and finite),
                             "message": str(fit.message), "evaluations": int(fit.nfev + 1),
                             "log_likelihood": -float(fit.fun) if finite else -1e308})
            if finite and (best is None or fit.fun < best.fun):
                best = fit
    estimates = unpack(best.x) if best is not None else None
    if estimates is not None:
        estimates["delta_t0"] = estimates["t0_accuracy"] - estimates["t0_speed"]
        estimates["delta_a"] = estimates["a_accuracy"] - estimates["a_speed"]
    return {"success": bool(best is not None and best.success),
            "status": str(best.message) if best is not None else "no finite fit",
            "seconds": perf_counter() - began, "estimates": estimates,
            "nonconverged": bool(best is not None and best.status == 2),
            "log_likelihood": -float(best.fun) if best is not None else -1e308,
            "attempts": attempts, "bounds": bounds.tolist()}


def fit_one(participant, method, trials):
    from .ddm import CONDITIONS

    base, used, window = prepare(method, trials)
    if method in ("mix_wide", "mle_var", "mix_wide_var"):
        import numpy as np

        from .ddm import SolverSettings

        began = perf_counter()
        if method == "mix_wide":
            names, bounds = _direct_bounds(used, window, False, SolverSettings())
            starts = []
            for unit in ((.65, .35, .55, .85, .85), (.50, .60, .65, .60, .60)):
                values = bounds[:5, 0] + np.array(unit) * np.diff(bounds[:5], axis=1).ravel()
                starts.append({**dict(zip(names[:5], values)),
                               "pi_speed": .05, "pi_accuracy": .05})
            ez = fit_record("ez", used, None)
            if ez["success"]:
                e = ez["estimates"]
                starts.append({**e, "drift": (e["drift_speed"] + e["drift_accuracy"]) / 2,
                               "pi_speed": .05, "pi_accuracy": .05})
            record = fit_direct(used, window, False, starts)
        else:
            reference_method = "mix_wide" if method == "mix_wide_var" else "mle"
            reference = (fit_one(participant, reference_method, used) if window is not None
                         else fit_record("mle", used, None))
            starts = []
            if reference["estimates"] is not None:
                for sv, st0, shift in ((.05, .005, 0), (.5, .05, 0), (1.5, .2, .1)):
                    e = reference["estimates"]
                    starts.append({**e, "sv": sv, "st0": st0,
                                   **{f"t0_{c}": e[f"t0_{c}"] - shift for c in CONDITIONS}})
            record = fit_direct(used, window, True, starts)
            record["reference"] = {"method": reference_method,
                                   "log_likelihood": reference["log_likelihood"],
                                   "estimates": reference["estimates"]}
        record["seconds"] = perf_counter() - began
    else:
        record = fit_record(base, used, window)
    counts = {c: int((used["condition"] == c).sum()) for c in CONDITIONS}
    return {
        "participant": int(participant), "method": method,
        "window": list(window) if window is not None else None,
        "n_used": counts,
        "removed": {c: int((trials["condition"] == c).sum()) - counts[c] for c in CONDITIONS},
        **{key: value for key, value in record.items() if key != "removed"},
    }


def observe(trials, condition):
    import numpy as np

    rows = trials.loc[trials["condition"] == condition]
    result = {"n": len(rows), "accuracy": float(rows["choice"].mean())}
    for name, choice in (("correct", 1), ("error", 0)):
        rt = rows.loc[rows["choice"] == choice, "rt_s"].to_numpy()
        result[name] = (np.quantile(rt, QUANTILES).tolist()
                        if len(rt) >= MIN_QUANTILE_TRIALS else None)
    return result


def predict(estimates, condition, window=None, settings=None):
    """Predicted accuracy and correct/error RT quantiles, including any guess component."""
    import numpy as np

    from .ddm import SolverSettings, _solve_decision

    settings = settings or SolverSettings()
    drift = estimates.get(f"drift_{condition}", estimates.get("drift"))
    t0 = estimates[f"t0_{condition}"]
    pi = estimates.get(f"pi_{condition}") or 0.0
    # Absolute RT grid: guess mass can lie before t0.
    rt = np.arange(0, settings.horizon, settings.dt)
    variable = "sv" in estimates or "st0" in estimates
    if variable:
        if "sv" in estimates:
            grid, pdf = variable_decision_pdf(estimates[f"a_{condition}"], drift,
                                             estimates["sv"], settings)
        else:
            solution, pdf = _solve_decision(estimates[f"a_{condition}"], drift, settings)
            grid = solution.t_domain
        density = rt_density(grid, pdf, rt, t0, estimates.get("st0"))
    else:
        solution, pdf = _solve_decision(estimates[f"a_{condition}"], drift, settings)
    cumulative = []
    for index, row in enumerate(pdf):
        ddm = (np.cumsum(density[index]) * settings.dt if variable
               else np.interp(rt - t0, solution.t_domain, np.cumsum(row) * settings.dt, left=0))
        guess = 0.0
        if pi > 0:
            low, high = window
            guess = 0.5 * np.clip((rt - low) / (high - low), 0, 1)
        cumulative.append((1 - pi) * ddm + pi * guess)
    correct, error = cumulative
    return {
        "accuracy": float(correct[-1] / (correct[-1] + error[-1])),
        **{name: np.interp(np.array(QUANTILES) * f[-1], f, rt).tolist()
           for name, f in (("correct", correct), ("error", error))},
    }


def run(output, jobs=1, path=DATA):
    from joblib import Parallel, delayed

    from . import dutilh as worker_module

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fits_path = output / "fits.jsonl"
    done = set()
    if fits_path.exists():
        done = {(r["participant"], r["method"])
                for r in map(json.loads, fits_path.read_text().splitlines())}
    trials = load_trials(path)
    by_participant = {p: rows[["condition", "rt_s", "choice"]].reset_index(drop=True)
                      for p, rows in trials.groupby("participant")}
    # Mixture fits take longest; queue them first.
    order = sorted(METHODS, key=lambda m: not m.startswith("em"))
    tasks = [(p, m) for m in order for p in by_participant if (p, m) not in done]
    results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(worker_module.fit_one)(p, m, by_participant[p]) for p, m in tasks
    )
    with fits_path.open("a") as stream:
        for record in results:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            print(f"participant {record['participant']} {record['method']} {record['status']} "
                  f"({record['seconds']:.1f}s)", flush=True)


def _at_bound(method, estimates):
    if split_method(method)[0] == "ez":
        return False
    near = lambda value, edge: abs(value - edge) < 1e-3
    drifts = [estimates[key] for key in ("drift", "drift_speed", "drift_accuracy") if key in estimates]
    return (any(near(estimates[f"a_{c}"], edge) for c in ("speed", "accuracy") for edge in (.25, 2.5))
            or any(near(abs(drift), 4) for drift in drifts)
            or (method in ("mix_wide", "mle_var", "mix_wide_var")
                and (near(estimates.get("sv", 0), SV_BOUNDS[1])
                     or near(estimates.get("st0", 0), ST0_BOUNDS[1])
                     or any(near(estimates.get(f"pi_{c}", 0), PI_BOUNDS[1])
                            for c in ("speed", "accuracy")))))


def simulate_null(estimates, counts, rng, settings=None):
    """Simulate one participant from a free-drift mixture fit with t0 equal across conditions."""
    import numpy as np
    import pandas as pd

    from .ddm import CONDITIONS, SolverSettings, _solve_decision
    from .mixture import contaminate_trials

    settings = settings or SolverSettings()
    t0 = (estimates["t0_speed"] + estimates["t0_accuracy"]) / 2
    frames = []
    for condition in CONDITIONS:
        solution, _ = _solve_decision(estimates[f"a_{condition}"], estimates[f"drift_{condition}"],
                                      settings)
        sample = solution.sample(k=counts[condition],
                                 seed=int(rng.integers(0, 2**32, dtype=np.uint32)))
        if sample.undecided:
            raise ValueError("Simulation produced undecided trials; increase horizon")
        frame = sample.to_pandas_dataframe(rt_column_name="rt_s")
        frame["rt_s"] += t0
        frame["condition"] = condition
        frames.append(frame[["condition", "rt_s", "choice"]])
    trials = pd.concat(frames, ignore_index=True)
    contaminated = contaminate_trials(
        trials, rng, tuple(estimates[f"pi_{c}"] for c in CONDITIONS), WIDE_WINDOW)
    return contaminated.trials, contaminated.is_guess


def sample_variable(estimates, condition, n, rng, settings=None):
    """Sample the joint choice/RT grid, with uniform within-cell jitter."""
    import numpy as np
    import pandas as pd

    from .ddm import SolverSettings, _solve_decision

    settings = settings or SolverSettings()
    rt = np.arange(0, settings.horizon, settings.dt)
    if "sv" in estimates:
        grid, pdf = variable_decision_pdf(estimates[f"a_{condition}"], estimates["drift"],
                                         estimates["sv"], settings)
    else:
        solution, pdf = _solve_decision(estimates[f"a_{condition}"], estimates["drift"], settings)
        grid = solution.t_domain
    density = rt_density(grid, pdf, rt, estimates[f"t0_{condition}"], estimates.get("st0"))
    mass = density.ravel()
    indices = rng.choice(len(mass), size=n, p=mass / mass.sum())
    return pd.DataFrame({"rt_s": rt[indices % len(rt)] + rng.uniform(0, settings.dt, n),
                         "choice": 1 - indices // len(rt)})


def simulate_var_null(estimates, counts, rng, settings=None):
    """Simulate variability and guesses, setting both conditions' lower t0 edge equal."""
    import pandas as pd

    from .ddm import CONDITIONS
    from .mixture import contaminate_trials

    ter = (estimates["t0_speed"] + estimates["t0_accuracy"]) / 2
    equal = {**estimates, **{f"t0_{c}": ter for c in CONDITIONS}}
    frames = []
    for condition in CONDITIONS:
        frame = sample_variable(equal, condition, counts[condition], rng, settings)
        frame["condition"] = condition
        frames.append(frame[["condition", "rt_s", "choice"]])
    trials = pd.concat(frames, ignore_index=True)
    contaminated = contaminate_trials(
        trials, rng, tuple(estimates[f"pi_{c}"] for c in CONDITIONS), WIDE_WINDOW)
    return contaminated.trials, contaminated.is_guess


def fit_null(participant, repetition, method, estimates, counts, *,
             seed=NULL_SEED, simulate=simulate_null):
    """Worker: regenerate one null dataset (deterministic seed) and fit one method."""
    import numpy as np

    from .ddm import CONDITIONS

    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(participant, repetition)))
    trials, is_guess = simulate(estimates, counts, rng)
    record = fit_one(participant, method, trials)
    record["repetition"] = repetition
    record["guesses"] = {c: int(is_guess[(trials["condition"] == c).to_numpy()].sum()) for c in CONDITIONS}
    return record


def run_null(output, repetitions, jobs=1, source=ROOT / "dutilh_results", path=DATA, *,
             methods=NULL_METHODS, generator=NULL_SOURCE, seed=NULL_SEED, simulate=simulate_null):
    from joblib import Parallel, delayed

    from . import dutilh as worker_module
    from .ddm import CONDITIONS

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fits = [json.loads(line) for line in (Path(source) / "fits.jsonl").read_text().splitlines()]
    generators = {r["participant"]: r for r in fits if r["method"] == generator}
    if len(generators) != 20 or not all(r["success"] for r in generators.values()):
        raise ValueError(f"Need a successful {generator} fit for all 20 participants first")
    trials = load_trials(path)
    counts = {p: {c: int(((rows["condition"] == c)).sum()) for c in CONDITIONS}
              for p, rows in trials.groupby("participant")}
    fits_path = output / "fits.jsonl"
    done = set()
    if fits_path.exists():
        done = {(r["participant"], r["repetition"], r["method"])
                for r in map(json.loads, fits_path.read_text().splitlines())}
    order = sorted(methods, key=lambda m: not m.startswith("em"))
    tasks = [(p, rep, m) for m in order for p in sorted(generators) for rep in range(repetitions)
             if (p, rep, m) not in done]
    results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(worker_module.fit_null)(p, rep, m, generators[p]["estimates"], counts[p],
                                        seed=seed, simulate=simulate)
        for p, rep, m in tasks
    )
    with fits_path.open("a") as stream:
        for record in results:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            print(f"null participant {record['participant']} rep {record['repetition']} "
                  f"{record['method']} {record['status']} ({record['seconds']:.1f}s)", flush=True)


def report_null(output, source=ROOT / "dutilh_results", *, methods=NULL_METHODS,
                title="Real estimates vs simulations with equal t0, each participant's own free-drift\n"
                      "mixture fit and guess rates · mean and 95% t interval across 20 participants"):
    """Compare each method's mean t0 difference on null simulations with its real-data value."""
    import numpy as np
    from scipy.stats import t

    from .benchmark_report import figure_setup, save, write_csv

    output = Path(output)
    fits = [json.loads(line) for line in (output / "fits.jsonl").read_text().splitlines()]
    real = {(r["participant"], r["method"]): r["estimates"]["delta_t0"] * 1000
            for r in map(json.loads, (Path(source) / "fits.jsonl").read_text().splitlines())
            if r["success"]}

    def interval(values):
        values = np.asarray(values, dtype=float)
        n = len(values)
        if n < 2:
            return (float(values.mean()) if n else None), None, None
        half = float(t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
        return float(values.mean()), float(values.mean()) - half, float(values.mean()) + half

    participant_rows, summary_rows = [], []
    for method in methods:
        records = [r for r in fits if r["method"] == method]
        per_participant = {}
        for r in records:
            if r["success"]:
                per_participant.setdefault(r["participant"], []).append(r["estimates"]["delta_t0"] * 1000)
        for p in sorted(per_participant):
            values = per_participant[p]
            participant_rows.append({
                "participant": p, "method": method, "simulations": len(values),
                "null_delta_t0_mean_ms": float(np.mean(values)),
                "null_delta_t0_sd_ms": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "real_delta_t0_ms": real.get((p, method)),
            })
        # Participants are the independent units: average within, then across participants.
        means = [np.mean(v) for v in per_participant.values()]
        null_mean, null_lower, null_upper = interval(means)
        real_values = [real[p, method] for p in per_participant if (p, method) in real]
        real_mean, real_lower, real_upper = interval(real_values)
        summary_rows.append({
            "method": method, "simulations": len(records),
            "successful": sum(r["success"] for r in records),
            "failed": sum(not r["success"] for r in records),
            "participants": len(per_participant),
            "null_delta_t0_mean_ms": null_mean, "null_ci_lower_ms": null_lower,
            "null_ci_upper_ms": null_upper,
            "real_delta_t0_mean_ms": real_mean, "real_ci_lower_ms": real_lower,
            "real_ci_upper_ms": real_upper,
            "real_minus_null_ms": (real_mean - null_mean
                                   if real_mean is not None and null_mean is not None else None),
        })
    write_csv(output / "null_participants.csv", participant_rows)
    write_csv(output / "null_summary.csv", summary_rows)

    plt = figure_setup()
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    x = np.arange(len(methods))
    for offset, prefix, color, label in ((-.12, "real", "black", "Real Dutilh data"),
                                         (.12, "null", "#c05424", "Simulated true null")):
        for xi, row in zip(x, summary_rows):
            mean = row[f"{prefix}_delta_t0_mean_ms"]
            if mean is None or row[f"{prefix}_ci_lower_ms"] is None:
                continue
            ax.errorbar(xi + offset, mean, yerr=[[mean - row[f"{prefix}_ci_lower_ms"]],
                                                 [row[f"{prefix}_ci_upper_ms"] - mean]],
                        fmt="o", color=color, capsize=3, label=label if xi == 0 else None)
    ax.axhline(0, color=".45", lw=.8)
    ax.set_xticks(x, [LABELS[m] for m in methods], fontsize=8)
    ax.set_ylabel("Accuracy − speed t0 (ms)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    save(plt, fig, output, "null_vs_real")
    for row in summary_rows:
        print(f"{row['method']}: null {row['null_delta_t0_mean_ms']:+.1f} ms, "
              f"real {row['real_delta_t0_mean_ms']:+.1f} ms, failed {row['failed']}")


def report(output, path=DATA):
    import numpy as np
    from scipy.stats import spearmanr, t

    from .benchmark_report import figure_setup, save, write_csv
    from .ddm import CONDITIONS

    output = Path(output)
    fits = [json.loads(line) for line in (output / "fits.jsonl").read_text().splitlines()]
    fits.sort(key=lambda r: (r["participant"], METHODS.index(r["method"])))
    trials = load_trials(path)
    by_participant = {p: rows[["condition", "rt_s", "choice"]].reset_index(drop=True)
                      for p, rows in trials.groupby("participant")}

    estimate_rows = []
    delta = {}
    for record in fits:
        e = record["estimates"] if record["success"] else None
        row = {"participant": record["participant"], "method": record["method"],
               "success": record["success"], "status": json.dumps(record["status"]),
               "seconds": record["seconds"],
               "n_speed": record["n_used"]["speed"], "n_accuracy": record["n_used"]["accuracy"],
               "removed_speed": record["removed"]["speed"],
               "removed_accuracy": record["removed"]["accuracy"]}
        for key in ("drift", "drift_speed", "drift_accuracy", "a_speed", "a_accuracy",
                    "t0_speed", "t0_accuracy"):
            row[key] = e.get(key) if e else None
        row["delta_t0_ms"] = e["delta_t0"] * 1000 if e else None
        row["delta_a"] = e["delta_a"] if e else None
        row["pi_speed"] = e.get("pi_speed") if e else None
        row["pi_accuracy"] = e.get("pi_accuracy") if e else None
        row["sv"] = e.get("sv") if e else None
        row["st0"] = e.get("st0") if e else None
        row["at_bound"] = _at_bound(record["method"], e) if e else None
        estimate_rows.append(row)
        if e:
            delta[record["participant"], record["method"]] = row["delta_t0_ms"]
    write_csv(output / "estimates.csv", estimate_rows)

    def difference(p, first, second):
        if (p, first) in delta and (p, second) in delta:
            return delta[p, first] - delta[p, second]
        return None

    participant_rows = []
    for p, rows in by_participant.items():
        speed = rows.loc[rows["condition"] == "speed", "rt_s"]
        row = {"participant": p, "n_speed": len(speed),
               "n_accuracy": int((rows["condition"] == "accuracy").sum()),
               "speed_lt150": int((speed < .15).sum()), "speed_lt200": int((speed < .2).sum()),
               "speed_lt250": int((speed < .25).sum()),
               "min_rt_speed": float(speed.min()),
               "min_rt_accuracy": float(rows.loc[rows["condition"] == "accuracy", "rt_s"].min())}
        row.update({f"delta_t0_ms_{m}": delta.get((p, m)) for m in METHODS})
        row["mle_minus_em_wide_ms"] = difference(p, "mle", "em_wide")
        row["mle_minus_mle_trim250_ms"] = difference(p, "mle", "mle_trim250")
        row["mle_trim250_minus_em_wide_ms"] = difference(p, "mle_trim250", "em_wide")
        participant_rows.append(row)
    write_csv(output / "participants.csv", participant_rows)

    check_rows = []
    for record in fits:
        if not record["success"]:
            continue
        p, method = record["participant"], record["method"]
        _, used, _ = prepare(method, by_participant[p])
        for condition in CONDITIONS:
            observed = observe(used, condition)
            predicted = predict(record["estimates"], condition, record["window"])
            base = {"participant": p, "method": method, "condition": condition}
            check_rows.append({**base, "statistic": "accuracy", "observed": observed["accuracy"],
                               "predicted": predicted["accuracy"], "n": observed["n"]})
            for name in ("correct", "error"):
                if observed[name] is None:
                    continue
                n = int(((used["condition"] == condition)
                         & (used["choice"] == (name == "correct"))).sum())
                for q, obs, pred in zip(QUANTILES, observed[name], predicted[name]):
                    check_rows.append({**base, "statistic": f"{name}_q{round(q * 100)}",
                                       "observed": obs, "predicted": pred, "n": n})
    write_csv(output / "fit_check.csv", check_rows)

    summary_rows = []
    for method in METHODS:
        records = [r for r in fits if r["method"] == method]
        values = np.array([delta[r["participant"], method] for r in records if r["success"]])
        deltas_a = np.array([r["estimates"]["delta_a"] for r in records if r["success"]])
        checks = [r for r in check_rows if r["method"] == method]

        def mae(prefix, scale=1.0):
            errors = [abs(r["observed"] - r["predicted"]) for r in checks
                      if r["statistic"].startswith(prefix)]
            return float(np.mean(errors) * scale) if errors else None

        n = len(values)
        half = float(t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        summary_rows.append({
            "method": method, "participants": len(records), "successful": n,
            "failed": len(records) - n,
            "delta_t0_mean_ms": float(values.mean()) if n else None,
            "delta_t0_sd_ms": float(values.std(ddof=1)) if n > 1 else None,
            "delta_t0_ci_lower_ms": float(values.mean()) - half if half is not None else None,
            "delta_t0_ci_upper_ms": float(values.mean()) + half if half is not None else None,
            "delta_t0_positive": int((values > 0).sum()),
            "delta_a_mean": float(deltas_a.mean()) if n else None,
            "delta_a_sd": float(deltas_a.std(ddof=1)) if n > 1 else None,
            "accuracy_mae": mae("accuracy"),
            "correct_quantile_mae_ms": mae("correct_", 1000),
            "error_quantile_mae_ms": mae("error_", 1000),
        })
    write_csv(output / "summary.csv", summary_rows)

    pairs = [(r["speed_lt250"], r["mle_minus_em_wide_ms"]) for r in participant_rows
             if r["mle_minus_em_wide_ms"] is not None]
    rho = spearmanr(*zip(*pairs)) if len(pairs) > 2 else None
    print(f"Spearman(speed_lt250, mle_minus_em_wide_ms) over {len(pairs)} participants: "
          + (f"rho={rho.statistic:.3f}, p={rho.pvalue:.3g}" if rho else "n/a"))

    plt = figure_setup()
    fig, ax = plt.subplots(figsize=(13, 4.2), layout="constrained")
    x = np.arange(len(METHODS))
    for p in by_participant:
        ax.plot(x, [delta.get((p, m), np.nan) for m in METHODS], color=".75", lw=.7, zorder=1)
        ax.scatter(x, [delta.get((p, m), np.nan) for m in METHODS], color=".45", s=10, zorder=2)
    for row, xi in zip(summary_rows, x):
        if row["delta_t0_mean_ms"] is not None and row["delta_t0_ci_lower_ms"] is not None:
            mean = row["delta_t0_mean_ms"]
            ax.errorbar(xi, mean, yerr=[[mean - row["delta_t0_ci_lower_ms"]],
                                        [row["delta_t0_ci_upper_ms"] - mean]],
                        fmt="o", color="black", capsize=3, zorder=3)
    ax.axhline(0, color=".45", lw=.8)
    ax.set_xticks(x, [LABELS[m] for m in METHODS], fontsize=8)
    ax.set_ylabel("Accuracy − speed t0 (ms)")
    ax.set_title("Dutilh et al. (2019), hard unbiased trials · one line per participant\n"
                 "Black: mean and 95% t interval across participants", fontsize=10)
    save(plt, fig, output, "delta_t0_by_method")

    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    for key, filled, label in (("mle_minus_em_wide_ms", True, "MLE − EM (1–300 ms window)"),
                               ("mle_minus_mle_trim250_ms", False, "MLE − MLE trimmed at 250 ms")):
        points = [(r["speed_lt250"], r[key], r["participant"]) for r in participant_rows
                  if r[key] is not None]
        if not points:
            continue
        xs, ys, ids = zip(*points)
        ax.scatter(xs, ys, label=label, color="#c05424",
                   facecolors="#c05424" if filled else "none", edgecolors="#c05424", s=28)
        for xi, yi, pid in zip(xs, ys, ids):
            ax.annotate(str(pid), (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color=".45", lw=.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=-0.3)
    ax.set_xlabel("Speed-condition responses faster than 250 ms")
    ax.set_ylabel("Difference in accuracy − speed t0 (ms)")
    ax.set_title("How much standard MLE's t0 difference exceeds the alternatives", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    save(plt, fig, output, "mle_inflation_vs_fast_responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--null-repetitions", type=int, default=0,
                        help="Instead of fitting the real data, fit this many null simulations per "
                             "participant (needs the real-data em_wide_freev fits)")
    parser.add_argument("--var-null-repetitions", type=int, default=0,
                        help="Fit this many variability-null simulations per participant "
                             "(needs the real-data mix_wide_var fits)")
    args = parser.parse_args()
    if args.jobs < 1 or args.null_repetitions < 0:
        parser.error("--jobs must be positive and --null-repetitions nonnegative")
    if args.var_null_repetitions < 0:
        parser.error("--var-null-repetitions must be nonnegative")
    if args.null_repetitions and args.var_null_repetitions:
        parser.error("--null-repetitions and --var-null-repetitions are mutually exclusive")
    for variable in THREAD_LIMITS:
        os.environ[variable] = "1"
    if args.var_null_repetitions:
        output = args.output or ROOT / "dutilh_var_null"
        run_null(output, args.var_null_repetitions, args.jobs, methods=VAR_NULL_METHODS,
                 generator=VAR_NULL_SOURCE, seed=VAR_NULL_SEED, simulate=simulate_var_null)
        report_null(output, methods=VAR_NULL_METHODS,
                    title="Real estimates vs simulations with equal t0, each participant's own\n"
                          "sv + st0 mixture fit and guess rates · mean and 95% t interval")
    elif args.null_repetitions:
        output = args.output or ROOT / "dutilh_null"
        run_null(output, args.null_repetitions, args.jobs)
        report_null(output)
    else:
        output = args.output or ROOT / "dutilh_results"
        run(output, args.jobs)
        report(output)


if __name__ == "__main__":
    main()
