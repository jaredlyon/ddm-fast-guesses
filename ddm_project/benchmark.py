"""Run a serial, checkpointed factorial evaluation of the three DDM estimators."""

import argparse
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter


TRIM_CUTOFFS_MS = (200, 250)
METHODS = ("ez", "mle", "em",
           *(f"{base}_trim{ms}" for ms in TRIM_CUTOFFS_MS for base in ("ez", "mle")),
           "mle_freev", "em_freev")
FREE_DRIFT = "_freev"
ROBUSTNESS = ("overlap", "misspecified", "equal")
STUDIES = ("calibration", "main", *ROBUSTNESS, "straddle")
ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@dataclass(frozen=True)
class Dataset:
    study: str
    n: int
    speed_rate: float
    accuracy_rate: float
    delta_ms: float
    repetition: int

    @property
    def key(self):
        return json.dumps(list(asdict(self).values()), separators=(",", ":"))


def datasets(config):
    sizes = config["trial_counts"]
    deltas = config["delta_t0_ms"]
    rate = config["robustness_rate"]
    for n, repetition in product(sizes, range(config["calibration_repetitions"])):
        yield Dataset("calibration", n, 0, 0, 0, repetition)
    for n, speed, delta, repetition in product(sizes, config["speed_rates"], deltas,
                                               range(config["main_repetitions"])):
        yield Dataset("main", n, speed, 0, delta, repetition)
    for study, n, delta, repetition in product(
        ROBUSTNESS, config["robustness_trial_counts"], deltas,
        range(config["robustness_repetitions"])
    ):
        yield Dataset(study, n, rate, rate if study == "equal" else 0, delta, repetition)
    for n, delta, repetition in product(sizes, deltas, range(config.get("straddle_repetitions", 0))):
        yield Dataset("straddle", n, rate, 0, delta, repetition)


def validate(config):
    import math

    for key in ("seed", "calibration_repetitions", "main_repetitions", "robustness_repetitions"):
        minimum = 1 if key == "calibration_repetitions" else 0
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}")
    straddle = config.get("straddle_repetitions", 0)
    if type(straddle) is not int or straddle < 0 or (straddle and "straddle_window" not in config):
        raise ValueError("Invalid straddle_repetitions")
    sizes = config["trial_counts"]
    if not sizes or any(type(n) is not int or n < 2 for n in sizes):
        raise ValueError("Trial counts must be integers of at least two")
    if set(config["robustness_trial_counts"]) - set(sizes):
        raise ValueError("Robustness trial counts require matching calibration counts")
    for key in ("trial_counts", "robustness_trial_counts", "speed_rates", "delta_t0_ms"):
        if len(set(config[key])) != len(config[key]):
            raise ValueError(f"Duplicate values in {key}")
    if not config["speed_rates"] or not config["delta_t0_ms"]:
        raise ValueError("Main factorial levels must be nonempty")
    if any(not 0 <= rate <= 1 for rate in [*config["speed_rates"], config["robustness_rate"]]):
        raise ValueError("Guess rates must be probabilities")
    for key in ("fast_window", "overlap_window", "misspecified_window",
                *(("straddle_window",) if "straddle_window" in config else ())):
        lo, hi = config[key]
        if not (0 < lo < hi and math.isfinite(hi)):
            raise ValueError(f"Invalid {key}")
    for delta in [0, *config["delta_t0_ms"]]:
        parameters(config, delta)


def parameters(config, delta_ms):
    from .ddm import DDMParameters

    base = config["parameters"]
    return DDMParameters(**base, t0_accuracy=round(base["t0_speed"] + delta_ms / 1000, 12))


def generate(config, spec):
    import numpy as np

    from .ddm import CONDITIONS, SolverSettings, simulate_clean
    from .mixture import contaminate_trials

    params = parameters(config, spec.delta_ms)
    settings = SolverSettings()
    window = config[{"overlap": "overlap_window", "straddle": "straddle_window"}.get(spec.study, "fast_window")]
    fit_window = config["misspecified_window"] if spec.study == "misspecified" else window
    digest = sha256(spec.key.encode()).digest()
    spawn_key = tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4))
    clean_seed, guess_seed = np.random.SeedSequence(config["seed"], spawn_key=spawn_key).spawn(2)
    start = perf_counter()
    clean = simulate_clean(params, dict.fromkeys(CONDITIONS, spec.n),
                           np.random.default_rng(clean_seed), settings).trials
    rates = dict(zip(CONDITIONS, (spec.speed_rate, spec.accuracy_rate)))
    contaminated = contaminate_trials(clean, np.random.default_rng(guess_seed),
                                      tuple(rates.values()), window)
    observed = contaminated.trials
    return observed, {
        **asdict(spec),
        "truth": {**asdict(params), "delta_t0": params.delta_t0,
                  "delta_a": params.a_accuracy - params.a_speed},
        "solver_settings": asdict(settings),
        "clean_seed": clean_seed.state,
        "guess_seed": guess_seed.state,
        "generating_window": window,
        "fitted_window": fit_window,
        "generating_rates": rates,
        "realized_rates": {
            c: float(contaminated.is_guess[observed.condition == c].mean()) for c in CONDITIONS
        },
        "ordinary_trials_in_generating_window": {
            c: int(((observed.condition == c) & ~contaminated.is_guess
                    & clean.rt_s.between(*window)).sum()) for c in CONDITIONS
        },
        "dataset_sha256": sha256(observed.to_csv(index=False).encode()).hexdigest(),
        "generation_seconds": perf_counter() - start,
    }


def split_method(method):
    """Return (base estimator, trim cutoff in seconds or None)."""
    base, _, cutoff_ms = method.partition("_trim")
    return base, int(cutoff_ms) / 1000 if cutoff_ms else None


def trim_trials(trials, cutoff_s):
    """Drop responses faster than the cutoff in both conditions."""
    return trials.loc[trials["rt_s"] >= cutoff_s].reset_index(drop=True)


# EM's built-in starting boundary for each condition's slot (mixture._starts).
START_SEPARATION = {"speed": 1.0, "accuracy": 1.45}


def _matched_start_em_record(doubled, window, condition):
    """Mixture EM on a doubled table, starting both slots at the condition's own boundary.

    EM's default starts put the speed boundary in the speed slot; with accuracy trials copied
    there, a slow response can have zero density at every start ("no finite EM start").
    """
    from dataclasses import asdict, replace
    from time import perf_counter

    import numpy as np

    from .ddm import SolverSettings
    from .mixture import MixtureLikelihood, _bounds, _starts, fit_em
    from .mixture_experiments import _record, _values
    from .mle import DEFAULT_BOUNDS

    start = perf_counter()
    a = START_SEPARATION[condition]
    model = MixtureLikelihood(doubled, window, SolverSettings())
    starts = [(replace(params, a_speed=a, a_accuracy=a), rates)
              for params, rates in _starts(model, _bounds(DEFAULT_BOUNDS))]
    fit = fit_em(doubled, window, starts=starts)
    record = _record(fit.success, fit.status, perf_counter() - start, _values(fit, "em"))
    record["log_likelihood"] = fit.log_likelihood if np.isfinite(fit.log_likelihood) else None
    record["attempts"] = [asdict(attempt) for attempt in fit.attempts]
    for attempt in record["attempts"]:
        if "log_likelihood" in attempt and not np.isfinite(attempt["log_likelihood"]):
            attempt["log_likelihood"] = None
    return fit, record


def _free_drift_record(base, trials, window):
    """Fit drift, boundary, t0 (and guess rate) separately in each condition.

    With a free drift the conditions share no parameter, so the joint fit splits by condition.
    Copying one condition's trials into both slots makes the shared-drift estimator an exact
    fit of that condition alone; the slot matching the condition supplies its estimates.
    """
    import pandas as pd

    from .ddm import CONDITIONS
    from .mixture_experiments import _fit_record

    record = {"success": True, "status": {}, "seconds": 0.0, "nonconverged": False,
              "estimates": {}, "condition_fits": {}}
    for condition in CONDITIONS:
        rows = trials.loc[trials["condition"] == condition, ["rt_s", "choice"]]
        doubled = pd.concat([rows.assign(condition=slot) for slot in CONDITIONS], ignore_index=True)
        fit, part = (_matched_start_em_record(doubled, window, condition) if base == "em"
                     else _fit_record(base, doubled, window))
        status = fit.status.lower()
        record["success"] &= part["success"]
        record["nonconverged"] |= (not part["success"] and "iteration" in status
                                   and ("limit" in status or "maximum" in status))
        record["status"][condition] = part["status"]
        record["seconds"] += part["seconds"]
        record["condition_fits"][condition] = part
        if part["estimates"] is not None:
            e = part["estimates"]
            record["estimates"].update({
                f"drift_{condition}": e["drift"], f"a_{condition}": e[f"a_{condition}"],
                f"t0_{condition}": e[f"t0_{condition}"],
                **({f"pi_{condition}": e[f"pi_{condition}"]} if f"pi_{condition}" in e else {}),
            })
    if record["success"]:
        e = record["estimates"]
        e["delta_t0"] = e["t0_accuracy"] - e["t0_speed"]
        e["delta_a"] = e["a_accuracy"] - e["a_speed"]
    else:
        record["estimates"] = None
    return record


def _extendable(stored, new):
    """True when only source hashes changed and the config gained keys without changing any."""
    if {k: v for k, v in stored.items() if k not in ("source_sha256", "config")} != \
            {k: v for k, v in new.items() if k not in ("source_sha256", "config")}:
        return False
    return all(key in new["config"] and new["config"][key] == value
               for key, value in stored["config"].items())


def fit_record(method, trials, window):
    from .ddm import CONDITIONS
    from .mixture_experiments import _fit_record

    if method.endswith(FREE_DRIFT):
        return _free_drift_record(method.removesuffix(FREE_DRIFT), trials, window)
    base, cutoff = split_method(method)
    removed = None
    if cutoff is not None:
        removed = {c: int(((trials["condition"] == c) & (trials["rt_s"] < cutoff)).sum())
                   for c in CONDITIONS}
        trials = trim_trials(trials, cutoff)
    fit, record = _fit_record(base, trials, window)
    record["nonconverged"] = (
        base != "ez" and not record["success"]
        and "iteration" in fit.status.lower()
        and ("limit" in fit.status.lower() or "maximum" in fit.status.lower())
    )
    if base == "ez" and not fit.success:
        record["condition_estimates"] = {"speed": asdict(fit.speed), "accuracy": asdict(fit.accuracy)}
    if base == "mle":
        record["bounds"] = fit.bounds
    if removed is not None:
        record["removed"] = removed
    return record


def _store_dataset(db, key, data):
    previous = db.execute("SELECT json FROM datasets WHERE id=?", (key,)).fetchone()
    if previous is not None and json.loads(previous[0])["dataset_sha256"] != data["dataset_sha256"]:
        raise RuntimeError(f"Regenerated dataset differs from checkpoint for {key}")
    db.execute("INSERT OR IGNORE INTO datasets VALUES (?, ?)",
               (key, json.dumps(data, allow_nan=False)))


def _fit_dataset(config, fields, methods):
    """Worker: regenerate one dataset and fit the requested methods."""
    spec = Dataset(**fields)
    trials, data = generate(config, spec)
    return spec.key, data, [(method, fit_record(method, trials, data["fitted_window"]))
                            for method in methods]


def run(config, output, *, jobs=1, extend=False):
    # Set before numerical imports when using the CLI.
    for variable in THREAD_LIMITS:
        os.environ[variable] = "1"

    if type(jobs) is not int or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    validate(config)
    output = Path(output)
    metadata = json.dumps({
        "schema": 2, "config": config,
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "pyddm")},
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).resolve().parent.glob("*.py")
            if path.name not in ("benchmark_report.py", "dutilh.py")
        },
    }, sort_keys=True, allow_nan=False)
    with (ROOT / ".benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A benchmark process is already running in this development copy") from error
        if output.exists() and any(output.iterdir()) and not (output / "benchmark.sqlite3").is_file():
            raise ValueError("Output directory is nonempty and has no benchmark checkpoint")
        output.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(output / "benchmark.sqlite3") as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), json TEXT);
                CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, json TEXT);
                CREATE TABLE IF NOT EXISTS fits (
                    dataset TEXT, method TEXT, json TEXT, PRIMARY KEY(dataset, method)
                );
                CREATE TABLE IF NOT EXISTS manifest_history (
                    json TEXT NOT NULL, replaced_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)
            stored = db.execute("SELECT json FROM manifest WHERE id=1").fetchone()
            if stored is not None and stored[0] != metadata:
                if not extend or not _extendable(json.loads(stored[0]), json.loads(metadata)):
                    raise ValueError("Configuration, source, or numerical versions differ from the checkpoint")
                db.execute("INSERT INTO manifest_history (json) VALUES (?)", stored)
                db.execute("UPDATE manifest SET json=? WHERE id=1", (metadata,))
            db.execute("INSERT OR IGNORE INTO manifest VALUES (1, ?)", (metadata,))
            db.commit()
            pending = []
            for spec in datasets(config):
                completed = {row[0] for row in db.execute(
                    "SELECT method FROM fits WHERE dataset=?", (spec.key,)
                )}
                missing = [method for method in METHODS if method not in completed]
                if missing:
                    pending.append((spec, missing))
            if jobs > 1:
                from joblib import Parallel, delayed

                from . import benchmark as worker_module

                results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
                    delayed(worker_module._fit_dataset)(config, asdict(spec), missing)
                    for spec, missing in pending
                )
                for key, data, records in results:
                    _store_dataset(db, key, data)
                    for method, record in records:
                        db.execute("INSERT INTO fits VALUES (?, ?, ?)",
                                   (key, method, json.dumps(record, allow_nan=False)))
                        print(f"{key} {method} {record['status']} ({record['seconds']:.2f}s)", flush=True)
                    db.commit()
                return
            for spec, missing in pending:
                trials, data = generate(config, spec)
                _store_dataset(db, spec.key, data)
                db.commit()
                for method in missing:
                    record = fit_record(method, trials, data["fitted_window"])
                    db.execute("INSERT INTO fits VALUES (?, ?, ?)",
                               (spec.key, method, json.dumps(record, allow_nan=False)))
                    db.commit()
                    print(f"{spec.key} {method} {record['status']} ({record['seconds']:.2f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate and count datasets without fitting or opening a checkpoint")
    parser.add_argument("--allow-large-run", action="store_true",
                        help="Enable runs above 30 datasets after a separate review")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Worker processes; 1 keeps the serial per-fit path")
    parser.add_argument("--extend", action="store_true",
                        help="Adopt changed source files on an existing checkpoint and fit only "
                             "missing methods; the previous manifest is kept in manifest_history")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate(config)
    output = args.output
    if "output_directory" in config:
        configured = args.config.parent / config["output_directory"]
        if output is not None and output.resolve() != configured.resolve():
            parser.error("Output must match the staged configuration's output_directory")
        output = configured
    if output is None:
        parser.error("An output directory is required")
    if args.validate_only:
        from collections import Counter

        counts = Counter(spec.study for spec in datasets(config))
        print(json.dumps({"output_directory": str(output.resolve()), "datasets": dict(counts),
                          "fits": sum(counts.values()) * len(METHODS)}))
        return
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be between one and eight")
    if sum(1 for _ in datasets(config)) > 30 and not args.allow_large_run:
        parser.error("Large benchmark requires a separate review and --allow-large-run")
    run(config, output, jobs=args.jobs, extend=args.extend)


if __name__ == "__main__":
    main()
