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


METHODS = ("ez", "mle", "em")
ROBUSTNESS = ("overlap", "misspecified", "equal")
STUDIES = ("calibration", "main", *ROBUSTNESS)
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


def validate(config):
    import math

    for key in ("seed", "calibration_repetitions", "main_repetitions", "robustness_repetitions"):
        minimum = 1 if key == "calibration_repetitions" else 0
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}")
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
    for key in ("fast_window", "overlap_window", "misspecified_window"):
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
    window = config["overlap_window" if spec.study == "overlap" else "fast_window"]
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


def fit_record(method, trials, window):
    from .mixture_experiments import _fit_record

    fit, record = _fit_record(method, trials, window)
    record["nonconverged"] = (
        method != "ez" and not record["success"]
        and "iteration" in fit.status.lower()
        and ("limit" in fit.status.lower() or "maximum" in fit.status.lower())
    )
    if method == "ez" and not fit.success:
        record["condition_estimates"] = {"speed": asdict(fit.speed), "accuracy": asdict(fit.accuracy)}
    if method == "mle":
        record["bounds"] = fit.bounds
    return record


def run(config, output):
    # Set before numerical imports when using the CLI.
    for variable in THREAD_LIMITS:
        os.environ[variable] = "1"

    validate(config)
    output = Path(output)
    metadata = json.dumps({
        "schema": 2, "config": config,
        "versions": {name: version(name) for name in ("numpy", "scipy", "pandas", "pyddm")},
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).resolve().parent.glob("*.py")
            if path.name != "benchmark_report.py"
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
            """)
            stored = db.execute("SELECT json FROM manifest WHERE id=1").fetchone()
            if stored is not None and stored[0] != metadata:
                raise ValueError("Configuration, source, or numerical versions differ from the checkpoint")
            db.execute("INSERT OR IGNORE INTO manifest VALUES (1, ?)", (metadata,))
            db.commit()
            for spec in datasets(config):
                completed = {row[0] for row in db.execute(
                    "SELECT method FROM fits WHERE dataset=?", (spec.key,)
                )}
                if completed == set(METHODS):
                    continue
                trials, data = generate(config, spec)
                previous = db.execute("SELECT json FROM datasets WHERE id=?", (spec.key,)).fetchone()
                if previous is not None and json.loads(previous[0])["dataset_sha256"] != data["dataset_sha256"]:
                    raise RuntimeError(f"Regenerated dataset differs from checkpoint for {spec.key}")
                db.execute("INSERT OR IGNORE INTO datasets VALUES (?, ?)",
                           (spec.key, json.dumps(data, allow_nan=False)))
                db.commit()
                for method in METHODS:
                    if method in completed:
                        continue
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
    if sum(1 for _ in datasets(config)) > 30 and not args.allow_large_run:
        parser.error("Large benchmark requires a separate review and --allow-large-run")
    run(config, output)


if __name__ == "__main__":
    main()
