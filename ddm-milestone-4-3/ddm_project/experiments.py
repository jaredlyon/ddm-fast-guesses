"""Run a small, reproducible clean recovery study."""

import argparse
from dataclasses import asdict, replace
import json
from time import perf_counter

import numpy as np
import pyddm
from scipy.optimize import differential_evolution

from .ddm import (CONDITIONS, DDMLikelihood, NULL, POSITIVE_CONTROL,
                  DDMParameters, SolverSettings, simulate_clean)
from .ez import fit_ez
from .mle import PARAMETER_NAMES, fit_mle


def _mle_values(fit):
    return {**asdict(fit.parameters), "delta_t0": fit.delta_t0}


def _ez_values(fit):
    values = {"delta_t0": fit.delta_t0}
    for condition in CONDITIONS:
        estimate = getattr(fit, condition)
        values.update({f"drift_{condition}": estimate.drift,
                       f"a_{condition}": estimate.separation,
                       f"t0_{condition}": estimate.t0})
    return values


def native_comparison(trials, project_fit, settings, seed):
    """Fit the same trials with PyDDM's native rounded-grid likelihood."""
    def bound(condition, a_speed, a_accuracy):
        return (a_speed if condition == "speed" else a_accuracy) / 2

    def nondecision(condition, t0_speed, t0_accuracy):
        return t0_speed if condition == "speed" else t0_accuracy

    bounds = dict(zip(PARAMETER_NAMES, project_fit.bounds))
    # Restrict the native search to full grid shifts strictly below the first RT.
    for condition in CONDITIONS:
        name = f"t0_{condition}"
        lower, upper = bounds[name]
        bounds[name] = (lower, upper - settings.dt)
    model = pyddm.gddm(
        drift="drift", bound=bound, nondecision=nondecision, noise=1,
        starting_position=0, mixture_coef=0, conditions=["condition"],
        parameters=bounds, dt=settings.dt, T_dur=settings.horizon,
    )
    sample = pyddm.Sample.from_pandas_dataframe(trials, "rt_s", "choice")
    optimization = None

    def optimize(objective, *, x_0, constraints):
        nonlocal optimization
        optimization = differential_evolution(
            objective, constraints, rng=np.random.default_rng(seed), maxiter=100,
            popsize=8, tol=1e-6, polish=False,
        )
        return optimization

    start = perf_counter()
    model.fit(sample, verbose=False, fitting_method=optimize)
    elapsed = perf_counter() - start
    names = model.get_model_parameter_names()
    fitted = dict(zip(names, map(float, model.get_model_parameters())))
    params = DDMParameters(**fitted)
    likelihood = DDMLikelihood(trials, settings)
    return {
        "project": _mle_values(project_fit),
        "native": {**asdict(params), "delta_t0": params.delta_t0},
        "project_log_likelihood": project_fit.log_likelihood,
        "native_log_likelihood": -float(model.fitresult.value()),
        "native_parameters_on_project_likelihood": likelihood.log_likelihood(params),
        "native_success": bool(optimization.success),
        "native_fit_message": str(optimization.message),
        "native_evaluations": optimization.nfev,
        "native_seconds": elapsed,
    }


def run_recovery(repetitions=3, n_per_condition=500, seed=275, validate=False):
    settings = SolverSettings()
    root = np.random.SeedSequence(seed)
    counts = dict.fromkeys(CONDITIONS, n_per_condition)
    report = {"seed": seed, "repetitions": repetitions, "n_per_condition": n_per_condition,
              "settings": asdict(settings), "scenarios": {}}
    for scenario, truth in (("null", NULL), ("positive_control", POSITIVE_CONTROL)):
        records = {"ez": [], "mle": []}
        for index, child_seed in enumerate(root.spawn(repetitions)):
            sim = simulate_clean(truth, counts, np.random.default_rng(child_seed), settings)
            for name, estimator, values in (
                ("ez", fit_ez, _ez_values),
                ("mle", fit_mle, _mle_values),
            ):
                start = perf_counter()
                fit = estimator(sim.trials)
                elapsed = perf_counter() - start
                rec = {"seconds": elapsed, "success": fit.success}
                if fit.success:
                    rec["estimates"] = values(fit)
                else:
                    rec["status"] = fit.status if name == "mle" else {
                        c: getattr(fit, c).status for c in CONDITIONS
                    }
                records[name].append(rec)
            if validate and scenario == "positive_control" and index == 0 and fit.success:
                report["validation"] = native_comparison(sim.trials, fit, settings, seed)
                fine = fit_mle(sim.trials, replace(settings, dt=0.0005))
                report["validation"]["fine_grid"] = {
                    "success": fine.success, "status": fine.status,
                    "estimates": _mle_values(fine) if fine.success else None,
                    "log_likelihood": fine.log_likelihood if fine.success else None,
                }
        true_values = {**asdict(truth), "delta_t0": truth.delta_t0,
                       "drift_speed": truth.drift, "drift_accuracy": truth.drift}
        summary = {}
        for name, runs in records.items():
            successful = [run["estimates"] for run in runs if run["success"]]
            metrics = {}
            if successful:
                for parameter in successful[0]:
                    estimates = np.array([run[parameter] for run in successful])
                    errors = estimates - true_values[parameter]
                    metrics[parameter] = {"mean": float(estimates.mean()),
                                          "bias": float(errors.mean()),
                                          "rmse": float(np.sqrt(np.mean(errors**2)))}
            summary[name] = {"metrics": metrics, "runs": runs,
                             "failures": repetitions - len(successful),
                             "mean_seconds": float(np.mean([r["seconds"] for r in runs]))}
        report["scenarios"][scenario] = {"truth": asdict(truth), **summary}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--n-per-condition", type=int, default=500)
    parser.add_argument("--seed", type=int, default=275)
    parser.add_argument("--validate", action="store_true",
                        help="also run a PyDDM native fit and finer-grid fit")
    args = parser.parse_args()
    if args.repetitions <= 0 or args.n_per_condition <= 0 or args.seed < 0:
        parser.error("counts must be positive and seed must be nonnegative")
    print(json.dumps(run_recovery(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
