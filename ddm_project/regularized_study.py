"""Checkpoint stages and diagnostics for the Milestone 4.2 estimators."""

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters, default_starts
from .adaptive_optimization import coordinate_probe
from .adaptive_pilot import COMMON_WINDOW, bound_hits, classification, distribution_summary, frozen
from .adaptive_simulation import GuessGenerator, generate
from .ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings
from .mixture import MixtureLikelihood, fit_direct as fit_uniform
from .mle import PARAMETER_NAMES, fit_mle
from .regularized_mixture import (
    MAPAttempt, MAPLikelihood, MixturePrior, NESTED_TOLERANCE, Objective,
    fit_em_start, fit_powell_start, nested_attempt, select_map,
)


NAMES = (*PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")
PROBE_TOLERANCE = 1e-5
NEAR_GAP = 1.


def input_artifact(spec, config, *, reuse_root=None):
    directory = config.get("reuse_directory")
    if directory is None:
        return None
    if "path" not in spec:
        raise ValueError("Only frozen pilot checkpoints can reuse prior fits")
    directory = Path(directory)
    if reuse_root is not None:
        directory = reuse_root / directory.name
    return json.loads((directory / Path(spec["path"]).name).read_text())


def ordinary_record(trials, settings, bounds, historical, key):
    started = perf_counter()
    old = historical.get(key)
    if old is not None and settings == SolverSettings() and bounds.ddm == AdaptiveBounds().ddm:
        estimate = old["estimates"]
        return {"estimate": None if estimate is None else [estimate[p] for p in PARAMETER_NAMES],
                "log_likelihood": old.get("log_likelihood"), "success": old["success"],
                "status": old["status"], "seconds": old["seconds"], "reused": True,
                "evaluations": sum(a["evaluations"] for a in old["attempts"]),
                "optimizations": old["attempts"]}
    fit = fit_mle(trials, settings, bounds.ddm)
    return {"estimate": None if fit.parameters is None else
            [getattr(fit.parameters, p) for p in PARAMETER_NAMES],
            "log_likelihood": fit.log_likelihood, "success": fit.success, "status": fit.status,
            "seconds": perf_counter() - started, "reused": False,
            "evaluations": sum(a.evaluations for a in fit.attempts),
            "optimizations": [asdict(a) for a in fit.attempts]}


def attempt_record(attempt, model, probe=False):
    values = attempt.estimate.vector()
    record = {"initial": attempt.initial.vector().tolist(), "estimate": values.tolist(),
              "log_likelihood": attempt.scores.log_likelihood, "log_prior": attempt.scores.log_prior,
              "map_objective": attempt.scores.map_objective, "success": attempt.success,
              "status": attempt.status, "seconds": attempt.seconds,
              "observed_evaluations": attempt.observed_evaluations,
              "weighted_evaluations": attempt.weighted_evaluations,
              "history": list(attempt.history),
              "optimization": asdict(attempt.optimization) if attempt.optimization else None,
              "bound_hits": bound_hits(values, model.box,
                                       (*NAMES, "drift_accuracy") if model.bounds.free_drift else NAMES)}
    if np.isfinite(attempt.scores.map_objective):
        posterior = model.model.responsibilities(attempt.estimate)[1].tolist()
        record["posterior"] = posterior
        if probe:
            started = perf_counter()
            result = coordinate_probe(
                model.model, model.bounds,
                SimpleNamespace(estimate=attempt.estimate, log_likelihood=attempt.scores.map_objective),
                objective=lambda estimate: model.evaluate(estimate).map_objective, multiscale=True)
            result["seconds"] = perf_counter() - started
            result["improvement_detected"] = result["gain"] > PROBE_TOLERANCE
            record["coordinate_probe"] = result
    return record


def load_attempt(record):
    def value(key):
        return -np.inf if record[key] is None else record[key]

    return MAPAttempt(AdaptiveParameters.from_vector(record["initial"]),
                      AdaptiveParameters.from_vector(record["estimate"]),
                      Objective(value("log_likelihood"), value("log_prior")),
                      record["success"], record["status"], record["seconds"],
                      record["observed_evaluations"], tuple(record["history"]),
                      record["weighted_evaluations"])


def near_optimal(records, best):
    near = [a for a in records if a["map_objective"] is not None
            and best - a["map_objective"] <= NEAR_GAP + NESTED_TOLERANCE]
    values = np.array([a["estimate"] for a in near])
    contrasts = values[:, 4] - values[:, 3]
    boundary = values[:, 2] - values[:, 1]
    active = values[:, 5:7].sum(axis=1) > 0
    spreads = np.ptp(values, axis=0).tolist()
    # Shape is unidentified on the zero-rate submodel.
    spreads[7:9] = np.ptp(values[active, 7:9], axis=0).tolist() if active.sum() > 1 else [None, None]
    names = (*NAMES, "drift_accuracy") if values.shape[1] == 10 else NAMES
    return {"count": len(near), "gap": NEAR_GAP,
            "parameter_ranges": dict(zip(names, spreads)),
            "delta_t0_range_ms": float(1000 * np.ptp(contrasts)),
            "delta_a_range": float(np.ptp(boundary)),
            "max_trial_posterior_range": float(np.ptp([a["posterior"] for a in near], axis=0).max())}


def common_metrics(values, rates, posterior, trials, labels, generation, fitted=None):
    truth = DDMParameters(**generation["parameters"])
    fitted_params = DDMParameters(*values)
    posterior = np.asarray(posterior)
    t0 = 1000 * fitted_params.delta_t0
    delta_a = values[2] - values[1]
    realized, by_condition = {}, {}
    for condition in CONDITIONS:
        rows = (trials.condition == condition).to_numpy()
        realized[condition] = labels[rows].mean()
        by_condition[condition] = classification(posterior[rows], labels[rows])
        by_condition[condition]["posterior_mass"] = posterior[rows].sum()
    shape = distribution_summary(fitted, truth)
    if shape is not None and any(generation["rates"].values()):
        generating = distribution_summary(frozen(GuessGenerator(**generation["distribution"])), truth)
        shape["quantile_errors_ms"] = 1000 * (np.array(shape["quantile_s"]) - generating["quantile_s"])
    return {"estimate": {**dict(zip(PARAMETER_NAMES, values)), **dict(zip(NAMES[5:7], rates))},
            "ddm_errors": {name: value - getattr(truth, name)
                           for name, value in zip(PARAMETER_NAMES, values)},
            "delta_t0_ms": t0, "t0_error_ms": t0 - 1000 * truth.delta_t0,
            "delta_a": delta_a, "delta_a_error": delta_a - (truth.a_accuracy - truth.a_speed),
            "nominal_rates": generation["rates"], "realized_rates": realized,
            "distribution": shape, "posterior": posterior.tolist(),
            "classification": classification(posterior, labels), "by_condition": by_condition,
            "classification_brier": np.mean((posterior - labels)**2)}


def heldout_metrics(spec, generation, settings, likelihood):
    count = spec.get("holdout_per_condition", 0)
    if not count:
        return None
    seed = [spec["seed"], 2, ("calibration", "evaluation").index(spec["phase"]),
            spec["index"], spec["replicate"]]
    trials, _, _ = generate(DDMParameters(**generation["parameters"]), dict.fromkeys(CONDITIONS, count),
                            [generation["rates"][c] for c in CONDITIONS],
                            GuessGenerator(**generation["distribution"]), seed=seed,
                            settings=SolverSettings(**generation["settings"]))
    log_density = likelihood(trials, settings)
    finite = np.isfinite(log_density)
    return {"seed": seed, "n": len(trials), "zero_density_trials": int((~finite).sum()),
            "log_likelihood": float(log_density.sum()),
            "finite_log_likelihood_sum": float(log_density[finite].sum())}


def run_map(path, record, config, trials, labels, generation, reference, settings, bounds, artifact):
    # The runner's serialization removes nonfinite values before a checkpoint is written.
    from .adaptive_study import checkpoint, plain

    mixture = AdaptiveLikelihood(trials, settings)
    prior = MixturePrior.from_config(config.get("prior", {}))
    prior.validate_for_fit(bounds)
    use_normalized = config.get("normalized", False)
    model = MAPLikelihood(mixture, bounds, prior, normalized=use_normalized)
    ordinary = reference["estimate"]
    ordinary = None if ordinary is None else AdaptiveParameters(
        DDMParameters(*ordinary), (0., 0.), prior.shape_mode(bounds))
    nested = nested_attempt(model, ordinary, success=reference["success"], status=reference["status"])
    nested_info = None if nested is None else plain(attempt_record(nested, model))
    record["nested_candidate"] = nested_info
    if "starts" not in record:
        record["starts"] = [start.vector().tolist() for start in default_starts(mixture, bounds)]
        checkpoint(path, plain(record))

    algorithm = config.get("algorithm", "powell")
    if algorithm not in {"powell", "em"}:
        raise ValueError(f"Unknown MAP algorithm {algorithm}")
    if artifact is not None:
        algorithm_config = artifact["configuration"]
        if (artifact["observations"] != record["observations"] or not artifact["complete"]
                or prior != MixturePrior() or algorithm != "powell"
                or algorithm_config != {"method": "legacy_direct", "probe": True}
                or settings != SolverSettings() or bounds != AdaptiveBounds()):
            raise ValueError("Historical adaptive fit is incompatible with current configuration")
        if (len(artifact["starts"]) != len(record["starts"])
                or not np.allclose(artifact["starts"], record["starts"], atol=1e-12, rtol=0)):
            raise ValueError("Historical adaptive fit used different starts")

    for index, vector in enumerate(record["starts"][len(record["attempts"]):], len(record["attempts"])):
        start = AdaptiveParameters.from_vector(vector)
        if artifact is not None:
            old = artifact["attempts"][index]["stages"][0]
            values = [old["estimate"]["ddm"][name] for name in PARAMETER_NAMES]
            values += old["estimate"]["rates"] + [old["estimate"]["guess"][name] for name in ("mu", "sigma")]
            estimate = AdaptiveParameters.from_vector(values)
            score = model.evaluate(estimate)
            if old["history"] and abs(score.log_likelihood - old["history"][-1]) > 1e-7:
                raise ValueError("Historical adaptive likelihood is inconsistent")
            attempt = MAPAttempt(start, estimate, score, old["success"], old["status"],
                                 old["seconds"], old["observed_evaluations"])
        elif algorithm == "em":
            attempt = fit_em_start(model, start, **config.get("em", {}))
        else:
            attempt = fit_powell_start(model, start)
        record["attempts"].append(plain(attempt_record(attempt, model)))
        checkpoint(path, plain(record))

    attempts = [load_attempt(a) for a in record["attempts"]]
    selection = select_map(attempts, nested)
    result = {"selected": selection.selected, "algorithm": algorithm,
              "prior_normalized": use_normalized, "reused": artifact is not None,
              "seconds": sum(a.seconds for a in attempts), "reference_seconds": reference["seconds"],
              "observed_evaluations": sum(a.observed_evaluations for a in attempts),
              "weighted_evaluations": sum(a.weighted_evaluations for a in attempts),
              "successful_starts": sum(a.success for a in attempts),
              "finite_starts": sum(np.isfinite(a.scores.map_objective) for a in attempts)}
    candidate = selection.best
    if candidate is None:
        return {**result, "state": "failed", "status": "no finite MAP candidate"}
    best_adaptive = select_map(attempts, None).best
    selected_record = attempt_record(candidate, model, config.get("probe", True))
    if best_adaptive is not None:
        record["adaptive_incumbent"] = (attempt_record(best_adaptive, model, config.get("probe", True))
                                        if selection.selected == "nested" else selected_record)
    estimate = candidate.estimate
    fit_shape = (frozen(GuessGenerator("lognormal", (estimate.guess.mu, estimate.guess.sigma)))
                 if any(estimate.rates) else None)
    neighborhood = record["attempts"] + ([nested_info] if nested_info is not None else [])
    result.update(common_metrics(estimate.vector()[:5], estimate.rates, selected_record["posterior"],
                                 trials, labels, generation, fit_shape))
    result["estimate"].update(asdict(estimate.guess))
    result.update({k: selected_record[k] for k in ("log_likelihood", "log_prior", "map_objective",
                                                   "bound_hits", "status")})
    result.update(state=("nested_fallback" if selection.selected == "nested" else
                         "optimizer_terminated" if candidate.success else "finite_incumbent"),
                  optimizer_terminated_successfully=candidate.success,
                  coordinate_probe=selected_record.get("coordinate_probe"),
                  near_optimal=near_optimal(neighborhood, candidate.scores.map_objective),
                  nested_objective=None if nested is None else nested.scores.map_objective,
                  likelihood_gain_over_nested=None if nested is None else (
                      candidate.scores.log_likelihood - nested.scores.log_likelihood),
                  heldout=heldout_metrics(record["dataset"], generation, settings, lambda t, s:
                                         np.logaddexp(*AdaptiveLikelihood(t, s).components(estimate))))
    return result


def finish_m42(path, record, config, trials, labels, generation, historical, artifact):
    from .adaptive_study import checkpoint, plain

    settings = SolverSettings(**config.get("settings", {}))
    bounds = AdaptiveBounds(**config.get("bounds", {}))
    method = config["method"]
    if "reference" not in record and method in {"map", "mle", "uniform_mle"}:
        record["reference"] = plain(ordinary_record(trials, settings, bounds, historical, "mle"))
        checkpoint(path, plain(record))
    reference = record.get("reference")
    if method == "map":
        return run_map(path, record, config, trials, labels, generation, reference, settings, bounds, artifact)

    trim = method == "mle_trim250"
    if method == "uniform_mle":
        started = perf_counter()
        if artifact is not None:
            if (artifact["observations"] != record["observations"] or not artifact["complete"]
                    or artifact["configuration"] != {"method": "matched_uniform", "probe": True}
                    or settings != SolverSettings() or bounds != AdaptiveBounds()):
                raise ValueError("Historical uniform fit is incompatible with current configuration")
            old = artifact["summary"]
            estimate, ll = old.get("estimate"), old.get("log_likelihood")
            record["attempts"] = old["attempts"]
            values = None if estimate is None else [estimate[p] for p in PARAMETER_NAMES]
            rates = None if estimate is None else [estimate[p] for p in NAMES[5:7]]
            info = {"success": old["state"] == "converged", "status": old["status"], "seconds": old["seconds"]}
        else:
            fit = fit_uniform(trials, COMMON_WINDOW, settings, bounds.ddm, rate_bounds=bounds.rates)
            values = None if fit.parameters is None else [getattr(fit.parameters, p) for p in PARAMETER_NAMES]
            rates, ll = fit.guess_rates, fit.log_likelihood
            record["attempts"] = [asdict(a) for a in fit.attempts]
            info = {"success": fit.success, "status": fit.status, "seconds": perf_counter() - started}
        info["evaluations"] = sum(a["evaluations"] for a in record["attempts"])
        record["adaptive_incumbent"] = {"estimate": values, "rates": rates, "log_likelihood": ll, **info}
        reference_ll = reference.get("log_likelihood")
        select_nested = (reference["estimate"] is not None and all(pair[0] == 0 for pair in bounds.rates)
                         and (ll is None or reference_ll is not None and reference_ll >= ll - NESTED_TOLERANCE))
        if select_nested:
            values, rates, ll = reference["estimate"], (0., 0.), reference_ll
            info.update(success=reference["success"], status=reference["status"])
    else:
        selected_rows = trials.rt_s >= .250
        info = (ordinary_record(trials.loc[selected_rows], settings, bounds, historical, "mle_trim250")
                if trim else reference)
        values, rates, ll = info["estimate"], (0., 0.), info["log_likelihood"]
        record["attempts"] = info["optimizations"]
        select_nested = False
    result = {"state": ("failed" if values is None else "nested_fallback" if select_nested else
                        "optimizer_terminated" if info["success"] else "finite_incumbent"),
              "selected": "nested" if select_nested else "estimator" if values is not None else "failed",
              "status": info["status"], "optimizer_terminated_successfully": info["success"],
              "seconds": info["seconds"], "observed_evaluations": info["evaluations"],
              "reused": artifact is not None or info.get("reused", False),
              "log_likelihood": ll, "likelihood_rows": int(selected_rows.sum()) if trim else len(trials)}
    if values is None:
        return result
    ddm = DDMParameters(*values)
    if method == "uniform_mle":
        def log_density(data, settings):
            return MixtureLikelihood(data, COMMON_WINDOW, settings).log_density(ddm, rates)

        posterior = MixtureLikelihood(trials, COMMON_WINDOW, settings).guess_posterior(ddm, rates)
    else:
        def log_density(data, settings):
            return DDMLikelihood(data, settings).log_density(ddm)

        posterior = (~selected_rows).to_numpy(dtype=float) if trim else np.zeros(len(trials))
    result.update(common_metrics(values, rates, posterior, trials, labels, generation,
                                 frozen(GuessGenerator("uniform", COMMON_WINDOW)) if any(rates) else None))
    result.update(full_training_log_likelihood=float(log_density(trials, settings).sum()),
                  heldout=heldout_metrics(record["dataset"], generation, settings, log_density),
                  bound_hits=bound_hits(values, bounds.array(), PARAMETER_NAMES))
    return result
