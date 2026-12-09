"""Export paired fit, allocation, optimization, and sensitivity diagnostics."""
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "archive/records/regularization"
OUTPUT = ROOT / "generated/regularization"
PARAMETERS = ("drift", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy")


def write_csv(name, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT / f"{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(folders, tag):
    fits = []
    allocations = []
    starts = []
    methods = {}
    for path in sorted(path for folder in folders for path in Path(folder).glob("*/*.json")):
        record = json.loads(path.read_text())
        if not record["complete"]:
            continue
        method = record["configuration"]["label"]
        summary = record["summary"]
        dataset = record["dataset"].get("label", path.stem)
        common = {"dataset": dataset, "cell": path.stem, "method": method}
        row = dict(common)
        for key in ("state", "selected", "status", "optimizer_terminated_successfully", "seconds",
                    "reference_seconds", "observed_evaluations", "successful_starts", "finite_starts",
                    "log_likelihood", "full_training_log_likelihood", "likelihood_rows", "log_prior",
                    "map_objective", "nested_objective", "likelihood_gain_over_nested",
                    "delta_t0_ms", "t0_error_ms", "delta_a", "delta_a_error", "classification_brier"):
            row[key] = summary.get(key)
        row.update(summary.get("estimate", {}))
        for param, error in summary.get("ddm_errors", {}).items():
            row[f"{param}_error"] = error
        row["bound_hits"] = json.dumps(summary.get("bound_hits", {}), sort_keys=True)
        row.update(summary.get("classification", {}))
        shape = summary.get("distribution") or {}
        for quantile, value in zip(("05", "25", "50", "75", "95"), shape.get("quantile_s", [])):
            row[f"contaminant_rt_p{quantile}_ms"] = value * 1000
        for quantile, error in zip(("05", "25", "50", "75", "95"), shape.get("quantile_errors_ms", [])):
            row[f"contaminant_rt_p{quantile}_error_ms"] = error
        for condition in ("speed", "accuracy"):
            row[f"nominal_{condition}"] = record["generation"]["rates"][condition]
            row[f"realized_{condition}"] = summary.get("realized_rates", {}).get(condition)
            for metric, value in summary.get("by_condition", {}).get(condition, {}).items():
                row[f"{condition}_{metric}"] = value
        for key, value in (summary.get("heldout") or {}).items():
            row[f"heldout_{key}"] = value
        probe = summary.get("coordinate_probe") or {}
        row.update(probe_gain=probe.get("gain"), probe_seconds=probe.get("seconds"),
                   probe_evaluations=probe.get("evaluations"))
        for key, value in summary.get("near_optimal", {}).items():
            if key == "parameter_ranges":
                row.update({f"near_range_{name}": spread for name, spread in value.items()})
            else:
                row[f"near_{key}"] = value

        fits.append(row)
        methods.setdefault(method, []).append(row)
        for index, p in enumerate(summary.get("posterior", [])):
            trial = record["observations"][index]
            allocations.append({**common, "trial": index, **trial, "true_guess": record["labels"][index],
                                "guess_probability": p, "ordinary_probability": 1 - p,
                                "score_type": "trim_indicator" if method == "trim250" else
                                "ordinary_model_indicator" if method == "ordinary" else "mixture_posterior"})
        for index, attempt in enumerate(record["attempts"]):
            starts.append({**common, "start": index + 1, **{
                key: json.dumps(value) if isinstance(value, (dict, list)) else value
                for key, value in attempt.items() if key != "posterior"}})

    aggregate = []
    for method, rows in methods.items():
        valid = [r for r in rows if r["state"] != "failed"]

        def average(column, subset=valid):
            values = [r[column] for r in subset if r.get(column) is not None]
            return float(np.mean(values)) if values else None

        def rmse(column):
            return float(np.sqrt(np.mean([r[column]**2 for r in valid]))) if valid else None

        clean = [row for row in valid if row["nominal_speed"] == row["nominal_accuracy"] == 0]
        contaminated = [row for row in valid if row not in clean]
        heldout = [row for row in valid if row.get("heldout_n")]
        predictive = [row["heldout_log_likelihood"] for row in heldout
                      if row["heldout_log_likelihood"] is not None]
        row = {
            "method": method,
            "datasets": len(rows), "failed": len(rows) - len(valid),
            "finite_incumbents": sum(r["state"] == "finite_incumbent" for r in rows),
            "nested_fallbacks": sum(r["selected"] == "nested" for r in rows),
            "successful_terminations": sum(bool(r["optimizer_terminated_successfully"]) for r in valid),
            "adaptive_starts_failed_to_terminate": sum(3 - r["successful_starts"] for r in rows
                                                      if r.get("successful_starts") is not None),
            "median_seconds": median(r["seconds"] for r in rows),
            "median_evaluations": median(r["observed_evaluations"] for r in rows),
            "median_reference_seconds": median([r["reference_seconds"] for r in rows
                                                if r.get("reference_seconds") is not None])
            if any(r.get("reference_seconds") is not None for r in rows) else None,
            "t0_bias_ms": average("t0_error_ms"), "t0_rmse_ms": rmse("t0_error_ms"),
            "boundary_bias": average("delta_a_error"), "boundary_rmse": rmse("delta_a_error"),
            "clean_mean_speed_rate": average("pi_speed", clean),
            "clean_mean_accuracy_rate": average("pi_accuracy", clean),
            "clean_false_positive_trials": sum(r["fp"] for r in clean),
            "false_positive_trials": sum(r["fp"] for r in contaminated),
            "true_positive_trials": sum(r["tp"] for r in contaminated),
            "false_negative_trials": sum(r["fn"] for r in contaminated),
            "mean_auc_contaminated": average("auc", contaminated),
            "mean_brier": average("classification_brier"),
            "false_positive_trials_zero_nominal_condition": sum(
                r[f"{c}_fp"] for r in contaminated for c in ("speed", "accuracy")
                if r[f"nominal_{c}"] == 0),
            "late_active_components": sum(r.get("contaminant_rt_p50_ms", 0) > 400 for r in valid),
            "active_scale_floor": sum(json.loads(r["bound_hits"]).get("sigma") == "lower" and
                                      r.get("contaminant_rt_p50_ms") is not None for r in valid),
            "probes_with_gain_above_1e-5": sum((r.get("probe_gain") or 0.) > 1e-5 for r in valid),
            "multi_candidate_neighborhoods": sum((r.get("near_count") or 0) > 1 for r in valid),
            "mean_near_t0_range_ms": average("near_delta_t0_range_ms"),
            "mean_near_a_range": average("near_delta_a_range"),
            "mean_near_posterior_range": average("near_max_trial_posterior_range"),
            "heldout_training_fits": len(heldout), "heldout_finite_dataset_scores": len(predictive),
            "heldout_zero_density_trials": sum(r["heldout_zero_density_trials"] for r in heldout),
            "heldout_joint_total": sum(predictive) if heldout and len(predictive) == len(heldout) else None,
            "heldout_joint_mean_per_trial": sum(predictive) / sum(r["heldout_n"] for r in heldout)
            if heldout and len(predictive) == len(heldout) else None,
        }
        for parameter in PARAMETERS:
            row[f"{parameter}_bias"] = average(f"{parameter}_error")
            row[f"{parameter}_rmse"] = rmse(f"{parameter}_error")
        aggregate.append(row)

    write_csv(f"{tag}-fits", sorted(fits, key=lambda r: (r["dataset"], r["method"])))
    write_csv(f"{tag}-trial-allocation", allocations)
    write_csv(f"{tag}-starts", starts)
    write_csv(f"{tag}-aggregate", sorted(aggregate, key=lambda r: r["method"]))


def sensitivity():
    fits, tests = [], []
    for path in sorted((CHECKPOINTS / "analysis/cross-initialized").glob("*.json")):
        record = json.loads(path.read_text())
        if not record["complete"]:
            continue
        for box, fit in record["fits"].items():
            values = fit["selected"]["estimate"]
            fits.append({"dataset": path.stem, "box": box,
                         "original_ll": fit["original"]["log_likelihood"],
                         "updated_ll": fit["selected"]["log_likelihood"],
                         "gain": fit["gain"], "source": fit["selected"]["origin"],
                         "delta_t0_ms": fit["delta_t0_ms"], "delta_a": fit["delta_a"],
                         "bound_hits": json.dumps(fit["bound_hits"]),
                         **dict(zip((*PARAMETERS, "pi_speed", "pi_accuracy", "mu", "sigma"), values))})
        tests.extend({"dataset": path.stem, **test, "tolerance": record["tolerance"]}
                     for test in record["nested_inequalities"])
    write_csv("corrected-sensitivity", fits)
    write_csv("nested-inequalities", tests)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sensitivity()
    summarize((CHECKPOINTS / "original", CHECKPOINTS / "supplement"), "original")
    summarize((CHECKPOINTS / "independent",), "independent")
