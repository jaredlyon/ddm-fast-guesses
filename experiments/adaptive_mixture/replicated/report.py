"""Produce cell-level evaluation results and figures from complete checkpoints."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.adaptive_mixture.replicated import runner
from experiments.adaptive_mixture.replicated.statistics import (
    MIXTURE_METHODS, average, calibration_statistic, calibration_table, detection_rows,
    empirical_p, interval, paired_comparisons, parameter_recovery,
)

LABELS = {"ordinary": "Ordinary", "trim250": "Trim 250", "fixed_uniform": "Fixed 170–270",
          "adaptive_flat": "Adaptive MLE", "beta_1_9": "Rate MAP",
          "combined_9": "Combined MAP", "fixed_broad": "Fixed 150–350"}
COLORS = dict(zip(LABELS, ("#334155", "#75808d", "#be6a2c", "#2166ac", "#1d7b74", "#6c4e9b", "#ad5480")))


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and np.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(json_safe(rows))


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(json_safe(row), allow_nan=False, separators=(",", ":")) + "\n")


def classify(metrics):
    tp, fp, tn, fn = [metrics[key] for key in ("tp", "fp", "tn", "fn")]
    return {**metrics, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_assignment_fraction": fp / (fp + tn) if fp + tn else None}


def evaluation_row(spec, method, summary, references, alpha, training):
    valid = summary["state"] != "failed"
    errors = {"t0_contrast_ms": summary["t0_error_ms"], "boundary_contrast": summary["delta_a_error"],
              **summary["ddm_errors"]} if valid else None
    tests = {}
    for test in ("cognitive", "contamination"):
        reference = references.get((spec.n, method, test))
        if reference is not None:
            observed = calibration_statistic(summary, test)
            p = empirical_p(reference, observed)
            tests[test] = {"statistic": observed, "p": p, "detected": None if p is None else p <= alpha}
    heldout = summary.get("heldout")
    prediction = heldout["log_likelihood"] if heldout else None
    classification = None
    if valid:
        posterior = np.asarray(summary["posterior"])
        classification = classify(summary["classification"])
        classification["brier"] = summary["classification_brier"]
        classification["posterior_mean"] = posterior.mean()
    by_condition = {name: classify(s) for name, s in summary.get("by_condition", {}).items()}
    if valid:
        conditions = np.array([obs[0] for obs in training["observations"]])
        truth = np.asarray(training["labels"])
        for name, row in by_condition.items():
            mask = conditions == name
            row["brier"] = ((posterior[mask] - truth[mask]) ** 2).mean()
    return {**asdict(spec), "method": method, "errors": errors, "tests": tests,
            "predictive_log_likelihood": prediction, "classification": classification,
            "by_condition": by_condition, "checkpoint": f"{spec.key}/{method}.result.json",
            "summary": {key: val for key, val in summary.items() if key not in
                        ("posterior", "by_condition", "classification")}}


def all_results(output, plan, sizes, rng):
    calibration_records = defaultdict(list)
    calibration_fits = []
    for spec in runner.grid(plan, "calibration", sizes):
        for method in runner.methods(plan, spec):
            path = f"{spec.key}/{method}.result.json"
            summary, _ = runner.read(output / path)
            summary.pop("posterior", None)
            calibration_records[spec.n, method].append(summary)
            calibration_fits.append({**asdict(spec), "method": method, "checkpoint": path, "summary": summary})
    thresholds, references = calibration_table(calibration_records, plan, rng)
    cells = defaultdict(list)
    for spec in runner.grid(plan, "evaluation", sizes):
        training, _ = runner.read(output / spec.key / "training.json")
        for method in runner.methods(plan, spec):
            path = output / spec.key / f"{method}.result.json"
            summary, _ = runner.read(path)
            cells[spec.scenario, spec.n, spec.contrast_ms, method].append(
                evaluation_row(spec, method, summary, references, plan["analysis"]["alpha"], training))
    return cells, thresholds, calibration_fits


def summarize(cells, analysis, rng):
    parameters, recovery, optimization, prediction, starts_ok = [], [], [], [], []
    for (scenario, n, contrast, method), rows in cells.items():
        cell = {"scenario": scenario, "n": n, "contrast_ms": contrast, "method": method}
        total = len(rows)
        valid = [row for row in rows if row["errors"] is not None]
        summaries = [row["summary"] for row in rows]
        fitted = [row["summary"] for row in valid]
        parameters.extend({**cell, "attempted": total, **r} for r in parameter_recovery(rows, analysis, rng))
        terminated = [row for row in valid if row["summary"]["optimizer_terminated_successfully"]]
        starts_ok.extend({**cell, "attempted": total, **r} for r in parameter_recovery(terminated, analysis, rng))
        for condition in runner.CONDITIONS:
            estimates, nominal, realized, false_assignment, ordinary_posterior, excluded = [], [], [], [], [], []
            for row in valid:
                summary = row["summary"]
                estimates.append(summary["estimate"][f"pi_{condition}"])
                nominal.append(summary["nominal_rates"][condition])
                realized.append(summary["realized_rates"][condition])
                allocation = row["by_condition"][condition]
                false_assignment.append(allocation["false_assignment_fraction"])
                ordinary_posterior.append(allocation["mean_posterior_ordinary"])
                if summary.get("excluded_rates"):
                    excluded.append(summary["excluded_rates"][condition])
            classified = [row["classification"] for row in valid]
            shape = [r["distribution"]["quantile_errors_ms"] for r in fitted
                     if r.get("distribution") and "quantile_errors_ms" in r["distribution"]]
            fitted_shapes = [r["distribution"]["quantile_s"] for r in fitted if r.get("distribution")]
            shape_errors = np.asarray(shape).mean(axis=0) if shape else [None] * 5
            shape_rmse = np.sqrt(np.mean(np.asarray(shape) ** 2, axis=0)) if shape else [None] * 5
            shape_quantiles = 1000 * np.asarray(fitted_shapes).mean(axis=0) if fitted_shapes else [None] * 5
            conditional = [row["by_condition"][condition] for row in valid]
            condition_metrics = {f"condition_{key}_{field}": value
                                 for key in ("precision", "recall", "auc", "brier")
                                 for field, value in average(conditional, key).items()}
            precision, recall, auc, brier = [average(classified, key) for key in
                                             ("precision", "recall", "auc", "brier")]
            recovery.append({**cell, "condition": condition, "attempted": total, "valid": len(valid),
                             "mean_rate": mean(estimates) if estimates else None,
                             "mean_nominal_rate": mean(nominal) if nominal else None,
                             "mean_realized_rate": mean(realized) if realized else None,
                             "rate_bias_vs_nominal": mean(np.subtract(estimates, nominal)) if estimates else None,
                             "rate_rmse_vs_nominal": np.sqrt(np.mean(np.subtract(estimates, nominal) ** 2)) if estimates else None,
                             "rate_bias_vs_realized": mean(np.subtract(estimates, realized)) if estimates else None,
                             "rate_rmse_vs_realized": np.sqrt(np.mean(np.subtract(estimates, realized) ** 2)) if estimates else None,
                             "positive_rate_fits": sum(rate > 0 for rate in estimates) if method in MIXTURE_METHODS else None,
                             "mean_excluded_fraction_trim": mean(excluded) if excluded else None,
                             "mean_false_assignment_fraction": mean(x for x in false_assignment if x is not None)
                                 if any(x is not None for x in false_assignment) else None,
                             "mean_ordinary_allocation": mean(x for x in ordinary_posterior if x is not None)
                                 if any(x is not None for x in ordinary_posterior) else None,
                             "overall_mean_precision": precision["mean"], "precision_replicates": precision["denominator"],
                             "overall_mean_recall": recall["mean"], "recall_replicates": recall["denominator"],
                             "overall_mean_auc": auc["mean"], "auc_replicates": auc["denominator"],
                             "overall_mean_brier": brier["mean"], "brier_replicates": brier["denominator"],
                             "active_shape_replicates": sum(r.get("distribution") is not None for r in fitted),
                             "shape_quantile_error_replicates": len(shape),
                             **condition_metrics,
                             **{f"shape_q{q:02}_{metric}_ms": value
                                for metric, values in (("bias", shape_errors), ("rmse", shape_rmse),
                                                       ("estimate", shape_quantiles))
                                for q, value in zip((5, 25, 50, 75, 95), values)}})
        scored = [row["heldout"] for row in fitted]
        finite = [row["log_likelihood"] for row in scored if row["zero_density_trials"] == 0]
        prediction.append({**cell, "attempted": total, "scored": len(scored), "finite_scores": len(finite),
                           "minus_infinity_scores": len(scored) - len(finite),
                           "zero_density_trials": sum(row["zero_density_trials"] for row in scored),
                           "scored_trials": sum(row["n"] for row in scored),
                           "zero_density_rate": (sum(row["zero_density_trials"] for row in scored) /
                                                 sum(row["n"] for row in scored)) if scored else None,
                           "mean_finite_joint_log_density_per_trial": mean(finite) / scored[0]["n"] if finite else None})
        probe = [s["coordinate_probe"] for s in fitted if s.get("coordinate_probe")]
        incumbent_probe = [s["incumbent_probe"] for s in fitted if s.get("incumbent_probe")]
        near = [s["near_optimal"] for s in fitted if s.get("near_optimal")]
        multi = [r for r in near if r["count"] > 1]
        bounds = {}
        for name in runner.NAMES:
            active = [s for s in fitted if name in runner.PARAMETER_NAMES
                      or (method in MIXTURE_METHODS and (name in runner.NAMES[5:7] or
                          (method not in {"fixed_uniform", "fixed_broad"} and s.get("distribution"))))]
            for side in ("lower", "upper"):
                bounds[f"active_{name}_{side}_hits"] = sum(s["bound_hits"].get(name) == side for s in active)
        optimization.append({**cell, **bounds, "attempted": total, "complete_failures": total - len(valid),
                             "selected_finite_incumbents": sum(r["state"] == "finite_incumbent" for r in summaries),
                             "successful_selected_termination": len(terminated), "selected_nested":
                                 sum(r["selected"] == "nested" for r in summaries),
                             "nested_after_all_search_starts_failed":
                                 sum(r["selected"] == "nested" and r["finite_starts"] == 0 for r in summaries),
                             "successful_starts": sum(s["successful_starts"] for s in summaries),
                             "finite_starts": sum(s["finite_starts"] for s in summaries),
                             "attempted_starts": sum(s["attempts"] for s in summaries),
                             "reference_failures": sum(s["unresolved_reference"] for s in summaries),
                             "fits_with_bound_hits": sum(any(name in runner.PARAMETER_NAMES or
                                 (method in MIXTURE_METHODS and (name in runner.NAMES[5:7] or s.get("distribution")))
                                 for name in s["bound_hits"]) for s in fitted),
                             "inactive_speed_components": sum(bool((s["inactive_components"] or {}).get("speed")) for s in fitted),
                             "inactive_accuracy_components": sum(bool((s["inactive_components"] or {}).get("accuracy")) for s in fitted),
                             "mean_search_seconds": mean(r["search_seconds"] for r in summaries),
                             "mean_reference_seconds": mean(r["reference_seconds"] for r in summaries),
                             "mean_initialization_seconds": mean(r["initialization_seconds"] for r in summaries),
                             "mean_probe_seconds": mean(r["probe_seconds"] for r in summaries),
                             "mean_predictive_seconds": mean(r["seconds"] for r in scored) if scored else None,
                             "mean_search_evaluations": mean(r["likelihood_evaluations"] for r in summaries),
                             "mean_probe_evaluations": mean(r["probe_evaluations"] for r in summaries),
                             "probed": len(probe), "probed_incumbents": len(incumbent_probe),
                             "probe_gain_above_1e_5": sum(r["improvement_detected"] for r in probe),
                             "incumbent_probe_gain_above_1e_5": sum(r["improvement_detected"] for r in incumbent_probe),
                             "mean_probe_objective_gain": mean(r["gain"] for r in probe) if probe else None,
                             "max_probe_objective_gain": max((r["gain"] for r in probe), default=None),
                             "near_optimal_diagnostic_available": len(near),
                             "multiple_near_optimal": len(multi),
                             "mean_near_optimal_t0_range_ms": mean(r["delta_t0_range_ms"] for r in multi) if multi else None,
                             "mean_near_optimal_boundary_range": mean(r["delta_a_range"] for r in multi) if multi else None,
                             "max_near_optimal_posterior_range": max((r["max_trial_posterior_range"] for r in multi), default=None)})
    return parameters, recovery, optimization, prediction, starts_ok



def compare_paired_detection(cells, analysis, rng):
    groups = defaultdict(dict)
    for (scenario, n, contrast, method), rows in cells.items():
        groups[scenario, n, contrast][method] = {row["replicate"]: row["tests"] for row in rows}
    output = []
    for (scenario, n, contrast), methods in groups.items():
        for method_b, method_a in combinations(methods, 2):
            left, right = methods[method_a], methods[method_b]
            matching = sorted(left.keys() & right.keys())
            for test in ("cognitive", "contamination"):
                if test == "contamination" and not {method_a, method_b} <= MIXTURE_METHODS:
                    continue
                pairs = [(left[r][test]["detected"], right[r][test]["detected"]) for r in matching]
                outcomes = np.array([int(a) - int(b) for a, b in pairs
                                     if a is not None and b is not None])
                row = {"scenario": scenario, "n": n, "contrast_ms": contrast,
                       "method_a": method_a, "method_b": method_b, "test": test,
                       "attempted_pairs": len(matching), "valid_pairs": len(outcomes)}
                if len(outcomes):
                    draw = rng.integers(0, len(outcomes), size=(analysis["bootstrap_repetitions"], len(outcomes)))
                    lo, hi = interval(outcomes[draw].mean(axis=1), analysis["confidence"])
                    row.update(rate_difference=outcomes.mean(), ci_low=lo, ci_high=hi,
                               method_a_only=int((outcomes > 0).sum()),
                               method_b_only=int((outcomes < 0).sum()))
                output.append(row)
    return output


def panel_plot(path, rows, sizes, plan, value, title, *, error=None, clean=False,
               percent=False, nominal=None):
    scenarios = ["clean"] if clean else list(plan["scenarios"])
    panels = [(n, d) for n in sizes for d in plan["contrasts_ms"]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.3 if clean else 5.0),
                             sharey=True, squeeze=False, layout="constrained")
    methods = [method for method in LABELS if any(r["method"] == method for r in rows)]
    offsets = np.linspace(-.32, .32, len(methods))
    scale = 100 if percent else 1
    for ax, (n, contrast) in zip(axes[0], panels):
        indexed = {(row["scenario"], row["method"]): row for row in rows
                   if row["n"] == n and row["contrast_ms"] == contrast}
        for i, scenario in enumerate(scenarios):
            if nominal is not None:
                ax.hlines(nominal[scenario] * scale, i - .45, i + .45, color="#8794a5",
                          linewidth=1, linestyle="dashed", zorder=1)
            for method, delta in zip(methods, offsets):
                row = indexed.get((scenario, method), {})
                point = row.get(value)
                if point is None:
                    continue
                ax.plot(i + delta, scale * point, "o", ms=4, color=COLORS[method], zorder=3)
                if error and all(row.get(k) is not None for k in error):
                    ax.vlines(i + delta, scale * row[error[0]], scale * row[error[1]],
                              color=COLORS[method], lw=.9, zorder=2)
        ax.set_title(f"{n} trials per condition · {contrast:+d} ms")
        ax.set_xticks(range(len(scenarios)), [label.title() for label in scenarios],
                      rotation=32 if not clean else 0, ha="right" if not clean else "center")
        ax.grid(axis="y", linewidth=.5, alpha=.32)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="none", color=COLORS[method],
                          label=LABELS[method]) for method in methods]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(methods), 4), frameon=False)
    fig.suptitle(title)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def make_figures(path, plan, sizes, parameters, recovery, detection, prediction, optimization):
    path.mkdir(exist_ok=True)
    for param in ("t0_contrast_ms", "boundary_contrast"):
        rows = [r for r in parameters if r["parameter"] == param]
        title = "Non-decision-time contrast (ms)" if param == "t0_contrast_ms" else "Boundary contrast"
        for metric in ("bias", "rmse"):
            panel_plot(path / f"{param}-{metric}.png", rows, sizes, plan, metric,
                       f"{title} {metric.upper()}", error=(f"{metric}_low", f"{metric}_high"))
    for test in ("cognitive", "contamination"):
        rows = [r for r in detection if r["test"] == test]
        panel_plot(path / f"{test}-detection.png", rows, sizes, plan, "rate_among_resolved",
                   f"{test.title()} detection (%)", error=("binomial_low", "binomial_high"), percent=True)
    for index, condition in enumerate(runner.CONDITIONS):
        rows = [r for r in recovery if r["condition"] == condition and r["method"] in MIXTURE_METHODS]
        nominal = {scenario: config["rates"][index] for scenario, config in plan["scenarios"].items()}
        panel_plot(path / f"{condition}-rate.png", rows, sizes, plan, "mean_rate",
                   f"{condition.title()} fitted contamination rate (%) · dashed line = nominal",
                   nominal=nominal, percent=True)
        panel_plot(path / f"{condition}-clean-allocation.png", rows, sizes, plan, "mean_false_assignment_fraction",
                   f"Clean {condition} trials assigned to the contaminant at probability ≥ .5 (%)",
                   clean=True, percent=True)
    panel_plot(path / "prediction-finite.png", prediction, sizes, plan, "mean_finite_joint_log_density_per_trial",
               "Held-out joint log density per trial, among replicates with finite scores")
    panel_plot(path / "prediction-zeros.png", prediction, sizes, plan, "zero_density_trials",
               "Held-out zero-density observations across scored replicates")
    panel_plot(path / "prediction-zero-rate.png", prediction, sizes, plan, "zero_density_rate",
               "Held-out observations with zero predictive density (%)", percent=True)
    panel_plot(path / "search-runtime.png", optimization, sizes, plan, "mean_search_seconds",
               "Mean search wall time (s), with the shared reference reported separately")
    panel_plot(path / "near-optimal-time.png", optimization, sizes, plan, "mean_near_optimal_t0_range_ms",
               "Mean near-optimal non-decision-time contrast range (ms), when ≥ 2 candidates")
    panel_plot(path / "near-optimal-allocation.png", optimization, sizes, plan, "max_near_optimal_posterior_range",
               "Largest near-optimal trial allocation probability range within cell")
    for param in runner.PARAMETER_NAMES:
        panel_plot(path / f"parameter-{param}-rmse.png", [r for r in parameters if r["parameter"] == param],
                   sizes, plan, "rmse", f"{param} RMSE", error=("rmse_low", "rmse_high"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(100, 400))
    parser.add_argument("--output", type=Path, default=runner.ARCHIVED / "checkpoints")
    parser.add_argument("--results", type=Path, default=runner.GENERATED / "results")
    args = parser.parse_args()
    plan, plan_sha = runner.load_plan()
    sizes = plan["sizes"] if args.n is None else [args.n]
    tables = defaultdict(list)
    calibration_fits, evaluation = [], []
    for n in sizes:
        rng = np.random.default_rng([plan["seed"], plan["seed_domains"]["analysis"], n])
        cells, thresholds, calibration = all_results(args.output, plan, [n], rng)
        parameters, recovery, optimization, prediction, starts_ok = summarize(cells, plan["analysis"], rng)
        paired, paired_prediction = paired_comparisons(cells, plan["analysis"], rng)
        n_tables = {"calibration-thresholds": thresholds, "parameter-recovery": parameters,
                    "parameter-recovery-terminated-only": starts_ok, "detection": detection_rows(cells, plan),
                    "contamination-recovery": recovery, "numerical": optimization, "prediction": prediction,
                    "paired-errors": paired, "paired-prediction": paired_prediction,
                    "paired-detection": compare_paired_detection(cells, plan["analysis"], rng)}
        for name, entries in n_tables.items():
            tables[name].extend(entries)
        evaluation.extend(row for rows in cells.values() for row in rows)
        calibration_fits.extend(calibration)
    for rows in tables.values():
        if rows and "scenario" in rows[0]:
            rows.sort(key=lambda row: (list(plan["scenarios"]).index(row["scenario"]), row["n"], row["contrast_ms"]))
    destination = args.results / ("all" if args.n is None else f"n{args.n}")
    destination.mkdir(parents=True, exist_ok=True)
    write_jsonl(destination / "calibration-fits.jsonl", calibration_fits)
    write_jsonl(destination / "evaluation-fits.jsonl", evaluation)
    for name, rows in tables.items():
        write_csv(destination / f"{name}.csv", rows)
    p_values = [{"scenario": row["scenario"], "n": row["n"], "contrast_ms": row["contrast_ms"],
                 "replicate": row["replicate"], "method": row["method"], "test": test, **results}
                for row in evaluation for test, results in row["tests"].items()]
    write_csv(destination / "empirical-p-values.csv", p_values)
    make_figures(destination / "figures", plan, sizes, tables["parameter-recovery"],
                 tables["contamination-recovery"], tables["detection"], tables["prediction"],
                 tables["numerical"])
    print(json.dumps({"plan_sha256": plan_sha, "evaluation_fits": len(evaluation),
                      "calibration_fits": len(calibration_fits), "output": str(destination)}))


if __name__ == "__main__":
    main()
