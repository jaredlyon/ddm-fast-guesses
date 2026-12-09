"""Summarize checkpointed benchmark fits and render figures."""

import argparse
from collections import defaultdict
import csv
import json
from math import sqrt
import os
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import binom

from .benchmark import METHODS, ROOT, datasets


def proportion(hits, total):
    """Return a binomial proportion and its 95% Wilson interval."""
    if not total:
        return None
    p = hits / total
    z = 1.959963984540054
    scale = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / scale
    half = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / scale
    return {"hits": hits, "n": total, "rate": p,
            "lower": 0. if hits == 0 else center - half,
            "upper": 1. if hits == total else center + half}


def read_checkpoint(directory):
    uri = (Path(directory) / "benchmark.sqlite3").resolve().as_uri()
    with sqlite3.connect(uri + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        manifest = json.loads(db.execute("SELECT json FROM manifest WHERE id=1").fetchone()[0])
        records = {key: json.loads(data) for key, data in db.execute("SELECT id, json FROM datasets")}
        fits = [(records[key], method, json.loads(fit))
                for key, method, fit in db.execute("SELECT dataset, method, json FROM fits")]
    return manifest, fits


def cell(data):
    return (data["study"], data["n"], data["speed_rate"], data["accuracy_rate"], data["delta_ms"])


def errors(pairs, parameter):
    return np.array([fit["estimates"][parameter] - data["truth"][parameter]
                     for data, fit in pairs if fit["success"]])


def calibration_threshold(t0, planned, attempted):
    values = np.sort(np.abs(t0))
    n = len(values)
    if attempted != planned or not n:
        return None
    # Under independent draws, the count below the population quantile is binomial
    # for a continuous null distribution. An unavailable upper rank is unbounded.
    lower, upper = binom.ppf([.025, .975], n, .95).astype(int)
    return {
        "threshold": float(np.quantile(values, .95, method="linear")),
        "calibration_successful": n,
        "threshold_ci_lower_ms": float(values[lower - 1] * 1000) if lower else 0.,
        "threshold_ci_upper_ms": float(values[upper] * 1000) if upper < n else None,
    }


def summarize(manifest, fits):
    groups = defaultdict(list)
    for data, method, fit in fits:
        groups[(*cell(data), method)].append((data, fit))

    thresholds = {}
    calibration = {}
    n_calibrate = manifest["config"]["calibration_repetitions"]
    rows = []
    for spec in datasets(manifest["config"]):
        if spec.repetition:
            continue
        study, n, speed, accuracy, delta = cell(vars(spec))
        for method in METHODS:
            pairs = groups[(study, n, speed, accuracy, delta, method)]
            successes = sum(fit["success"] for _, fit in pairs)
            nonconverged = sum(fit["nonconverged"] for _, fit in pairs)
            t0 = errors(pairs, "delta_t0")
            a = errors(pairs, "delta_a")
            seconds = [fit["seconds"] for _, fit in pairs]
            if study == "calibration":
                calibration[n, method] = calibration_threshold(t0, n_calibrate, len(pairs))
                if calibration[n, method] is not None:
                    thresholds[n, method] = calibration[n, method]["threshold"]
            threshold = thresholds.get((n, method))
            detection = None
            if study != "calibration" and threshold is not None and successes:
                hits = sum(abs(fit["estimates"]["delta_t0"]) > threshold
                           for _, fit in pairs if fit["success"])
                detection = proportion(hits, successes)
            group = study if study in ("main", "calibration", "straddle") else "robustness"
            planned = manifest["config"].get(f"{group}_repetitions", 0)
            failure_bounds = (None, None)
            if study != "calibration" and threshold is not None and pairs:
                hits = detection["hits"] if detection else 0
                failure_bounds = (hits / len(pairs), (hits + len(pairs) - successes) / len(pairs))
            rows.append({
                "study": study, "n": n, "speed_rate": speed, "accuracy_rate": accuracy,
                "delta_ms": delta, "method": method, "planned": planned,
                "attempted": len(pairs), "successful": successes, "failed": len(pairs) - successes,
                "nonconverged": nonconverged,
                "failure_rate": (len(pairs) - successes) / len(pairs) if pairs else None,
                "nonconvergence_rate": nonconverged / len(pairs) if pairs else None,
                "bias_t0_ms": float(t0.mean() * 1000) if successes else None,
                "rmse_t0_ms": float(np.sqrt(np.mean(t0**2)) * 1000) if successes else None,
                "bias_a": float(a.mean()) if successes else None,
                "rmse_a": float(np.sqrt(np.mean(a**2))) if successes else None,
                "threshold_ms": threshold * 1000 if threshold is not None else None,
                **{key: (calibration.get((n, method)) or {}).get(key) for key in (
                    "calibration_successful", "threshold_ci_lower_ms", "threshold_ci_upper_ms"
                )},
                "detection_kind": (None if study == "calibration"
                                   else "false_positive_rate" if delta == 0 else "power"),
                "detection_missing_fit_lower": failure_bounds[0],
                "detection_missing_fit_upper": failure_bounds[1],
                "detection": detection,
                "seconds_mean": float(np.mean(seconds)) if pairs else None,
                "seconds_median": float(np.median(seconds)) if pairs else None,
                "seconds_max": max(seconds) if pairs else None,
                "seconds_total": sum(seconds),
            })
    paired = []
    for row in rows:
        if row["method"] != "em" or row["study"] == "calibration":
            continue
        key = cell(row)
        em = successful_by_repetition(groups[(*key, "em")])
        for comparator in (method for method in METHODS if method != "em"):
            other = successful_by_repetition(groups[(*key, comparator)])
            shared = sorted(em.keys() & other.keys())
            shared_fits = [(em[repetition], other[repetition]) for repetition in shared]
            em_threshold = thresholds.get((row["n"], "em"))
            other_threshold = thresholds.get((row["n"], comparator))
            em_only = other_only = detection_change = None
            if shared and em_threshold is not None and other_threshold is not None:
                detections = [(abs(a[1]["delta_t0"]) > em_threshold,
                               abs(b[1]["delta_t0"]) > other_threshold) for a, b in shared_fits]
                em_only = detections.count((True, False))
                other_only = detections.count((False, True))
                detection_change = (em_only - other_only) / len(shared)
            paired.append({
                **{name: row[name] for name in ("study", "n", "speed_rate", "accuracy_rate", "delta_ms")},
                "comparator": comparator, "both_successful": len(shared),
                "em_only_successful": len(em.keys() - other.keys()),
                "comparator_only_successful": len(other.keys() - em.keys()),
                "mean_change_absolute_t0_error_ms": (
                    float(np.mean([abs(a[1]["delta_t0"] - a[0]["delta_t0"])
                                   - abs(b[1]["delta_t0"] - b[0]["delta_t0"])
                                   for a, b in shared_fits]) * 1000) if shared else None
                ),
                "em_only_detected": em_only, "comparator_only_detected": other_only,
                "detection_rate_change": detection_change,
            })
    complete = all(row["attempted"] == row["planned"] for row in rows)
    return {"manifest": manifest, "complete": complete, "cells": rows,
            "paired_comparisons": paired}


def successful_by_repetition(pairs):
    return {data["repetition"]: (data["truth"], fit["estimates"])
            for data, fit in pairs if fit["success"]}


LABELS = {"ez": "EZ", "mle": "Standard MLE", "em": "Mixture EM",
          "ez_trim200": "EZ, trim 200 ms", "mle_trim200": "MLE, trim 200 ms",
          "ez_trim250": "EZ, trim 250 ms", "mle_trim250": "MLE, trim 250 ms",
          "mle_freev": "MLE, free drift", "em_freev": "Mixture EM, free drift"}
COLORS = {"ez": "#35659b", "mle": "#c05424", "em": "#16816e",
          "ez_trim200": "#6f9bd1", "mle_trim200": "#e08a4f",
          "ez_trim250": "#a8c4e6", "mle_trim250": "#f0b98d",
          "mle_freev": "#7a2e10", "em_freev": "#0b4a3f"}
MARKERS = {"ez": "o", "mle": "s", "em": "^",
           "ez_trim200": "P", "mle_trim200": "D",
           "ez_trim250": "X", "mle_trim250": "d",
           "mle_freev": "v", "em_freev": ">"}


def figure_setup():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140,
                         "pdf.fonttype": 42})
    return plt


def save(plt, fig, directory, name):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
    plt.close(fig)


def panels(plt, sizes, title, ylabel, stage_label):
    fig, axes = plt.subplots(1, len(sizes), squeeze=False, sharey=True,
                             figsize=(max(7.6, 4.4 * len(sizes) + 1.6), 3.7), layout="constrained")
    fig.suptitle(f"{title} · {stage_label}" if stage_label else title)
    axes[0, 0].set_ylabel(ylabel)
    for ax, n in zip(axes[0], sizes):
        ax.set_title(f"{n} trials per condition")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    return fig, axes[0]


def error_plot(plt, directory, fits, study, sizes, levels, stage_label):
    title = {"main": "Non-decision-time estimation error",
             "overlap": "Non-decision-time error with overlapping guess times",
             "straddle": "Non-decision-time error with guesses at 150–350 ms"}[study]
    fig, axes = panels(plt, sizes, title, "Estimated − true difference (ms)", stage_label)
    shown_failed_estimate = False
    for ax, n in zip(axes, sizes):
        ax.axhline(0, color=".45", linewidth=.8)
        failure_counts = defaultdict(int)
        for idx, (rate, delta) in enumerate(levels):
            for offset, method in zip(np.linspace(-.33, .33, len(METHODS)), METHODS):
                pairs = [(data, fit) for data, name, fit in fits
                         if name == method and cell(data) == (study, n, rate, 0, delta)]
                values = errors(pairs, "delta_t0") * 1000
                failure_counts[method] += len(pairs) - len(values)
                ax.scatter(np.full(len(values), idx + offset), values, color=COLORS[method],
                           marker=MARKERS[method], alpha=.72, s=22,
                           label=LABELS[method] if idx == 0 else None)
                if study == "overlap":
                    failed_values = [
                        (fit["estimates"]["delta_t0"] - data["truth"]["delta_t0"]) * 1000
                        for data, fit in pairs if not fit["success"] and fit["estimates"] is not None
                    ]
                    if failed_values:
                        shown_failed_estimate = True
                        ax.scatter(np.full(len(failed_values), idx + offset), failed_values,
                                   facecolors="none", edgecolors=COLORS[method],
                                   marker=MARKERS[method], s=30)
                if len(values) > 1:
                    ax.hlines(np.median(values), idx + offset - .04, idx + offset + .04,
                              color=COLORS[method], lw=2)
        ax.set_xticks(range(len(levels)), [f"{rate:.0%}\n{delta:+g} ms" if delta else f"{rate:.0%}\n0 ms"
                                           for rate, delta in levels])
        ax.set_xlabel("Speed guess rate / true difference")
        failures = [f"{LABELS[method]} ({count})" for method, count in failure_counts.items() if count]
        if failures:
            ax.set_title(f"{n} trials per condition\nFailed fits · {', '.join(failures)}",
                         fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center",
               frameon=False, fontsize=8)
    if shown_failed_estimate:
        fig.supxlabel("Open markers show estimates from failed fits", fontsize=8)
    save(plt, fig, directory, "t0_error" if study == "main" else f"{study}_error")


def detection_plot(plt, directory, summary, delta, sizes, rates, stage_label):
    title, name = (("False-positive rate", "false_positive") if delta == 0
                   else (f"Detection power for the {delta:+g} ms control",
                         "power" if delta == 40 else f"power_{delta:+g}_ms"))
    fig, axes = panels(plt, sizes, title, "Detection rate among successful fits", stage_label)
    fig.supxlabel("95% Wilson intervals conditional on the fitted detection threshold", fontsize=8)
    lookup = {(row["n"], row["speed_rate"], row["method"]): row["detection"]
              for row in summary["cells"] if row["study"] == "main" and row["delta_ms"] == delta}
    for n, ax in zip(sizes, axes):
        if delta == 0:
            ax.axhline(.05, color=".45", linestyle=":", linewidth=1)
        for idx, rate in enumerate(rates):
            for offset, method in zip(np.linspace(-.3, .3, len(METHODS)), METHODS):
                info = lookup.get((n, rate, method))
                if info:
                    p = info["rate"]
                    ax.errorbar(idx + offset, p, yerr=[[p-info["lower"]], [info["upper"]-p]],
                                fmt=MARKERS[method], color=COLORS[method], capsize=2,
                                label=LABELS[method] if idx == 0 else None)
        ax.set_xticks(range(len(rates)), [f"{rate:.0%}" for rate in rates])
        ax.set_ylim(-.06, 1.06)
        ax.set_xlabel("Speed guess rate")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside right center", frameon=False, fontsize=8)
    save(plt, fig, directory, name)


def guess_plot(plt, directory, fits, sizes, stage_label):
    points = [(data, fit) for data, method, fit in fits
              if method == "em" and data["study"] == "main" and fit["success"]]
    fig, axes = panels(plt, sizes, "Recovery of fast-guess rates", "Estimated guess rate (%)", stage_label)
    limit = max([.05, *(max(*data["realized_rates"].values(), fit["estimates"]["pi_speed"],
                            fit["estimates"]["pi_accuracy"]) for data, fit in points)]) * 105
    for n, ax in zip(sizes, axes):
        ax.plot([0, limit], [0, limit], color=".5", ls=":", linewidth=1)
        for condition, marker, color in (("speed", "o", "#16816e"), ("accuracy", "x", "#6b4b8a")):
            ax.scatter([data["realized_rates"][condition] * 100 for data, _ in points if data["n"] == n],
                       [fit["estimates"][f"pi_{condition}"] * 100 for data, fit in points if data["n"] == n],
                       label=condition.capitalize(), marker=marker, color=color, alpha=.75)
        ax.set_xlim(-limit * .04, limit)
        ax.set_ylim(-limit * .04, limit)
        ax.set_xlabel("Realized guess rate (%)")
    axes[0].legend(frameon=False, fontsize=8)
    save(plt, fig, directory, "guess_rates")


def report(directory, output=None):
    manifest, fits = read_checkpoint(directory)
    directory = Path(output) if output is not None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(manifest, fits)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    rows = []
    for row in summary["cells"]:
        flat = {key: value for key, value in row.items() if key != "detection"}
        for key in ("hits", "n", "rate", "lower", "upper"):
            flat[f"detection_{key}"] = (row["detection"] or {}).get(key)
        rows.append(flat)
    write_csv(directory / "summary.csv", rows)
    if summary["paired_comparisons"]:
        write_csv(directory / "paired_comparisons.csv", summary["paired_comparisons"])

    if not fits:
        return
    plt = figure_setup()
    config = manifest["config"]
    sizes, rates, deltas = (config[key] for key in ("trial_counts", "speed_rates", "delta_t0_ms"))
    stage_label = (
        "In progress" if not summary["complete"] else
        "Pilot" if config["main_repetitions"] <= 5 else
        "Initial benchmark" if config["main_repetitions"] == 100 else ""
    )
    if config["main_repetitions"]:
        error_plot(plt, directory, fits, "main", sizes,
                   [(rate, delta) for rate in rates for delta in deltas], stage_label)
        for delta in deltas:
            detection_plot(plt, directory, summary, delta, sizes, rates, stage_label)
        guess_plot(plt, directory, fits, sizes, stage_label)
    if any(data["study"] == "overlap" for data, _, _ in fits):
        error_plot(plt, directory, fits, "overlap", config["robustness_trial_counts"],
                   [(config["robustness_rate"], delta) for delta in deltas],
                   "Exploratory" if summary["complete"] else "Exploratory · In progress")
    if any(data["study"] == "straddle" for data, _, _ in fits):
        error_plot(plt, directory, fits, "straddle", sizes,
                   [(config["robustness_rate"], delta) for delta in deltas], stage_label)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Write reports separately from the checkpoint")
    args = parser.parse_args()
    report(args.directory, args.output)


if __name__ == "__main__":
    main()
