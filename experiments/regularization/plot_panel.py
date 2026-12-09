"""Plot the independent paired contamination-rate and contrast estimates."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parents[2]
output = root / "generated/regularization"
output.mkdir(parents=True, exist_ok=True)
with (root / "results/regularization/analysis/independent-fits.csv").open() as file:
    all_rows = list(csv.DictReader(file))

labels = {
    "clean_null": "Clean · null",
    "clean_40": "Clean · +40 ms",
    "separated_low_40": "Separated uniform · low",
    "partial_moderate_null": "Partial uniform · moderate",
    "substantial_high_40": "Substantial overlap · high",
    "lognormal_moderate_null": "Lognormal · moderate",
    "gamma_high_40": "Gamma · high",
}
methods = [
    ("fixed_uniform", "Fixed uniform", "#4974a5", "s"),
    ("adaptive_flat", "Adaptive MLE", "#181a21", "o"),
    ("beta_1_9", "Beta(1,9)", "#a85f0d", "^"),
    ("beta_1_19", "Beta(1,19)", "#aa382d", "v"),
    ("beta_1_39", "Beta(1,39)", "#7d3c7f", "P"),
    ("combined_9", "Combined Beta(1,9)", "#2b8791", "X"),
    ("combined_19", "Combined Beta(1,19)", "#26705e", "D"),
]
values = {(row["method"], row["dataset"]): row for row in all_rows}


def column(method, key, multiplier=1):
    return [float(values[method, ds][key]) * multiplier if values[method, ds][key] else np.nan
            for ds in labels]


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.labelsize": 10, "svg.fonttype": "none"})
figure, axes = plt.subplots(1, 3, figsize=(13.6, 5.1), sharey=True)
y = np.arange(len(labels))

for idx, (ax, key, truth_key) in enumerate(zip(
        axes, ("pi_speed", "pi_accuracy", "delta_t0_ms"), ("realized_speed", "realized_accuracy", None))):
    if truth_key:
        actual = column("adaptive_flat", truth_key, 100)
    else:
        actual = [float(values["adaptive_flat", ds]["delta_t0_ms"])
                  - float(values["adaptive_flat", ds]["t0_error_ms"]) for ds in labels]
    ax.vlines(actual, y - .39, y + .39, color=".48", lw=1.2, linestyles="dashed",
              label="Realized rate / true contrast")
    for offset, (method, label, color, marker) in zip(np.linspace(-.31, .31, len(methods)), methods):
        ax.scatter(column(method, key, 100 if truth_key else 1),
                   y + offset, s=29, color=color, marker=marker, label=label, zorder=3)
    ax.set_xlabel(("Speed contamination (%)", "Accuracy contamination (%)",
                   "Non-decision-time contrast (ms)")[idx])
    ax.set_yticks(y, labels.values())
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=.2)
    if idx == 0:
        ax.set_ylim(y[-1] + .56, -.56)
    for line in y + .5:
        ax.axhline(line, color=".91", lw=.8, zorder=0)
figure.subplots_adjust(left=.20, right=.985, bottom=.23, top=.93, wspace=.16)
handles, legend_labels = axes[0].get_legend_handles_labels()
figure.legend(handles, legend_labels, loc="lower center", ncol=4, frameon=False,
              handletextpad=.55, columnspacing=1.25, bbox_to_anchor=(.54, .015))
figure.savefig(output / "independent-panel.pdf", bbox_inches="tight")
