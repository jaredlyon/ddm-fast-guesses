"""Plot the likelihood and estimated t0 contrast for each sensitivity box."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/optimization/analysis"
OUTPUT = ROOT / "generated/optimization"


def load(name):
    with (INPUT / name).open() as stream:
        return list(csv.DictReader(stream))


def label(bounds):
    if "sigma" in bounds:
        return f"Scale ≥ {bounds['sigma'][0]:.2f}"
    if "mu" in bounds:
        return "Median 80–400 ms"
    if "rates" in bounds:
        return "Rates ≤ 0.15"
    return "Scale ≥ 0.08 (reference)"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = {
        "clean-40": "Clean · +40 ms",
        "separated-00": "Separated · null",
        "lognormal-00": "Lognormal · null",
        "greater-00": "Greater overlap · null",
        "greater-40": "Greater overlap · +40 ms",
    }
    rows = load("m41-sensitivity-fits.csv")
    rows += [item for item in load("m41-pilot-fits.csv") if item["method"] == "direct"]
    style = {
        "Scale ≥ 0.04": ("#b04533", "^"),
        "Scale ≥ 0.08 (reference)": ("#263b61", "o"),
        "Scale ≥ 0.15": ("#527c9c", "s"),
        "Scale ≥ 0.25": ("#496e5c", "D"),
        "Median 80–400 ms": ("#8c5895", "p"),
        "Rates ≤ 0.15": ("#a06d29", "v"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    fig.suptitle("Adaptive lognormal fit sensitivity on the frozen pilot datasets", fontsize=16)
    for (dataset, name), axis in zip(datasets.items(), axes.flat):
        axis.set_title(name, loc="left")
        axis.axhline(int(dataset[-2:]), color="#8c8c8c", ls="--", lw=1)
        axis.axvline(0, color="#dddddd", lw=1)
        for row in rows:
            if row["dataset"] != dataset or not row.get("gain_over_nested"):
                continue
            color, marker = style[label(json.loads(row["bounds"]))]
            axis.scatter(float(row["gain_over_nested"]), float(row["delta_t0_ms"]),
                         s=54, facecolors="none", edgecolors=color, marker=marker)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#f0f0f0")
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    for name, (color, marker) in style.items():
        legend_axis.scatter([], [], s=54, marker=marker, facecolors="none", edgecolors=color, label=name)
    legend_axis.plot([], [], color="#8c8c8c", ls="--", label="Generating Δt0")
    legend_axis.legend(frameon=False, loc="center left", title="Constraint")
    fig.supxlabel("Observed log likelihood gain over the nested DDM")
    fig.supylabel("Estimated Δt0 (ms)")
    fig.savefig(OUTPUT / "constraint-sensitivity.png", dpi=180)


if __name__ == "__main__":
    main()
