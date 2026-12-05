"""Summarize adaptive pilot checkpoints and evaluate fixed-nuisance slices."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters, AdaptiveBounds
from .mle import PARAMETER_NAMES

NAMES = (*PARAMETER_NAMES, "pi_speed", "pi_accuracy", "mu", "sigma")
SLICE_PAIRS = ((3, 1), (3, 5), (5, 7), (7, 8), (3, 7), (3, 8), (1, 5))
HALF_WIDTH = {1: .23, 3: .080, 5: .07, 7: .35, 8: .25}


def write_csv(path, rows):
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            writer.writerows(rows)


def fit_rows(cells):
    for cell in cells:
        for method, fit in cell["fits"].items():
            estimates = fit["estimates"] or {}
            truth = cell["generation"]["parameters"]
            t0_error = (estimates["delta_t0"] - (truth["t0_accuracy"] - truth["t0_speed"])
                        if "delta_t0" in estimates else None)
            a_error = (estimates["delta_a"] - (truth["a_accuracy"] - truth["a_speed"])
                       if "delta_a" in estimates else None)
            yield {
                "scenario": cell["scenario"], "delta_ms": cell["delta_ms"], "method": method,
                "success": fit["success"], "status": fit["status"], "seconds": fit["seconds"],
                "iterations": fit.get("iterations"), "log_likelihood": fit.get("log_likelihood"),
                "nominal_speed": cell["generation"]["rates"]["speed"],
                "nominal_accuracy": cell["generation"]["rates"]["accuracy"],
                "realized_speed": cell["realized_rates"]["speed"],
                "realized_accuracy": cell["realized_rates"]["accuracy"],
                "t0_error_ms": t0_error * 1000 if t0_error is not None else None,
                "a_error": a_error, **estimates,
                "fitted_median_s": ((fit.get("fitted_distribution") or {}).get("quantile_s")
                                    or [None] * 5)[2],
                "median_error_s": fit.get("median_error_s"),
                "bound_hits": json.dumps(fit.get("bound_hits", {})),
                **fit.get("classification", {}),
            }


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenario"], row["method"]].append(row)
    for (scenario, method), fits in sorted(groups.items()):
        successful = [fit for fit in fits if fit["success"]]
        finite = [fit for fit in fits if fit["t0_error_ms"] is not None]
        result = {"scenario": scenario, "method": method, "fits": len(fits),
                  "converged": len(successful), "finite": len(finite),
                  "mean_seconds": np.mean([fit["seconds"] for fit in fits])}
        for subset, selection in (("converged", successful), ("finite", finite)):
            for name in ("t0_error_ms", "a_error"):
                errors = np.asarray([fit[name] for fit in selection if fit[name] is not None])
                result[f"{name}_bias_{subset}"] = errors.mean() if errors.size else None
                result[f"{name}_rmse_{subset}"] = np.sqrt(np.mean(errors**2)) if errors.size else None
        yield result


def likelihood_slices(cells):
    for cell in cells:
        method = "adaptive" if "adaptive" in cell["fits"] else "adaptive_budget12"
        fit = cell["fits"].get(method)
        if fit is None or fit["estimates"] is None:
            continue
        model = AdaptiveLikelihood(pd.DataFrame(cell["observations"]))
        center = np.array([fit["estimates"][name] for name in NAMES])
        reference = model.log_likelihood(AdaptiveParameters.from_vector(center))
        bounds = AdaptiveBounds(**fit["bounds"]).array()
        for first, second in SLICE_PAIRS:
            axes = []
            for i in (first, second):
                grid = center[i] + np.linspace(-HALF_WIDTH[i], HALF_WIDTH[i], 13)
                axes.append(np.unique(np.clip(grid, *bounds[i])))
            for a in axes[0]:
                for b in axes[1]:
                    values = center.copy()
                    values[[first, second]] = a, b
                    likelihood = model.log_likelihood(AdaptiveParameters.from_vector(values))
                    yield {
                        "scenario": cell["scenario"], "delta_ms": cell["delta_ms"],
                        "method": method,
                        "axis_1": NAMES[first], "axis_2": NAMES[second],
                        "value_1": a, "value_2": b,
                        "median_1_s": np.exp(a) if first == 7 else None,
                        "median_2_s": np.exp(b) if second == 7 else None,
                        "reference_log_likelihood": reference,
                        "log_likelihood_difference": (likelihood - reference
                                                      if np.isfinite(likelihood) else None),
                        "finite": bool(np.isfinite(likelihood)),
                    }


def plot_slices(path, rows):
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = (("t0_speed", "a_speed"), ("t0_speed", "pi_speed"), ("mu", "sigma"))
    frame = pd.DataFrame(rows)
    cells = list(frame.groupby(["scenario", "delta_ms"]))
    fig, axes = plt.subplots(len(cells), len(pairs), figsize=(10, 2.8 * len(cells)),
                             squeeze=False, layout="constrained")
    axis_labels = {"t0_speed": "Speed non-decision time (ms)",
                   "a_speed": "Speed boundary separation", "pi_speed": "Speed guess rate",
                   "mu": "Guess RT median (ms)", "sigma": "Guess log-scale SD"}

    def display(values, name):
        if name == "mu":
            return 1000 * np.exp(values)
        return 1000 * values if name == "t0_speed" else values

    for ((scenario, contrast), cell), panels in zip(cells, axes):
        for (x_name, y_name), ax in zip(pairs, panels):
            values = cell[(cell.axis_1 == x_name) & (cell.axis_2 == y_name)]
            grid = values.pivot(index="value_2", columns="value_1",
                                values="log_likelihood_difference")
            mesh = ax.pcolormesh(display(grid.columns.to_numpy(), x_name),
                                 display(grid.index.to_numpy(), y_name),
                                 grid.to_numpy(dtype=float), shading="nearest",
                                 vmin=-12, vmax=0, cmap="viridis")
            ax.set(xlabel=axis_labels[x_name], ylabel=axis_labels[y_name],
                   title=f"{scenario}, {contrast:+d} ms")
    fig.colorbar(mesh, ax=axes, label="Log likelihood minus EM incumbent",
                 extend="both", shrink=.8)
    fig.savefig(path, dpi=160)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("pilot"))
    parser.add_argument("--slices", action="store_true")
    args = parser.parse_args()
    cells = [json.loads(path.read_text()) for path in sorted(args.directory.glob("*.json"))]
    rows = list(fit_rows(cells))
    write_csv(args.directory / "fits.csv", rows)
    write_csv(args.directory / "summary.csv", list(aggregate(rows)))
    if args.slices:
        selected = [cell for cell in cells if (cell["scenario"], cell["delta_ms"]) in
                    {("clean", 40), ("separated", 0), ("lognormal", 0), ("partial", 40), ("greater", 0)}]
        slices = list(likelihood_slices(selected))
        write_csv(args.directory / "fixed_nuisance_slices.csv", slices)
        plot_slices(args.directory / "fixed_nuisance_slices.png", slices)


if __name__ == "__main__":
    main()
