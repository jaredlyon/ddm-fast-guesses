"""Render the five report figures from fitted empirical densities and tables."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from ddm_project.adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters
from ddm_project.ddm import CONDITIONS, DDMLikelihood
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior
from experiments.empirical_analysis.data import load
from experiments.empirical_analysis.fit import configuration, jobpath
from experiments.empirical_analysis.report import LABEL, MAIN, RESULTS
from experiments.adaptive_mixture.replicated.runner import read

COLORS = {
    "ez": "#646a75", "ordinary": "#646a75", "trim250": "#8a633c",
    "fixed_narrow": "#96754a", "fixed_broad": "#a76d00", "adaptive_flat": "#3174a1",
    "beta_1_9": "#786199", "combined_9": "#137768", "mix_wide_var": "#ad4f45",
}
FIGURES = RESULTS / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#232b35",
                     "text.color": "#232b35", "axes.edgecolor": "#59616c", "pdf.fonttype": 42,
                     "savefig.dpi": 300, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(figure, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(FIGURES / f"{name}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def participant_fig(estimates):
    methods = ["ordinary", "trim250", "fixed_broad", "adaptive_flat", "beta_1_9", "combined_9"]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 6.6), sharex=True, sharey=True, layout="constrained")
    for drift, ax in zip(("shared", "free"), axes):
        wide = estimates[estimates.drift.eq(drift)].pivot(index="participant", columns="method",
                                                         values="delta_t0_ms")[methods]
        for row in wide.to_numpy():
            ax.plot(np.arange(len(methods)), row, color="#718098", alpha=.38, lw=.75, zorder=1)
        ax.axhline(0, color="#1f252e", lw=.9, ls="--", zorder=0)
        for k, name in enumerate(methods):
            ax.scatter(np.full(len(wide), k), wide[name], s=17, color=COLORS[name],
                       alpha=.74, edgecolor="white", linewidth=.25)
        ax.plot(np.arange(len(methods)), wide.median(), color="#222830", lw=1.6, marker="D",
                ms=4, label="Participant median")
        ax.set(ylabel="Accuracy − speed (ms)", title=f"{drift.capitalize()} drift")
        ax.grid(axis="y", alpha=.16)
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].set_xticks(range(len(methods)), ["Ordinary\nMLE", "250 ms\ntrim", "Uniform\n1–300 ms",
                                             "Adaptive\nMLE", "Rate\nMAP", "Combined\nMAP"])
    save(fig, "figure-1-participant-contrasts")


def group_fig(group):
    methods = ["ez", *MAIN, "mix_wide_var"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.6), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    for metric, title, unit, ax in zip(("delta_t0_ms", "delta_a"), ("A  Non-decision time", "B  Boundary separation"),
                                       ("Accuracy − speed (ms)", "Accuracy − speed"), axes):
        selected = group[group.metric.eq(metric)].set_index("estimator")
        ax.axvline(0, color="#555e6b", lw=.9, ls="--")
        for i, method in enumerate(methods):
            options = [("shared", -.15, "o"), ("free", .15, "s")]
            if method in ("ez", "mix_wide_var"):
                options = [("native" if method == "ez" else "legacy", 0, "D")]
            for drift, offset, marker in options:
                key = f"{method}/{drift}"
                if key not in selected.index:
                    continue
                row = selected.loc[key]
                col = COLORS[method]
                y = i + offset
                ax.hlines(y, row.mean_lo, row.mean_hi, color=col, lw=1.25)
                ax.scatter(row["mean"], y, color=col, marker=marker, s=20, zorder=3)
                if metric == "delta_t0_ms":
                    ax.hlines(y + .085, row.median_lo, row.median_hi, color=col,
                              lw=.8, linestyles="dotted", alpha=.65)
                    ax.scatter(row["median"], y + .085, edgecolor=col, facecolor="white",
                               marker=marker, s=16, linewidth=.8, zorder=3)
        ax.set(xlabel=unit, title=title)
        ax.grid(axis="x", alpha=.14)
    axes[0].set_yticks(range(len(methods)), [LABEL[m] for m in methods])
    axes[0].invert_yaxis()
    handles = [
        Line2D([], [], color="#424b58", marker="o", label="Shared drift mean"),
        Line2D([], [], color="#424b58", marker="s", label="Free drift mean"),
        Line2D([], [], color="#424b58", marker="D", label="EZ / archived mean"),
        Line2D([], [], color="#424b58", marker="o", ls=":", markerfacecolor="white",
               label="Median (panel A)"),
    ]
    fig.legend(handles=handles, ncols=2, loc="outside lower center", frameon=False)
    save(fig, "figure-2-group-contrasts")


def illustration_participants(estimates):
    wide = estimates[estimates.drift.eq("shared")].pivot(index="participant", columns="method",
                                                       values="delta_t0_ms")
    a = wide.dropna(subset=["adaptive_flat"]).adaptive_flat.sort_values(kind="stable")
    b = (wide.adaptive_flat - wide.combined_9).abs().sort_values(ascending=False, kind="stable").dropna()
    return list(dict.fromkeys([int(a.index[(len(a) - 1) // 2]), int(b.index[0])]))


def selected_parameters(participant, method):
    fit, _ = read(jobpath(participant, "shared", None) / f"{method}.fit.json")
    return AdaptiveParameters.from_vector(fit["winner"]["estimate"])


def predicted_curves(rt, choice, condition, params, settings):
    sample = pd.DataFrame({"rt_s": rt, "choice": choice, "condition": condition})
    component = DDMLikelihood(sample, settings).density(params.ddm)
    pi = params.rates[CONDITIONS.index(condition)]
    contaminant = pi * np.exp(params.guess.log_joint(rt))
    total = (1 - pi) * component + contaminant
    posterior = np.divide(contaminant, total, out=np.full_like(total, np.nan), where=total > 0)
    return (1 - pi) * component, contaminant, total, posterior


def structure_fig(data, chosen, settings):
    fig, axes = plt.subplots(2 * len(chosen), 4, figsize=(10.4, 2.0 * len(chosen) * 2.0),
                             squeeze=False, layout="constrained")
    colors = ["#3a6b99", "#ac5d23", "#24282d"]
    for i, participant in enumerate(chosen):
        participant_data = data[data.participant.eq(participant)]
        for j, condition in enumerate(CONDITIONS):
            group = participant_data[participant_data.condition.eq(condition)]
            upper = min(1.75, max(.85, 1.04 * group.rt_s.quantile(.98)))
            rt = np.linspace(.001, upper, 1400)
            bins = np.linspace(0, upper, 28)
            row = axes[2 * i + j]
            for k, choice in enumerate((1, 0)):
                actual = group[group.choice.eq(choice)]
                counts, _ = np.histogram(actual.rt_s, bins=bins)
                row[k].bar(bins[:-1], counts / (len(group) * np.diff(bins)), width=np.diff(bins),
                           align="edge", color="#ced5db", alpha=.75, lw=0)
                for method, style in (("adaptive_flat", "-"), ("combined_9", "--")):
                    params = selected_parameters(participant, method)
                    ddm, contaminant, total, probability = predicted_curves(rt, choice, condition,
                                                                          params, settings)
                    for density, color in zip((ddm, contaminant, total), colors):
                        row[k].plot(rt, density, color=color, ls=style, lw=1.05)
                    ax = row[k + 2]
                    ax.plot(rt, probability, ls=style, lw=1.05, color=COLORS[method])
                    if len(actual):
                        _, _, _, pp = predicted_curves(actual.rt_s.to_numpy(), choice, condition,
                                                       params, settings)
                        ax.scatter(actual.rt_s, pp, s=4, color=COLORS[method], alpha=.22, lw=0)
                row[k].set(xlim=(0, upper), ylim=(0, None))
                row[k + 2].set(xlim=(0, upper), ylim=(-.04, 1.04))
                row[k + 2].axhline(.5, ls=":", c="#787f89", lw=.65)
            row[0].set_ylabel(f"P{participant:02} · {condition}\nJoint density (s⁻¹)")
            row[2].set_ylabel("Posterior probability")
            if i == len(chosen) - 1 and j == 1:
                for ax in row:
                    ax.set_xlabel("RT (s)")
    for ax, name in zip(axes[0], ("Correct density", "Error density", "Correct posterior", "Error posterior")):
        ax.set_title(name)
    handles = [Line2D([], [], color=color, label=label) for color, label in
               zip(colors, ("Weighted DDM", "Weighted contaminant", "Total"))]
    handles += [Line2D([], [], color="#424b58", ls=style, label=label) for style, label in
                (("-", "Adaptive MLE"), ("--", "Combined MAP"))]
    fig.legend(handles=handles, ncols=5, frameon=False, loc="outside lower center")
    save(fig, "figure-3-learned-density")


def prediction_fig():
    p = pd.read_csv(RESULTS / "cv-participants.csv")
    summary = pd.read_csv(RESULTS / "cv-summary.csv").set_index("method")
    methods = [m for m in ("ordinary", "trim250", "fixed_broad", "adaptive_flat", "beta_1_9",
                          "combined_9", "mix_wide_var") if m in summary.index]
    contrast = pd.read_csv(RESULTS / "cv-common-finite-by-participant.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.2, 4.0), sharey=True, layout="constrained",
                                     gridspec_kw={"width_ratios": [1.4, 1]})
    for i, method in enumerate(methods):
        ref = "combined_9"
        if method == ref:
            values = np.zeros(p.loc[p.method.eq(ref), "score"].notna().sum())
        else:
            direct = contrast[(contrast.a == method) & (contrast.b == ref)]
            reverse = contrast[(contrast.b == method) & (contrast.a == ref)]
            values = np.r_[direct["mean"], -reverse["mean"]]
        left.scatter(values, np.full(len(values), i), color=COLORS[method], alpha=.5, s=19, lw=0)
        if len(values):
            left.scatter(np.mean(values), i, marker="D", color=COLORS[method], edgecolor="white",
                         linewidth=.45, s=34, zorder=3)
        counts = summary.loc[method]
        right.barh(i, counts.neg_inf_participants, color=COLORS[method], alpha=.7, height=.52)
        n_folds, n_zeros = int(counts.neg_inf_folds), int(counts.zeros)
        fold_label = "fold" if n_folds == 1 else "folds"
        trial_label = "trial" if n_zeros == 1 else "trials"
        right.text(counts.neg_inf_participants + .23, i,
                   f"{n_folds} {fold_label} · {n_zeros} {trial_label}"
                   + (f" · {int(counts.failed_folds)} failed" if counts.failed_folds else ""),
                   va="center", fontsize=8)
    left.axvline(0, c="#4c5562", ls="--", lw=.85)
    left.set(xlabel="Mean joint log-score difference vs. Combined MAP",
             title="A  Participant pairs on common finite trials")
    right.set(xlabel="Participants with exact −∞ score",
              xlim=(0, max(summary.neg_inf_participants) + 8), title="B  Exact predictive support")
    left.set_yticks(range(len(methods)), [LABEL[m] for m in methods])
    left.invert_yaxis()
    right.tick_params(axis="y", left=False)
    for ax in (left, right):
        ax.grid(axis="x", alpha=.16)
    save(fig, "figure-4-prediction")


def identifiability_fig(data, estimates, chosen, settings, bounds, config):
    fig, axes = plt.subplots(len(chosen), 4, figsize=(11.0, 2.8 * len(chosen)), squeeze=False,
                             layout="constrained", gridspec_kw={"width_ratios": [1.55, 1., 1., 1.]})
    pairs = [(3, 5), (3, 7), (5, 7)]
    labels = {3: "Speed t₀ (ms)", 5: "Speed rate (%)", 7: "Contaminant median (ms)"}
    half_width = {3: .075, 5: .10, 7: .45}
    transform = {3: lambda x: x * 1000, 5: lambda x: x * 100, 7: lambda x: np.exp(x) * 1000}
    results = []
    ranges = pd.read_csv(RESULTS / "adaptive-near-optimal.csv")
    for i, p in enumerate(chosen):
        rows = data.loc[data.participant.eq(p)]
        ax = axes[i, 0]
        subset = estimates[(estimates.drift == "shared") & estimates.method.isin(
            ["adaptive_flat", "combined_9"])]
        paired = subset.pivot(index="participant", columns="method", values=["pi_speed", "delta_t0_ms"])
        for _, r in paired.iterrows():
            ax.plot([100 * r["pi_speed", m] for m in ("adaptive_flat", "combined_9")],
                    [r["delta_t0_ms", m] for m in ("adaptive_flat", "combined_9")],
                    color="#a1aab4", lw=.8)
        for m, marker in (("adaptive_flat", "o"), ("combined_9", "s")):
            e = paired.loc[p]
            ax.scatter(100 * paired["pi_speed", m], paired["delta_t0_ms", m],
                       s=14, color=COLORS[m], marker=marker, alpha=.7)
            spread = ranges.loc[(ranges.participant == p) & (ranges.method == m) &
                                (ranges.drift == "shared")].iloc[0]
            ax.vlines(100 * e["pi_speed", m], spread.delta_t0_ms_min, spread.delta_t0_ms_max,
                      color=COLORS[m], lw=2.1)
            ax.scatter(100 * e["pi_speed", m], e["delta_t0_ms", m],
                       s=55, color=COLORS[m], marker=marker, edgecolor="#26282c", label=LABEL[m])
        ax.axhline(0, color="#666", lw=.55, ls=":")
        ax.set(xlabel="Speed contamination (%)", ylabel="Accuracy − speed t₀ (ms)",
               title=f"P{p:02} highlighted")
        if i == 0:
            ax.legend(frameon=False, fontsize=7)
        method = "combined_9"
        model = MAPLikelihood(AdaptiveLikelihood(rows, settings), bounds,
                              MixturePrior.from_config(config[method]["prior"]))
        base = selected_parameters(p, method).vector()
        base_obj = model.objective(base)
        box = bounds.array()
        for ax, (x_index, y_index) in zip(axes[i, 1:], pairs):
            new_axis = []
            for index in (x_index, y_index):
                limits = np.clip(base[index] + np.array([-1, 1]) * half_width[index], *box[index])
                new_axis.append(np.unique(np.r_[np.linspace(*limits, 31), base[index]]))
            xv, yv = new_axis
            z = np.zeros((len(yv), len(xv)))
            for j, y in enumerate(yv):
                for k, x in enumerate(xv):
                    value = base.copy()
                    value[[x_index, y_index]] = x, y
                    z[j, k] = model.objective(value) - base_obj
                    results.append({"participant": p, "method": method, "x_parameter": labels[x_index],
                                    "y_parameter": labels[y_index], "x": transform[x_index](x),
                                    "y": transform[y_index](y), "objective_change": z[j, k]})
            x, y = transform[x_index](xv), transform[y_index](yv)
            art = ax.pcolormesh(x, y, z.clip(-20, 0), shading="nearest", cmap="cividis", vmin=-20, vmax=0)
            if z.min() < -1 < z.max():
                ax.contour(x, y, z, levels=[-1], colors=["white"], linewidths=.75)
            ax.scatter(transform[x_index](base[x_index]), transform[y_index](base[y_index]),
                       marker="x", color="#a9371d", s=34)
            ax.set(xlabel=labels[x_index], ylabel=labels[y_index])
    fig.colorbar(art, ax=axes[:, 1:].ravel(), label="Δ MAP objective (clipped at −20)", shrink=.8)
    pd.DataFrame(results).to_csv(RESULTS / "fixed-nuisance-slices.csv", index=False)
    save(fig, "figure-5-identifiability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["full", "cv", "all"])
    args = parser.parse_args()
    if args.phase != "cv":
        estimates = pd.read_csv(RESULTS / "participants.csv")
        group = pd.read_csv(RESULTS / "cognitive-group.csv")
        data, _ = load()
        _, settings, bounds, config = configuration()
        chosen = illustration_participants(estimates)
        participant_fig(estimates)
        group_fig(group)
        structure_fig(data, chosen, settings)
        identifiability_fig(data, estimates, chosen, settings, bounds, config)
        print("Illustrative participants:", chosen)
    if args.phase != "full":
        prediction_fig()


if __name__ == "__main__":
    main()
