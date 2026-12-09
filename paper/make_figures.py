"""Render report assets and check numeric claims without changing the hand-edited draft."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from ddm_project.benchmark_report import figure_setup, save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "generated/report_draft"
DRAFT = ROOT / "results/report_draft/REPORT_DRAFT.md"
BENCH = "results/parameter_recovery/fixed_window/summary.csv"
REAL = "results/empirical_analysis/historical/fits/summary.csv"
NULL = "results/empirical_analysis/historical/ordinary_null/null_summary.csv"
PEOPLE = "results/empirical_analysis/historical/fits/participants.csv"
EST = "results/empirical_analysis/historical/fits/estimates.csv"
CHECK = "results/empirical_analysis/historical/fits/fit_check.csv"
DB = "archive/records/parameter_recovery/fixed_window/benchmark.sqlite3"
PAIRED = "results/parameter_recovery/fixed_window/paired_comparisons.csv"
METHODS = ["ez", "ez_trim200", "ez_trim250", "mle", "mle_trim200", "mle_trim250", "em", "mle_freev", "em_freev"]
EMPIRICAL = [m for m in METHODS if m != "em_freev"] + ["em_wide", "em_wide_freev"]
LABELS = {"ez": "EZ", "ez_trim200": "EZ trim 200", "ez_trim250": "EZ trim 250",
          "mle": "MLE", "mle_trim200": "MLE trim 200", "mle_trim250": "MLE trim 250",
          "em": "EM", "mle_freev": "MLE free drift", "em_freev": "EM free drift",
          "em_wide": "EM wide", "em_wide_freev": "EM wide free drift"}


def inputs():
    paths = [BENCH, REAL, NULL, PEOPLE, EST, CHECK, PAIRED]
    result = {p: pd.read_csv(ROOT / p) for p in paths}
    with sqlite3.connect((ROOT / DB).resolve().as_uri() + "?mode=ro", uri=True) as db:
        result["manifest"] = json.loads(db.execute("SELECT json FROM manifest WHERE id=1").fetchone()[0])
        result["datasets"] = {k: json.loads(v) for k, v in db.execute("SELECT id,json FROM datasets")}
        result["fits"] = [(key, method, json.loads(record)) for key, method, record in db.execute("SELECT dataset,method,json FROM fits")]
    return result


def one(frame, **where):
    selected = frame
    for key, value in where.items():
        selected = selected.loc[selected[key] == value]
    assert len(selected) == 1, (where, len(selected))
    return selected.iloc[0]


def table(name, frame):
    frame.to_csv(OUT / "tables" / f"{name}.csv", index=False, float_format="%.8g")
    def text(value):
        if pd.isna(value):
            return ""
        return f"{value:.4g}" if isinstance(value, (float, np.floating)) else str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines.extend("| " + " | ".join(text(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    (OUT / "tables" / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_tables(data):
    s = data[BENCH]
    selected = s.loc[s.study.isin(["main", "straddle"])]
    keys = ["study", "n", "speed_rate", "method"]
    null = selected.loc[selected.delta_ms == 0].copy()
    power = selected.loc[selected.delta_ms == 40]
    columns = ["failed", "detection_hits", "detection_n", "detection_rate", "detection_lower", "detection_upper"]
    joined = null[keys + ["threshold_ms"] + columns].merge(
        power[keys + columns], on=keys, suffixes=("_null", "_effect"), validate="one_to_one")
    def detection_cell(row, suffix):
        return (f"{100*row[f'detection_rate_{suffix}']:.1f}% "
                f"[{100*row[f'detection_lower_{suffix}']:.1f}, {100*row[f'detection_upper_{suffix}']:.1f}] "
                f"({int(row[f'detection_hits_{suffix}'])}/{int(row[f'detection_n_{suffix}'])})")
    table("detection", pd.DataFrame([{
        "Study": row.study, "n": row.n, "Speed guesses (%)": 100*row.speed_rate,
        "Method": LABELS[row.method], "Cutoff (ms)": round(row.threshold_ms, 2),
        "FPR [95% CI] (hits/n)": detection_cell(row, "null"),
        "Power [95% CI] (hits/n)": detection_cell(row, "effect"),
        "Failures null/effect": f"{int(row.failed_null)}/{int(row.failed_effect)}"
    } for _, row in joined.iterrows()]))
    recovery = null.loc[null.speed_rate == .05].merge(
        data[PAIRED].rename(columns={"comparator": "method"}),
        on=keys + ["accuracy_rate", "delta_ms"], how="left", validate="one_to_one")
    table("recovery", recovery[["study", "n", "method", "bias_t0_ms", "rmse_t0_ms",
                               "bias_a", "rmse_a", "mean_change_absolute_t0_error_ms"]].rename(columns={
        "bias_t0_ms": "Δt₀ bias (ms)", "rmse_t0_ms": "Δt₀ RMSE (ms)",
        "bias_a": "Δa bias", "rmse_a": "Δa RMSE",
        "mean_change_absolute_t0_error_ms": "Paired EM-minus-method absolute error (ms)"}))
    rows = []
    for method in EMPIRICAL:
        real, null = one(data[REAL], method=method), one(data[NULL], method=method)
        rows.append({
            "Method": LABELS[method],
            "Real Δt₀ mean [95% CI] (ms)": f"{real.delta_t0_mean_ms:.1f} [{real.delta_t0_ci_lower_ms:.1f}, {real.delta_t0_ci_upper_ms:.1f}]",
            "Null Δt₀ mean [95% CI] (ms)": f"{null.null_delta_t0_mean_ms:.1f} [{null.null_ci_lower_ms:.1f}, {null.null_ci_upper_ms:.1f}]",
            "Real minus null (ms)": round(null.real_minus_null_ms, 1),
            "Real mean Δa": round(real.delta_a_mean, 3),
            "Accuracy MAE": round(real.accuracy_mae, 4),
            "Correct/error quantile MAE (ms)": f"{real.correct_quantile_mae_ms:.1f}/{real.error_quantile_mae_ms:.1f}",
            "Failures real/null": f"{int(real.failed)}/{int(null.failed)}",
        })
    table("dutilh", pd.DataFrame(rows))


def finish(plt, fig, name):
    save(plt, fig, OUT / "figures", name)


def make_figures(data):
    plt = figure_setup()
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "savefig.dpi": 350, "pdf.fonttype": 42, "ps.fonttype": 42})
    s = data[BENCH]
    y = np.arange(len(METHODS))
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 6.4), sharex=True, sharey=True, layout="constrained")
    for row, study in enumerate(["main", "straddle"]):
        for col, n in enumerate([100, 400]):
            ax = axes[row, col]
            for delta, shift, color, marker, label in [(0, -.16, "#35659b", "o", "False positive"),
                                                       (40, .16, "#c05424", "s", "Power")]:
                values = s.loc[(s.study == study) & (s.n == n) & (s.speed_rate == .05) & (s.delta_ms == delta)].set_index("method").loc[METHODS]
                v = values.detection_rate.to_numpy() * 100
                ax.errorbar(v, y + shift, xerr=np.array([v - values.detection_lower.to_numpy()*100,
                                                        values.detection_upper.to_numpy()*100 - v]),
                            fmt=marker, ms=3, lw=.7, capsize=1.5, color=color, label=label)
            ax.axvline(5, color=".6", lw=.6, ls="--")
            ax.set(title=f"{'Main' if study == 'main' else 'Straddle'} · n={n}", xlim=(-4, 104), xticks=[0, 50, 100])
            ax.set_yticks(y, [LABELS[m] for m in METHODS])
            if row == 1:
                ax.set_xlabel("Detection (%)")
    axes[0, 0].invert_yaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    finish(plt, fig, "detection")

    fig, axes = plt.subplots(2, 2, figsize=(3.5, 6.4), sharey=True, layout="constrained")
    for row, study in enumerate(["main", "straddle"]):
        for col, metric in enumerate(["bias_t0_ms", "rmse_t0_ms"]):
            ax = axes[row, col]
            for n, shift, color, marker in [(100, -.13, "#35659b", "o"), (400, .13, "#c05424", "s")]:
                values = s.loc[(s.study == study) & (s.n == n) & (s.speed_rate == .05) & (s.delta_ms == 0)].set_index("method").loc[METHODS]
                ax.plot(values[metric], y + shift, marker, ms=3, color=color, label=f"n={n}")
            ax.axvline(0, color=".6", lw=.6)
            ax.set_title(("Main" if study == "main" else "Straddle") + (" · bias" if col == 0 else " · RMSE"))
            ax.set_yticks(y, [LABELS[m] for m in METHODS])
            if row == 1:
                ax.set_xlabel("Δt₀ error (ms)")
    axes[0, 0].invert_yaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    finish(plt, fig, "recovery")

    d = data[NULL].set_index("method").loc[EMPIRICAL]
    fig, ax = plt.subplots(figsize=(3.5, 4.2), layout="constrained")
    y = np.arange(len(d))
    for prefix, shift, color, marker, label in [("real", -.14, "#35659b", "o", "Real"),
                                               ("null", .14, "#c05424", "s", "Simulated null")]:
        mean = d[f"{prefix}_delta_t0_mean_ms"].to_numpy()
        ax.errorbar(mean, y + shift, xerr=np.array([mean-d[f"{prefix}_ci_lower_ms"].to_numpy(),
                                                   d[f"{prefix}_ci_upper_ms"].to_numpy()-mean]),
                    fmt=marker, color=color, ms=3.5, lw=.8, capsize=2, label=label)
    ax.axvline(0, color=".6", lw=.6)
    ax.set_yticks(y, [LABELS[m] for m in EMPIRICAL])
    ax.invert_yaxis()
    ax.set_xlabel("Mean accuracy − speed t₀ (ms)")
    ax.set_title("Dutilh: real data vs fitted-model null")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=2)
    finish(plt, fig, "dutilh_null")

    fig, ax = plt.subplots(figsize=(3.5, 4.2), layout="constrained")
    d = data[REAL].set_index("method").loc[EMPIRICAL]
    for metric, shift, color, marker, label in [("correct_quantile_mae_ms", -.14, "#35659b", "o", "Correct"),
                                               ("error_quantile_mae_ms", .14, "#c05424", "s", "Error")]:
        ax.plot(d[metric], y + shift, marker, color=color, ms=3.5, label=label)
    ax.set_yticks(y, [LABELS[m] for m in EMPIRICAL])
    ax.invert_yaxis()
    ax.set(xlabel="Mean absolute quantile error (ms)", title="Dutilh: descriptive RT fit quality", xlim=(0, None))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=2)
    finish(plt, fig, "fit_quality")


def numeric_claims(data):
    claims = []
    def c(value, source, column, selection="", fmt=".1f"):
        rendered = format(value, fmt) if isinstance(value, (int, float, np.number)) else str(value)
        claims.append({"claim": f"N{len(claims)+1:03d}", "rendered": rendered,
                       "value": value, "source_file": source, "column_or_definition": column,
                       "row_or_operation": selection})
        return rendered
    def fixed(value, column, fmt="g"):
        source = "ddm_project/benchmark.py" if column.startswith("prepare/split_method") else "ddm_project/dutilh.py"
        return c(value, source, column, "method definition", fmt)
    def b(study, n, method, column, delta=0, rate=.05, fmt=".1f"):
        return c(one(data[BENCH], study=study, n=n, method=method, delta_ms=delta, speed_rate=rate)[column],
                 BENCH, column, f"study={study}; n={n}; method={method}; delta_ms={delta}; speed_rate={rate}", fmt)
    def r(method, column, fmt=".1f"):
        return c(one(data[REAL], method=method)[column], REAL, column, f"method={method}", fmt)
    def z(method, column, fmt=".1f"):
        return c(one(data[NULL], method=method)[column], NULL, column, f"method={method}", fmt)
    cfg = data["manifest"]["config"]
    def conf(key, scale=1, index=None, fmt="g"):
        value = cfg[key] if index is None else cfg[key][index]
        return c(value*scale, DB, f"manifest.json.config.{key}" + (f"[{index}]" if index is not None else ""), fmt=fmt)
    def param(key, scale=1):
        return c(cfg["parameters"][key]*scale, DB, f"manifest.json.config.parameters.{key}", fmt="g")
    people = data[PEOPLE]
    trials = int((people.n_speed + people.n_accuracy).sum())
    estimates = data[EST]
    s = data[BENCH]
    main = s.loc[(s.study == "main") & (s.method == "em")]
    trimmed = s.loc[(s.study == "main") & (s.method == "mle_trim250")]
    matched = main.merge(trimmed, on=["study", "n", "speed_rate", "accuracy_rate", "delta_ms"], suffixes=("_em", "_trim"), validate="one_to_one")
    max_bias_gap = (matched.bias_t0_ms_em - matched.bias_t0_ms_trim).abs().max()
    assert np.array_equal(matched.detection_hits_em, matched.detection_hits_trim)
    p3 = one(people, participant=3)
    rho = spearmanr(people.speed_lt250, people.mle_minus_em_wide_ms)
    study_fits = [(key, method, fit) for key, method, fit in data["fits"] if data["datasets"][key]["study"] in ["calibration", "main", "straddle"]]
    free = [fit for _, method, fit in study_fits if method == "em_freev"]
    c(next(iter(data['datasets'].values()))['solver_settings']['dt']*1000, DB, 'datasets.json.solver_settings.dt * milliseconds', 'constant across datasets', 'g')
    c(next(iter(data['datasets'].values()))['solver_settings']['horizon'], DB, 'datasets.json.solver_settings.horizon', 'constant across datasets', 'g')
    fixed(200, 'prepare/split_method: trim cutoff')
    fixed(250, 'prepare/split_method: trim cutoff')
    conf('trial_counts', index=0)
    conf('trial_counts', index=1)
    conf('speed_rates', scale=100, index=0)
    conf('speed_rates', scale=100, index=1)
    conf('delta_t0_ms', index=0)
    conf('delta_t0_ms', index=1)
    param('drift')
    param('a_speed')
    param('a_accuracy')
    c(cfg['parameters']['a_accuracy']-cfg['parameters']['a_speed'], DB, 'manifest.json.config.parameters.a_accuracy - a_speed', fmt='.2f')
    param('t0_speed', 1000)
    conf('main_repetitions')
    conf('fast_window', scale=1000, index=0)
    conf('fast_window', scale=1000, index=1)
    conf('straddle_repetitions')
    conf('straddle_window', scale=1000, index=0)
    conf('straddle_window', scale=1000, index=1)
    conf('calibration_repetitions')
    c(95, 'ddm_project/benchmark_report.py', 'calibration_threshold: quantile probability', fmt='g')
    c(95, 'ddm_project/benchmark_report.py', 'proportion: Wilson confidence level', fmt='g')
    c(trials, PEOPLE, 'sum(n_speed + n_accuracy)', fmt=',d')
    c(len(people), PEOPLE, 'participant: unique count', fmt='d')
    fixed(150, 'SIM_WINDOW[0] * milliseconds')
    fixed(150, 'SIM_WINDOW[0] * milliseconds')
    fixed(250, 'SIM_WINDOW[1] * milliseconds')
    fixed(1, 'WIDE_WINDOW[0] * milliseconds')
    fixed(300, 'WIDE_WINDOW[1] * milliseconds')
    fixed(95, 'report: Student t confidence level')
    fixed(10, 'QUANTILES[0] * percent')
    fixed(30, 'QUANTILES[1] * percent')
    fixed(50, 'QUANTILES[2] * percent')
    fixed(70, 'QUANTILES[3] * percent')
    fixed(90, 'QUANTILES[4] * percent')
    fixed(10, 'MIN_QUANTILE_TRIALS')
    c(int(one(data[NULL], method='ez').simulations / len(people)), NULL, 'simulations / participants', 'method=ez', 'd')
    b('main',100,'mle','bias_t0_ms')
    b('main',400,'mle','bias_t0_ms')
    b('main',100,'mle','detection_rate',fmt='.0%')
    b('main',400,'mle','detection_rate',fmt='.0%')
    b('main',100,'mle','bias_a',fmt='.3f')
    b('main',400,'mle','bias_a',fmt='.3f')
    b('main',100,'em','bias_t0_ms')
    b('main',400,'em','bias_t0_ms')
    b('main',100,'em','detection_rate',fmt='.0%')
    b('main',400,'em','detection_rate',fmt='.0%')
    b('main',100,'em','bias_a',fmt='.3f')
    b('main',400,'em','bias_a',fmt='.3f')
    b('main',100,'em','detection_rate',delta=40,fmt='.0%')
    b('main',400,'em','detection_rate',delta=40,fmt='.0%')
    b('main',100,'ez','bias_t0_ms')
    b('main',400,'ez','bias_t0_ms')
    c(max_bias_gap, BENCH, 'max(abs(bias_t0_ms_em - bias_t0_ms_mle_trim250))', 'all main cells joined by n, rates, true contrast', '.3f')
    b('main',100,'mle_trim200','detection_rate',fmt='.0%')
    b('main',400,'mle_trim200','detection_rate',fmt='.0%')
    b('straddle',100,'mle_trim250','bias_t0_ms')
    b('straddle',400,'mle_trim250','bias_t0_ms')
    b('straddle',100,'mle_trim250','detection_rate',fmt='.0%')
    b('straddle',400,'mle_trim250','detection_rate',fmt='.0%')
    b('straddle',100,'em','bias_t0_ms')
    b('straddle',400,'em','bias_t0_ms')
    b('straddle',100,'em','detection_rate',fmt='.0%')
    b('straddle',400,'em','detection_rate',fmt='.0%')
    b('straddle',100,'em','detection_rate',delta=40,fmt='.0%')
    b('straddle',400,'em','detection_rate',delta=40,fmt='.0%')
    b('straddle',100,'ez_trim250','detection_rate',delta=40,fmt='.0%')
    b('straddle',400,'ez_trim250','detection_rate',delta=40,fmt='.0%')
    c(int(s.loc[(s.study=='straddle') & (s.method=='em'), 'failed'].sum()), BENCH, 'sum(failed)', 'study=straddle; method=em', 'd')
    c(int(s.loc[(s.study=='straddle') & (s.method=='em'), 'attempted'].sum()), BENCH, 'sum(attempted)', 'study=straddle; method=em', 'd')
    b('main',400,'mle','bias_t0_ms')
    b('main',400,'mle_freev','bias_t0_ms')
    b('main',400,'em','bias_t0_ms',fmt='.2f')
    b('main',400,'em_freev','bias_t0_ms',fmt='.2f')
    c(sum(f['success'] for f in free), DB, 'fits.json.success: sum', 'method=em_freev; studies calibration,main,straddle', 'd')
    c(len(free), DB, 'fits: count', 'method=em_freev; studies calibration,main,straddle', 'd')
    original = estimates[estimates.method.isin(EMPIRICAL)]  # the 10 methods the Dutilh-estimates paragraph covers
    c(len(original), EST, 'row count', 'method in EMPIRICAL', 'd')
    c(int(original.at_bound.sum()), EST, 'sum(at_bound)', 'method in EMPIRICAL', 'd')
    c(int((people.speed_lt250>0).sum()), PEOPLE, 'count(speed_lt250 > zero)', fmt='d')
    r('ez','delta_t0_mean_ms')
    r('mle','delta_t0_mean_ms')
    r('mle_trim250','delta_t0_mean_ms')
    r('em','delta_t0_mean_ms')
    r('em_wide','delta_t0_mean_ms')
    r('mle_freev','delta_t0_mean_ms')
    r('em_wide_freev','delta_t0_mean_ms')
    r('em_wide','delta_t0_ci_lower_ms')
    r('em_wide','delta_t0_ci_upper_ms')
    r('ez','delta_t0_ci_lower_ms')
    r('ez','delta_t0_ci_upper_ms')
    c(rho.statistic, PEOPLE, 'Spearman(speed_lt250, mle_minus_em_wide_ms)', fmt='.2f')
    c(rho.pvalue, PEOPLE, 'Spearman two-sided p-value', fmt='.4f')
    c(int(p3.participant), PEOPLE, 'participant', 'participant=3', 'd')
    c(int(p3.speed_lt250), PEOPLE, 'speed_lt250', 'participant=3', 'd')
    c(p3.delta_t0_ms_mle, PEOPLE, 'delta_t0_ms_mle', 'participant=3')
    c(p3.delta_t0_ms_em_wide, PEOPLE, 'delta_t0_ms_em_wide', 'participant=3')
    c(p3.delta_t0_ms_mle_trim250, PEOPLE, 'delta_t0_ms_mle_trim250', 'participant=3')
    r('ez','correct_quantile_mae_ms')
    r('mle','correct_quantile_mae_ms')
    r('em_wide','correct_quantile_mae_ms')
    r('em_wide_freev','correct_quantile_mae_ms')
    r('ez','error_quantile_mae_ms')
    r('em_wide','error_quantile_mae_ms')
    z('mle','null_delta_t0_mean_ms')
    z('mle_trim250','null_delta_t0_mean_ms')
    z('em_wide','null_delta_t0_mean_ms')
    z('em_wide_freev','null_delta_t0_mean_ms')
    z('em_wide','real_delta_t0_mean_ms')
    z('em_wide_freev','real_delta_t0_mean_ms')
    z('em_wide','real_minus_null_ms')
    z('em_wide_freev','real_minus_null_ms')
    c(int(data[NULL].failed.sum()), NULL, 'sum(failed)', fmt='d')
    c(int(data[NULL].simulations.sum()), NULL, 'sum(simulations)', fmt=',d')
    return claims


def self_check(data):
    # Small independent checks guard unit conversion, aggregation, and source selection.
    for method in EMPIRICAL:
        checks = data[CHECK].loc[data[CHECK].method == method]
        for prefix, column, scale in [("accuracy", "accuracy_mae", 1), ("correct_", "correct_quantile_mae_ms", 1000), ("error_", "error_quantile_mae_ms", 1000)]:
            rows = checks.loc[checks.statistic.str.startswith(prefix)]
            actual = (rows.observed - rows.predicted).abs().mean() * scale
            assert np.isclose(actual, one(data[REAL], method=method)[column], rtol=1e-9, atol=1e-10), (method, column)
    assert set(data[BENCH].study) == {"calibration", "main", "straddle"}
    for row in data[REAL].itertuples():
        values = data[EST].loc[(data[EST].method == row.method) & data[EST].success, "delta_t0_ms"]
        assert len(values) == row.successful and np.isclose(values.mean(), row.delta_t0_mean_ms)
    assert all(data["datasets"][key]["study"] in {"calibration", "main", "straddle"} for key, _, _ in data["fits"])


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output.resolve()
    for directory in [OUT / "figures", OUT / "tables"]:
        directory.mkdir(parents=True, exist_ok=True)
    data = inputs()
    self_check(data)
    make_tables(data)
    make_figures(data)
    claims = numeric_claims(data)
    table("numeric_claims", pd.DataFrame(claims))
    text = DRAFT.read_text(encoding="utf-8")
    missing = [claim for claim in claims if claim["rendered"] not in text]
    for claim in missing:
        print(f"Missing numeric claim {claim['claim']}: {claim['rendered']} "
              f"({claim['source_file']}; {claim['column_or_definition']}; {claim['row_or_operation']})")
    if missing:
        raise SystemExit(1)
    print(f"Verified all {len(claims)} source-backed claim values appear in REPORT_DRAFT.md; draft unchanged.")
    print("Verified empirical estimate means and all accuracy/correct/error quantile MAEs independently.")
    print("Wrote 4 figures (PNG + PDF), 3 analysis tables (CSV + Markdown), and numeric claim ledger.")
    print("SHA256 manifest (all report artifacts except this self-referential manifest):")
    lines = []
    for artifact in sorted(OUT.rglob("*")):
        if artifact.is_file() and artifact.name != "sha256.txt":
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            lines.append(f"{digest}  {artifact.relative_to(OUT).as_posix()}")
    (OUT / "tables" / "sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
