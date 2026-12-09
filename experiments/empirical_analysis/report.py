"""Export full-data estimates, paired participant uncertainty, and exact CV summaries."""
import argparse
import os
from pathlib import Path
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import spearmanr

from ddm_project.adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters
from ddm_project.ddm import CONDITIONS
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior
from ddm_project.mixture import MixtureLikelihood, _support_bounds
from experiments.empirical_analysis.audit import historical_records
from experiments.empirical_analysis.data import ROOT, load
from experiments.empirical_analysis.fit import configuration, jobpath
from ddm_project import dutilh
from experiments.adaptive_mixture.replicated.runner import read

RESULTS = Path(os.environ.get("DDM_EMPIRICAL_RESULTS", ROOT / "generated/empirical_analysis/results")).resolve()
ADAPTIVE = ["adaptive_flat", "beta_1_9", "combined_9"]
MAIN = ["ordinary", "trim250", "fixed_narrow", "fixed_broad", *ADAPTIVE]
LABEL = {
    "ez": "EZ", "ordinary": "Ordinary MLE", "trim250": "250 ms trim",
    "fixed_narrow": "Uniform 150–250 ms", "fixed_broad": "Uniform 1–300 ms",
    "adaptive_flat": "Adaptive MLE", "beta_1_9": "Rate MAP", "combined_9": "Combined MAP",
    "mix_wide_var": "Across-trial variability",
}
TRIAL_KEYS = ["trial_id", "participant", "condition", "rt_s", "choice"]
QUANTILES = [.05, .25, .50, .75, .95]


def resampling(values, seed, draws, statistic=np.mean):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(values), size=(draws, len(values)))
    return tuple(np.quantile(statistic(values[indices], axis=1), [.025, .975]))


def summaries(values, design):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    resample = (design["bootstrap_seed"], design["bootstrap_replicates"])
    mean_lo, mean_hi = resampling(x, *resample)
    median_lo, median_hi = resampling(x, *resample, statistic=np.median)
    return {
        "n": len(x), "mean": x.mean() if len(x) else np.nan,
        "median": np.median(x) if len(x) else np.nan,
        "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
        "positive_n": (x > 0).sum(), "positive_prop": (x > 0).mean() if len(x) else np.nan,
        "mean_lo": mean_lo, "mean_hi": mean_hi, "median_lo": median_lo, "median_hi": median_hi,
    }


def estimate_fields(values, method, drift):
    base = dict(zip(["drift_speed", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy",
                     "pi_speed", "pi_accuracy"], values[:7]))
    base["drift_accuracy"] = values[-1] if drift == "free" else values[0]
    base["delta_drift"] = base["drift_accuracy"] - base["drift_speed"]
    base["delta_t0_ms"] = 1000 * (base["t0_accuracy"] - base["t0_speed"])
    base["delta_a"] = base["a_accuracy"] - base["a_speed"]
    if method in ADAPTIVE:
        base.update(mu=values[7], sigma=values[8], shape_identified=any(values[5:7]))
        for q, seconds in zip(QUANTILES, np.exp(values[7] + values[8] * ndtri(QUANTILES))):
            base[f"contaminant_q{int(100*q):02}_s"] = seconds if base["shape_identified"] else np.nan
    return base


def bound_hits(values, method, record, reference, rows, settings, bounds, config):
    names = ["drift_speed", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy"]
    if method in ADAPTIVE:
        names += ["pi_speed", "pi_accuracy", "mu", "sigma"]
        box = bounds.array()
    elif config["method"] == "uniform":
        names += ["pi_speed", "pi_accuracy"]
        model = MixtureLikelihood(rows, config["window"], settings)
        cognitive = _support_bounds(model.ddm, np.array(bounds.ddm), ~model.in_window)
        box = np.vstack((cognitive, bounds.rates, *([cognitive[0:1]] if bounds.free_drift else [])))
    else:
        # Rate placeholders are present in the serialized baseline estimate.
        values = [*values[:5], *values[7:]]
        source = reference if method == "ordinary" else record["winner"]
        box = source["effective_bounds"]
    if bounds.free_drift:
        names += ["drift_accuracy"]
    return "; ".join(f"{name}:{side}" for name, value, limits in zip(names, values, box)
                     for side, limit in zip(("lo", "hi"), limits)
                     if np.isclose(value, limit, atol=1e-6, rtol=0))


def compress_posterior(source, keys, values):
    return source[TRIAL_KEYS].assign(**keys, posterior=values)


def candidate_diagnostics(rows, keys, method, record, settings, bounds, prior_config):
    winner = record["winner"]
    if winner is None:
        return [], {}
    candidates = [(f"start_{i + 1}", attempt) for i, attempt in enumerate(record["attempts"])]
    if record["nested_candidate"] is not None:
        candidates.append(("nested", record["nested_candidate"]))
    model = MAPLikelihood(AdaptiveLikelihood(rows, settings), bounds, MixturePrior.from_config(prior_config))
    for role in ("winner", "adaptive_incumbent"):
        candidate = record[role]
        if not candidate or (role == "adaptive_incumbent" and record["selected"] != "nested"):
            continue
        probe = candidate["coordinate_probe"]
        values = probe["estimate"]
        estimate = AdaptiveParameters.from_vector(values)
        score = model.evaluate(estimate)
        if probe["gain"] == 0.:
            continue
        candidates.append((f"{role}_probe", {
            "estimate": values, "map_objective": score.map_objective,
            "log_likelihood": score.log_likelihood,
            "log_prior": score.log_prior,
            "posterior": model.model.responsibilities(estimate)[1],
        }))
    output = []
    window = []
    names = ["v_speed", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy",
             "pi_speed", "pi_accuracy", "mu", "sigma", "v_accuracy"]
    for label, candidate in candidates:
        obj = candidate["map_objective"]
        near = obj is not None and winner["map_objective"] - obj <= 1.0000001
        active = "; ".join(f"{name}:{side}" for name, value, limits
                           in zip(names, candidate["estimate"], bounds.array())
                           for side, limit in zip(("lo", "hi"), limits)
                           if np.isclose(value, limit, atol=1e-6, rtol=0))
        detail = {**keys, "candidate": label, "is_within_one_of_selected": near,
                  "objective_gap": None if obj is None else winner["map_objective"] - obj,
                  "log_likelihood": candidate["log_likelihood"], "log_prior": candidate["log_prior"],
                  "map_objective": obj, "active_bounds": active,
                  **estimate_fields(candidate["estimate"], method, keys["drift"])}
        output.append(detail)
        if near:
            window.append((detail, candidate["posterior"]))
    spans = {}
    for name in ("delta_t0_ms", "delta_a", "pi_speed", "pi_accuracy"):
        values = [detail[name] for detail, _ in window]
        spans.update({f"{name}_min": min(values), f"{name}_max": max(values),
                      f"{name}_range": np.ptp(values)})
    spans.update({"near_n": len(window),
                  "max_trial_posterior_range": np.ptp([p for _, p in window], axis=0).max(),
                  "multistart_near_n": record["near_optimal"]["count"],
                  "multistart_t0_range_ms": record["near_optimal"]["delta_t0_range_ms"],
                  "multistart_delta_a_range": record["near_optimal"]["delta_a_range"],
                  "multistart_pi_speed_range": record["near_optimal"]["parameter_ranges"]["pi_speed"],
                  "multistart_pi_accuracy_range": record["near_optimal"]["parameter_ranges"]["pi_accuracy"],
                  "multistart_max_trial_posterior_range": record["near_optimal"]["max_trial_posterior_range"],
                  "probe_gain": winner["coordinate_probe"]["gain"],
                  "active_boxes": " | ".join(sorted({detail["active_bounds"] or "interior"
                                                     for detail, _ in window}))})
    return output, spans


def legacy_tables(data, settings):
    estimates, posteriors = [], []
    for r in historical_records():
        est = r["estimates"]
        if est is None:
            continue
        method, p = r["method"], r["participant"]
        base = {"participant": p, "method": method,
                "origin": "archived_replayed", "status": str(r["status"]), "success": r["success"],
                "n_used": sum(r["n_used"].values()), "seconds": r["seconds"],
                "log_likelihood": r.get("log_likelihood"), **est, "drift": "legacy"}
        base.update(delta_t0_ms=1000 * est["delta_t0"],
                    drift_speed=est.get("drift_speed", est.get("drift")),
                    drift_accuracy=est.get("drift_accuracy", est.get("drift")))
        base["delta_drift"] = base["drift_accuracy"] - base["drift_speed"]
        estimates.append(base)
        if method != "mix_wide_var":
            continue
        rows = data.loc[data.participant == p]
        values = np.zeros(len(rows))
        for c in CONDITIONS:
            chosen = rows.condition.eq(c).to_numpy()
            group = rows.loc[chosen]
            grid, pdf = dutilh.variable_decision_pdf(est[f"a_{c}"], est["drift"], est["sv"], settings)
            density = dutilh.rt_density(grid, pdf, group.rt_s.to_numpy(), est[f"t0_{c}"], est["st0"])
            ordinary = (1 - est[f"pi_{c}"]) * density[1 - group.choice, np.arange(len(group))]
            low, high = r["window"]
            component = est[f"pi_{c}"] * group.rt_s.between(low, high).to_numpy() / (2 * (high - low))
            values[chosen] = component / (ordinary + component)
        posteriors.append(compress_posterior(rows, {"method": method, "drift": "legacy"}, values))
    return pd.DataFrame(estimates), posteriors


def full_tables(data, manifest, design, settings, params_bounds, config, partial):
    from dataclasses import replace

    records, posterior_tables, candidates, ranges = [], [], [], []
    for p in manifest["participants"]:
        rows = data.loc[data.participant == p].reset_index(drop=True)
        for drift in design["drifts"]:
            directory = jobpath(p, drift, None)
            ez_path = directory / "ez.fit.json"
            if drift == "shared" and ez_path.exists():
                ez, _ = read(ez_path)
                estimate = [ez[c][name] for c in CONDITIONS for name in ("drift", "separation", "t0")]
                if ez["success"]:
                    v_s, a_s, t_s, v_a, a_a, t_a = estimate
                    fields = estimate_fields([v_s, a_s, a_a, t_s, t_a, 0., 0., v_a], "ez", "free")
                else:
                    fields = {}
                records.append({"participant": p, "method": "ez", "drift": "native",
                                "origin": "new", "success": ez["success"], "n_used": len(rows), **fields})
            bounds = replace(params_bounds, free_drift=drift == "free")
            for method in MAIN:
                keys = {"participant": p, "method": method, "drift": drift}
                path = directory / f"{method}.fit.json"
                if partial and not path.exists():
                    continue
                r, sha = read(path)
                if partial and not r["complete"]:
                    continue
                assert r["complete"]
                winner = r["winner"]
                reference, _ = read(directory / "reference.json")
                n_used = len(rows.loc[rows.rt_s.ge(.25)]) if method == "trim250" else len(rows)
                detail = {**keys, "origin": "new", "selected": r["selected"], "n_used": n_used,
                          "checkpoint": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "checkpoint_sha256": sha,
                          "n_starts": len(r["attempts"]),
                          "seconds": (reference["seconds"] if method == "ordinary" else
                                      r["initialization_seconds"] + r["search_seconds"] +
                                      r.get("probe_seconds", 0)),
                          "objective_evaluations": (reference["evaluations"] if method == "ordinary" else
                                                    r["likelihood_evaluations"]),
                          "probe_evaluations": r.get("probe_evaluations", 0)}
                if winner is None:
                    records.append({**detail, "success": False, "status": "no finite candidate"})
                    continue
                values = winner["estimate"]
                detail["active_bounds"] = bound_hits(values, method, r, reference, rows, settings,
                                                    bounds, config[method])
                records.append({**detail, **{key: winner.get(key) for key in
                                             ("log_likelihood", "log_prior", "map_objective", "success", "status")},
                                **estimate_fields(values, method, drift)})
                if method in ["fixed_narrow", "fixed_broad", *ADAPTIVE]:
                    posterior_tables.append(compress_posterior(rows, {"method": method, "drift": drift},
                                                                 winner["posterior"]))
                if method in ADAPTIVE:
                    detail, span = candidate_diagnostics(rows, keys, method, r, settings, bounds,
                                                         config[method]["prior"])
                    candidates.extend(detail)
                    ranges.append({**keys, **span})
    return pd.DataFrame(records), posterior_tables, pd.DataFrame(candidates), pd.DataFrame(ranges)


def cognitive_tables(estimates, design):
    metrics = ["delta_t0_ms", "delta_a", "delta_drift"]
    frame = estimates.assign(estimator=estimates.method + "/" + estimates.drift)
    group, paired = [], []
    for metric in metrics:
        wide = frame.pivot(index="participant", columns="estimator", values=metric)
        for name in wide:
            group.append({"estimator": name, "metric": metric, **summaries(wide[name], design)})
        for a, b in combinations(wide.columns, 2):
            method_a, drift_a = a.split("/")
            method_b, drift_b = b.split("/")
            ez_free_pair = "ez" in (method_a, method_b) and {drift_a, drift_b} == {"native", "free"}
            if drift_a != drift_b and method_a != method_b and not ez_free_pair:
                continue
            paired.append({"a": a, "b": b, "metric": metric, **summaries(wide[a] - wide[b], design)})
        if "mix_wide_var/legacy" in wide:
            historical = "mix_wide_var/legacy"
            for name in wide:
                if name.endswith(("/shared", "/free")):
                    paired.append({"a": name, "b": historical, "metric": metric,
                                   **summaries(wide[name] - wide[historical], design)})
    return pd.DataFrame(group), pd.DataFrame(paired)


def posterior_summary(posterior, estimates, design):
    keys = ["participant", "method", "drift", "condition"]
    p = posterior.assign(hard=posterior.posterior.gt(.5))
    p["hard_correct"] = p.hard & p.choice.eq(1)
    p["hard_error"] = p.hard & p.choice.eq(0)
    p["rt_bin_ms"] = pd.cut(p.rt_s * 1000, bins=[0, 150, 200, 250, 300, 400, 600, 1000, np.inf],
                            right=False)
    groups = p.groupby(keys)
    summary = groups.agg(n=("posterior", "size"), mean_posterior=("posterior", "mean"),
                         high_n=("hard", "sum"), high_correct=("hard_correct", "sum"),
                         high_error=("hard_error", "sum")).reset_index()
    med = groups.rt_s.median().rename("empirical_rt_median_s").reset_index()
    summary = summary.merge(med, on=keys)
    condition = []
    for c in CONDITIONS:
        fields = ["participant", "method", "drift", f"pi_{c}", f"t0_{c}", "selected", "mu", "sigma",
                  *[f"contaminant_q{int(100*q):02}_s" for q in QUANTILES]]
        subset = estimates.reindex(columns=fields).rename(columns={f"pi_{c}": "mixture_weight",
                                                                   f"t0_{c}": "ddm_t0_s"})
        condition.append(subset.assign(condition=c))
    summary = summary.merge(pd.concat(condition), on=keys, how="left", validate="one_to_one")
    summary["late_vs_condition_median"] = np.where(summary.contaminant_q50_s.notna(),
        (summary.contaminant_q50_s >= summary.empirical_rt_median_s).astype(float), np.nan)
    summary["sigma_at_floor"] = np.where(summary.contaminant_q50_s.notna(),
        np.isclose(summary.sigma, .08, atol=1e-6, rtol=0).astype(float), np.nan)
    bins = p.groupby([*keys, "choice", "rt_bin_ms"], observed=True).agg(
        n=("posterior", "size"), mean_posterior=("posterior", "mean"),
        median_posterior=("posterior", "median"), high_n=("hard", "sum")).reset_index()
    paired = []
    pivot = p[p.method.isin(ADAPTIVE)].pivot(index=["participant", "drift", "condition", "trial_id"],
                                            columns="method", values="posterior")
    for method in ADAPTIVE[1:]:
        if method not in pivot or ADAPTIVE[0] not in pivot:
            continue
        values = pivot[[ADAPTIVE[0], method]].dropna()
        diff = values[method] - values[ADAPTIVE[0]]
        allocation = values[ADAPTIVE[0]].gt(.5)
        compare = values[method].gt(.5)
        change = pd.DataFrame({"diff": diff, "abs_diff": abs(diff), "lost_high": allocation & ~compare,
                               "gained_high": ~allocation & compare})
        pair = change.groupby(level=[0, 1, 2]).agg(
            mean_change=("diff", "mean"), max_absolute_change=("abs_diff", "max"),
            lost_high=("lost_high", "sum"), gained_high=("gained_high", "sum")).reset_index()
        paired.append(pair.assign(method=method))
    return summary, bins, pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()


def early_associations(data, estimates, design):
    early = data[data.condition.eq("speed")].assign(early=lambda x: x.rt_s.lt(design["early_threshold_s"]))
    early = early.groupby("participant").early.mean()
    output = []
    for drift in design["drifts"]:
        wide = estimates[estimates.drift.eq(drift)].pivot(
            index="participant", columns="method", values="delta_t0_ms").join(early)
        for method in ["fixed_broad", *ADAPTIVE]:
            if method not in wide or "ordinary" not in wide:
                continue
            x = wide[[method, "ordinary", "early"]].dropna()
            change = x[method] - x.ordinary
            if len(x) < 3 or x.early.nunique() < 2 or change.nunique() < 2:
                continue
            rho = spearmanr(x.early, change).statistic
            output.append({"method": method, "drift": drift, "n": len(x), "spearman_rho": rho,
                           "rt_threshold_s": design["early_threshold_s"]})
    return pd.DataFrame(output)


def add_legacy_main(new, historical):
    return pd.concat([new, historical[historical.method.eq("mix_wide_var")]],
                     ignore_index=True, sort=False)


def cross_prior_objectives(participant, drift, fold, bounds, config):
    """Evaluate selected candidates under each target prior on identical training rows."""
    directory = jobpath(participant, drift, fold)
    fits = {}
    for method in ADAPTIVE:
        path = directory / f"{method}.fit.json"
        if path.exists():
            record, _ = read(path)
            if record["complete"] and record["winner"] is not None:
                fits[method] = record["winner"]
    output = []
    for target, selected in fits.items():
        prior = MixturePrior.from_config(config[target]["prior"])
        for candidate, fit in fits.items():
            if candidate == target:
                continue
            estimate = AdaptiveParameters.from_vector(fit["estimate"])
            objective = fit["log_likelihood"] + prior.log_prior(estimate, bounds)
            output.append({"participant": participant, "drift": drift,
                           "fold": None if fold is None else fold + 1,
                           "target_prior": target, "source_candidate": candidate,
                           "selected_objective": selected["map_objective"],
                           "candidate_objective_under_target_prior": objective,
                           "difference_from_target_selection": objective - selected["map_objective"]})
    return output


def full_report(data, manifest, design, settings, bounds, config, partial):
    new, posteriors, candidates, ranges = full_tables(data, manifest, design, settings, bounds, config, partial)
    historical, historical_posteriors = legacy_tables(data, settings)
    estimates = add_legacy_main(new, historical)
    group, paired = cognitive_tables(estimates, design)
    posterior = pd.concat(posteriors + historical_posteriors, ignore_index=True)
    latent, bins, allocations = posterior_summary(posterior, estimates, design)
    associations = early_associations(data, estimates, design)
    scores = new[new.drift.isin(design["drifts"])].copy()
    scores["objective"] = scores.map_objective.fillna(scores.log_likelihood)
    objectives = scores.pivot(index=["participant", "method"], columns="drift", values="objective")
    objectives["free_minus_shared"] = objectives["free"] - objectives["shared"]
    objectives["free_below_embedded_shared"] = objectives.free_minus_shared.lt(-1e-7)
    numeric = scores.assign(failed=scores.selected.eq("failed"), nested=scores.selected.eq("nested"),
                            retained_nonconverged=scores.success.eq(False) & scores.objective.notna(),
                            any_bound=scores.active_bounds.fillna("").ne(""))
    numeric_summary = numeric.groupby(["method", "drift"]).agg(
        n=("participant", "size"), failed=("failed", "sum"), nested=("nested", "sum"),
        finite_nonconverged=("retained_nonconverged", "sum"), any_bound=("any_bound", "sum"),
        total_worker_seconds=("seconds", "sum"), median_worker_seconds=("seconds", "median"),
        objective_evaluations=("objective_evaluations", "sum"),
        probe_evaluations=("probe_evaluations", "sum")).reset_index()
    cross_prior = [row for participant in manifest["participants"] for drift in design["drifts"]
                   for row in cross_prior_objectives(participant, drift, None, bounds, config)]
    tables = {"participants": estimates, "historical-participants": historical, "cognitive-group": group,
              "cognitive-paired": paired, "posterior-by-condition": latent, "posterior-rt-bins": bins,
              "posterior-paired": allocations, "trial-posteriors": posterior,
              "adaptive-candidates": candidates, "adaptive-near-optimal": ranges,
              "early-associations": associations, "numerical-summary": numeric_summary,
              "drift-objectives": objectives.reset_index(),
              "adaptive-cross-prior-objectives": pd.DataFrame(cross_prior)}
    for title, table in tables.items():
        table.to_csv(RESULTS / f"{title}.csv", index=False)


def cv_report(data, manifest, design, partial):
    methods = design["cv_primary"] + design["cv_extension"]
    for name in design["cv_optional"]:
        all_scores = all(
            (jobpath(participant, design["cv_drift"], fold) / f"{name}.score.json").exists()
            for participant in manifest["participants"] for fold in range(design["folds"])
        )
        if all_scores:
            methods.append(name)
    _, _, bounds, config = configuration()
    cross_prior = [row for participant in manifest["participants"] for fold in range(design["folds"])
                   for row in cross_prior_objectives(participant, design["cv_drift"], fold, bounds, config)]
    fold_records, predictive = [], []
    for p in manifest["participants"]:
        for fold in range(design["folds"]):
            held = data.loc[data.participant.eq(p) & data.fold.eq(fold)]
            directory = jobpath(p, design["cv_drift"], fold)
            for name in methods:
                path = directory / f"{name}.score.json"
                if not path.exists():
                    if partial or name in design["cv_optional"]:
                        continue
                    raise FileNotFoundError(path)
                result, _ = read(path)
                identity = json.loads(path.read_text())["identity"]
                assert identity["held_ids"] == held.trial_id.tolist()
                fit, _ = read(directory / f"{name}.fit.json")
                score = np.nan if result["score"] is None else float(result["score"])
                scores = result["log_density"]
                trial = np.full(len(held), np.nan) if scores is None else np.asarray(scores, dtype=float)
                fold_records.append({"participant": p, "fold": fold + 1, "method": name, "n": len(held),
                                     "fit_selected": fit["selected"], "score": score,
                                     "mean_log_score": score / len(held) if np.isfinite(score) else np.nan,
                                     "zeros": result["zeros"], "finite_n": np.isfinite(trial).sum(),
                                     "status": ("failed_fit" if scores is None else
                                                "zero_density" if result["zeros"] else "finite")})
                predictive.append(held[TRIAL_KEYS].assign(fold=fold + 1, method=name, log_density=trial))
    folds = pd.DataFrame(fold_records)
    if folds.empty:
        return
    observations = pd.concat(predictive, ignore_index=True)
    wide_folds = folds.pivot(index=["participant", "fold"], columns="method", values="score")
    participant = []
    for (p, name), f in folds.groupby(["participant", "method"]):
        unresolved = f.status.eq("failed_fit").sum()
        negative = f.status.eq("zero_density").sum()
        score = np.nan if unresolved or len(f) != design["folds"] else f.score.sum()
        participant.append({"participant": p, "method": name, "folds": len(f), "n": f.n.sum(),
                            "score": score, "mean_log_score": score / f.n.sum() if np.isfinite(score) else np.nan,
                            "zeros": f.zeros.sum(min_count=1), "negative_infinity_folds": negative,
                            "failed_folds": unresolved})
    participant = pd.DataFrame(participant)
    summary = []
    for name, x in participant.groupby("method"):
        f = folds[folds.method.eq(name)]
        finite_summary = summaries(x.mean_log_score, design)
        n_finite = finite_summary.pop("n")
        summary.append({"method": name, "participants": len(x), "folds": len(f),
                        "n_heldout_trials": x.n.sum(), "n_finite_participants": n_finite,
                        "neg_inf_folds": f.status.eq("zero_density").sum(),
                        "neg_inf_participants": np.isneginf(x.score).sum(),
                        "participants_with_any_zero_fold": x.negative_infinity_folds.gt(0).sum(),
                        "failed_folds": f.status.eq("failed_fit").sum(),
                        "unresolved_participants": x.score.isna().sum(), "zeros": f.zeros.sum(min_count=1),
                        "total_score": x.score.sum() if x.score.notna().all() else np.nan,
                        **finite_summary})
    scores = participant.pivot(index="participant", columns="method", values="score")
    wide_trials = observations.pivot(index=["participant", "fold", "trial_id"],
                                     columns="method", values="log_density")
    paired, by_p, by_f = [], [], []
    for a, b in combinations(scores, 2):
        xa, xb = scores[a], scores[b]
        both = xa.notna() & xb.notna()
        joint_finite = np.isfinite(xa) & np.isfinite(xb)
        common_trials = wide_trials[np.isfinite(wide_trials[a]) & np.isfinite(wide_trials[b])]
        diff = common_trials[a] - common_trials[b]
        by_participant = diff.groupby(level=0).agg(["mean", "sum", "size"])
        by_p.append(by_participant.reset_index().assign(a=a, b=b))
        two_finite_folds = wide_folds[np.isfinite(wide_folds[a]) & np.isfinite(wide_folds[b])]
        fold_diff = two_finite_folds[a] - two_finite_folds[b]
        by_f.append(fold_diff.rename("joint_log_score_difference").reset_index().assign(a=a, b=b))
        paired.append({"a": a, "b": b, "a_wins_exact": (xa[both] > xb[both]).sum(),
                       "b_wins_exact": (xa[both] < xb[both]).sum(),
                       "exact_ties_finite": (xa[joint_finite] == xb[joint_finite]).sum(),
                       "exact_ties_negative_infinity": (np.isneginf(xa) & np.isneginf(xb)).sum(),
                       "unresolved_pairs": (~both).sum(), "common_finite_trials": len(diff),
                       "common_finite_folds": len(fold_diff),
                       "trial_weighted_mean_difference": diff.mean(),
                       **{f"both_finite_participant_{k}": v for k, v in
                          summaries(xa[joint_finite] - xb[joint_finite], design).items()},
                       **{f"common_trial_{k}": v for k, v in
                          summaries(by_participant["mean"], design).items()}})
    for title, table in {
        "cv-folds": folds, "cv-participants": participant, "cv-summary": pd.DataFrame(summary),
        "cv-paired": pd.DataFrame(paired), "cv-trial-scores": observations,
        "cv-common-finite-by-participant": pd.concat(by_p, ignore_index=True) if by_p else pd.DataFrame(),
        "cv-common-finite-folds": pd.concat(by_f, ignore_index=True) if by_f else pd.DataFrame(),
        "cv-cross-prior-objectives": pd.DataFrame(cross_prior),
    }.items():
        table.to_csv(RESULTS / f"{title}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["full", "cv", "all"])
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    data, manifest = load()
    design, settings, bounds, config = configuration()
    if args.phase in ("full", "all"):
        full_report(data, manifest, design, settings, bounds, config, args.partial)
    if args.phase in ("cv", "all"):
        cv_report(data, manifest, design, args.partial)


if __name__ == "__main__":
    main()
