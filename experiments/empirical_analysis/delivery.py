"""Check final tables, cross-validation coverage, and shareable figure artifacts."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from experiments.empirical_analysis.data import ROOT, load
from experiments.empirical_analysis.fit import configuration
from experiments.empirical_analysis.report import ADAPTIVE, RESULTS


def csv(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def check_cv(design, manifest, data):
    folds = csv("cv-folds")
    expected = set(design["cv_primary"] + design["cv_extension"])
    assert expected.issubset(folds.method)
    trial = csv("cv-trial-scores")
    participants = csv("cv-participants")
    totals = csv("cv-summary").set_index("method")
    assert not folds.duplicated(["participant", "fold", "method"]).any()
    assert not trial.duplicated(["trial_id", "method"]).any()
    for name, by_model in trial.groupby("method"):
        selected = folds[folds.method.eq(name)]
        assert len(by_model) == manifest["selected_rows"], name
        count = totals.loc[name]
        assert count.n_heldout_trials == len(by_model)
        assert count.n_finite_participants == np.isfinite(
            participants.loc[participants.method.eq(name), "score"]).sum()
        assert len(selected) == design["folds"] * len(manifest["participants"]), name
        merged = by_model.merge(data[["trial_id", "fold"]], on="trial_id", validate="one_to_one",
                                suffixes=("_observed", "_frozen"))
        assert np.array_equal(merged.fold_observed, merged.fold_frozen + 1)
        for (participant, fold), values in by_model.groupby(["participant", "fold"]):
            record = selected[selected.participant.eq(participant) & selected.fold.eq(fold)].iloc[0]
            if record.status == "failed_fit":
                assert values.log_density.isna().all()
                continue
            assert values.log_density.notna().all()
            assert record.zeros == np.isneginf(values.log_density).sum()
            np.testing.assert_allclose(record.score, values.log_density.sum(), rtol=0, atol=1e-8)
        for participant, values in selected.groupby("participant"):
            record = participants[participants.participant.eq(participant) & participants.method.eq(name)].iloc[0]
            assert len(values) == design["folds"]
            assert record.n == values.n.sum()
            if values.status.ne("failed_fit").all():
                np.testing.assert_allclose(record.score, values.score.sum(), rtol=0, atol=1e-8)
    return {"methods": sorted(trial.method.unique()), "fold_records": len(folds),
            "heldout_trial_scores": len(trial)}


def check_cognitive(design, manifest):
    estimates = csv("participants")
    grid = estimates[estimates.origin.eq("new") & estimates.drift.isin(design["drifts"])]
    expected = len(manifest["participants"]) * len(design["full_methods"]) * len(design["drifts"])
    assert len(grid) == expected
    assert not grid.duplicated(["participant", "method", "drift"]).any()
    resolved = grid.dropna(subset=["delta_t0_ms"])
    np.testing.assert_allclose(resolved.delta_t0_ms, 1000 * (resolved.t0_accuracy - resolved.t0_speed),
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(resolved.delta_a, resolved.a_accuracy - resolved.a_speed, atol=1e-10, rtol=0)
    posterior = csv("trial-posteriors")
    assert not posterior.duplicated(["trial_id", "method", "drift"]).any()
    assert posterior.posterior.between(0, 1 + 1e-14).all()
    mixture_names = {"fixed_narrow", "fixed_broad", *ADAPTIVE}
    observed = resolved[resolved.method.isin(mixture_names)].n_used.sum() + manifest["selected_rows"]
    assert len(posterior) == observed
    historical = csv("historical-participants")
    assert len(historical) == 260
    assert len(csv("adaptive-near-optimal")) == len(resolved[resolved.method.isin(ADAPTIVE)])
    return {"full_matched_fits": len(grid), "historical_fits": len(historical),
            "ez_fits": int(estimates.method.eq("ez").sum()), "trial_posteriors": len(posterior),
            "full_fit_failures": len(grid) - len(resolved)}


def main():
    data, manifest = load()
    design, _, _, _ = configuration()
    summary = {"cognitive": check_cognitive(design, manifest), "prediction": check_cv(design, manifest, data)}
    figures = sorted((RESULTS / "figures").glob("figure-*"))
    assert len(figures) == 10
    for figure in figures:
        contents = figure.read_bytes()
        assert contents.startswith(b"%PDF" if figure.suffix == ".pdf" else b"\x89PNG")
        assert len(contents) > 10000
    summary["figures"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in figures}
    evidence = ROOT / "generated/empirical_analysis/audits/delivery-verification.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
