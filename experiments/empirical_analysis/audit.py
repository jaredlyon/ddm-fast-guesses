"""Replay historical likelihoods and verify the empirical checkpoints."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import ndtr

from ddm_project.adaptive_mixture import AdaptiveLikelihood, AdaptiveParameters
from ddm_project.ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings, _solve_decision, ddm_parameters
from ddm_project.mixture import MixtureLikelihood
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior, NESTED_TOLERANCE
from experiments.empirical_analysis.data import ROOT, checksum, load
from experiments.empirical_analysis.fit import configuration, jobpath
from ddm_project import dutilh
from experiments.adaptive_mixture.replicated.runner import log_density, read

HISTORICAL = ROOT / "archive/records/empirical_analysis/historical/fits/fits.jsonl"
AUDITS = ROOT / "generated/empirical_analysis/audits"


def historical_records():
    records = [json.loads(line) for line in HISTORICAL.read_text().splitlines()]
    keys = {(r["participant"], r["method"]) for r in records}
    expected = {(p, m) for p in range(1, 21) for m in dutilh.METHODS}
    if keys != expected or len(records) != len(keys):
        raise ValueError("Incomplete or duplicated historical fit records")
    return records


def legacy_parameters(estimates, condition=None):
    drift = estimates["drift"] if condition is None else estimates[f"drift_{condition}"]
    return DDMParameters(drift, *(estimates[name] for name in
                                     ("a_speed", "a_accuracy", "t0_speed", "t0_accuracy")))


def historical_audit(data):
    settings = SolverSettings()
    output = []
    rows_by_participant = dict(list(data.groupby("participant")))
    for record in historical_records():
        method, estimates = record["method"], record["estimates"]
        rows = rows_by_participant[record["participant"]]
        base, used, window = dutilh.prepare(method, rows)
        counts = used.condition.value_counts().to_dict()
        assert record["n_used"] == counts
        assert record["removed"] == {c: int((rows.condition == c).sum()) - counts[c] for c in CONDITIONS}
        assert record["window"] == (list(window) if window is not None else None)
        delta, loss_error, legacy_mass_error = None, None, None
        if estimates is not None:
            delta = 1000 * (estimates["t0_accuracy"] - estimates["t0_speed"])
            assert abs(delta - 1000 * estimates["delta_t0"]) < 1e-10
            if base == "ez":
                fresh = dutilh.fit_record("ez", used, window)["estimates"]
                loss_error = max(abs(fresh[name] - value) for name, value in estimates.items())
            if base in ("mle", "em"):
                params = legacy_parameters(estimates)
                ll = (DDMLikelihood(used, settings).log_likelihood(params) if window is None else
                      MixtureLikelihood(used, window, settings).log_likelihood(
                          params, [estimates[f"pi_{c}"] for c in CONDITIONS]))
                loss_error = abs(ll - record["log_likelihood"])
            if method in ("mix_wide", "mle_var", "mix_wide_var"):
                likelihood = dutilh.DirectMixtureLikelihood(used, window, settings)
                ll = likelihood.log_likelihood(estimates)
                loss_error = abs(ll - record["log_likelihood"])
                names, box = dutilh._direct_bounds(used, window, method != "mix_wide", settings)
                np.testing.assert_allclose(record["bounds"], box, atol=1e-12, rtol=0)
                values = np.array([estimates[name] for name in names])
                assert np.all(values >= box[:, 0] - 1e-12) and np.all(values <= box[:, 1] + 1e-12)
                if method in ("mle_var", "mix_wide_var"):
                    masses = []
                    for condition in CONDITIONS:
                        grid, pdf = dutilh.variable_decision_pdf(estimates[f"a_{condition}"],
                            estimates["drift"], estimates["sv"], settings)
                        ter, width = estimates[f"t0_{condition}"], estimates["st0"]
                        rt = np.arange(0., settings.horizon + ter + width + 2 * settings.dt, settings.dt)
                        conditional = dutilh.rt_density(grid, pdf, rt, ter, width)
                        assert np.isfinite(conditional).all() and np.all(conditional >= 0)
                        mass = trapezoid(conditional.sum(axis=0), rt)
                        rate = estimates.get(f"pi_{condition}", 0.)
                        masses.append((1 - rate) * mass + rate)
                    legacy_mass_error = max(abs(np.asarray(masses) - 1))
                    assert legacy_mass_error <= settings.mass_tolerance
            if base.endswith("_freev"):
                ll_error = []
                for c in CONDITIONS:
                    # Original estimates for both duplicated slots are archived.
                    original = record["condition_fits"][c]
                    duplicated = pd.concat([used.loc[used.condition == c].assign(condition=slot)
                                            for slot in CONDITIONS], ignore_index=True)
                    params = legacy_parameters(original["estimates"])
                    ll = (DDMLikelihood(duplicated, settings).log_likelihood(params) if window is None else
                          MixtureLikelihood(duplicated, window, settings).log_likelihood(
                              params, [original["estimates"][f"pi_{slot}"] for slot in CONDITIONS]))
                    ll_error.append(abs(ll - original["log_likelihood"]))
                loss_error = max(ll_error)
        if loss_error is not None:
            assert loss_error < 1e-6, (record["participant"], method, loss_error)
        output.append({"participant": record["participant"], "method": method, "n_used": len(used),
                       "replay_absolute_error": loss_error, "delta_t0_ms": delta,
                       "legacy_variability_joint_mass_error": legacy_mass_error})
    return pd.DataFrame(output)


def component_mass(params, condition, settings):
    drift = getattr(params, f"drift_{condition}", params.drift)
    solution, pdf = _solve_decision(getattr(params, f"a_{condition}"), drift, settings)
    return float(trapezoid(pdf.sum(axis=0), solution.t_domain))


def verify_fit(rows, method, config, path, settings, bounds, reference):
    record, _ = read(path)
    assert record["complete"]
    winner = record["winner"]
    if winner is None:
        assert record["selected"] == "failed"
        return {"fit": str(path), "selected": "failed"}
    values = winner["estimate"]
    use = rows.loc[rows.rt_s.ge(.25)] if method == "trim250" else rows
    logp = log_density(use, config, values, settings)
    assert np.isfinite(logp).all()
    error = float(abs(logp.sum() - winner["log_likelihood"]))
    assert error < 1e-6, (path, error)
    params = ddm_parameters([*values[:5], *values[(9 if config["method"] == "map" else 7):]])
    masses = [component_mass(params, c, settings) for c in CONDITIONS]
    assert max(abs(np.asarray(masses) - 1)) <= settings.mass_tolerance
    nested = record.get("nested_candidate")
    if nested is not None:
        assert abs(nested["log_likelihood"] - reference["log_likelihood"]) <= NESTED_TOLERANCE
        objective = "map_objective" if "map_objective" in nested else "log_likelihood"
        assert winner[objective] >= nested[objective] - NESTED_TOLERANCE
    if config["method"] in ("map", "uniform"):
        assert len(record["attempts"]) == 3
        posterior = np.asarray(winner["posterior"])
        assert len(posterior) == len(rows) and np.all((posterior >= 0) & (posterior <= 1 + 1e-14))
        if record["selected"] == "nested":
            assert np.array_equal(posterior, np.zeros_like(posterior)) and values[5:7] == [0., 0.]
    mixture_mass = masses
    if config["method"] == "map":
        mixture = AdaptiveLikelihood(rows, settings)
        prior = MixturePrior.from_config(config["prior"])
        model = MAPLikelihood(mixture, bounds, prior)
        candidate = AdaptiveParameters.from_vector(values)
        scores = model.evaluate(candidate)
        assert np.isclose(scores.log_prior, winner["log_prior"], atol=1e-8)
        assert np.isclose(scores.map_objective, winner["map_objective"], atol=1e-8)
        np.testing.assert_allclose(mixture.responsibilities(candidate)[1], posterior, atol=1e-12)
        # Tail-complete analytic integral of the lognormal; independently check its normalization.
        from scipy.integrate import quad
        shape = candidate.guess
        lo, hi = shape.mu + shape.sigma * np.array([-9., 9.])
        integral = 2 * quad(lambda z: float(np.exp(shape.log_joint_from_log_rt(z) + z)),
                            lo, hi, epsabs=1e-9)[0]
        assert abs(integral - (ndtr(9.) - ndtr(-9.))) < 1e-7
        mixture_mass = [(1 - pi) * mass + pi * integral for pi, mass in zip(candidate.rates, masses)]
        if not bounds.free_drift:
            equal = [*values, values[0]]
            free = log_density(rows, config, equal, settings)
            np.testing.assert_array_equal(logp, free)
    if config["method"] == "uniform":
        mixture = MixtureLikelihood(rows, config["window"], settings)
        np.testing.assert_allclose(mixture.guess_posterior(params, values[5:7]), posterior, atol=1e-12)
        mixture_mass = [(1 - pi) * mass + pi for pi, mass in zip(values[5:7], masses)]
    return {"fit": str(path), "selected": record["selected"],
            "absolute_ll_error": error, "joint_mass_speed": mixture_mass[0],
            "joint_mass_accuracy": mixture_mass[1], "success": winner["success"],
            "search_seconds": record["search_seconds"]}


def main():
    from dataclasses import replace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["historical", "preflight", "full", "cv"])
    args = parser.parse_args()
    AUDITS.mkdir(parents=True, exist_ok=True)
    data, manifest = load()
    design, settings, bounds, config = configuration()
    if args.phase == "historical":
        output = historical_audit(data)
        output.to_csv(AUDITS / "historical-replay.csv", index=False)
        print(f"Historical fits replayed: {len(output)}. Maximum absolute error: "
              f"{output.replay_absolute_error.max():.3g}. SHA-256: {checksum(HISTORICAL)}")
        return
    subset = "preflight_participants" if args.phase == "preflight" else "participants"
    folds = range(design["folds"]) if args.phase == "cv" else [None]
    drifts = [design["cv_drift"]] if args.phase == "cv" else design["drifts"]
    output = []
    historical = {(r["participant"], r["method"]): r for r in historical_records()}
    for participant in manifest[subset]:
        rows = data[data.participant == participant]
        for fold in folds:
            train = rows if fold is None else rows[rows.fold != fold]
            for drift in drifts:
                directory = jobpath(participant, drift, fold)
                reference_path = directory / "reference.json"
                reference, reference_hash = read(reference_path)
                if fold is not None:
                    reference_identity = json.loads(reference_path.read_text())["identity"]
                    assert reference_identity["train_ids"] == train.trial_id.tolist(), reference_path
                if args.phase == "preflight" and drift == "shared":
                    np.testing.assert_allclose(reference["log_likelihood"],
                                               historical[participant, "mle"]["log_likelihood"],
                                               atol=1e-6, rtol=0)
                    trim, _ = read(directory / "trim250.fit.json")
                    np.testing.assert_allclose(trim["winner"]["log_likelihood"],
                                               historical[participant, "mle_trim250"]["log_likelihood"],
                                               atol=1e-6, rtol=0)
                method_names = (design["full_methods"] if fold is None else
                                design["cv_primary"] + design["cv_extension"])
                for method in method_names:
                    fit_path = directory / f"{method}.fit.json"
                    detail = verify_fit(train, method, config[method], fit_path, settings,
                                        replace(bounds, free_drift=drift == "free"), reference)
                    if fold is not None:
                        record, fit_hash = read(fit_path, {
                            **reference_identity, "estimator": method, "config": config[method],
                            "reference": reference_hash,
                        })
                        test = rows[rows.fold == fold]
                        score, _ = read(directory / f"{method}.score.json",
                                        {"fit": fit_hash, "held_ids": test.trial_id.tolist()})
                        if record["winner"] is not None:
                            logp = log_density(test, config[method], record["winner"]["estimate"], settings)
                            np.testing.assert_array_equal(logp, np.asarray(score["log_density"], dtype=float))
                            assert score["zeros"] == np.isneginf(logp).sum() and score["n"] == len(test)
                        else:
                            assert score["log_density"] is None
                    output.append(detail)
    summary = pd.DataFrame(output)
    summary.to_csv(AUDITS / f"{args.phase}-numerical.csv", index=False)
    print(f"Verified {len(summary)} fits for {args.phase}.")


if __name__ == "__main__":
    main()
