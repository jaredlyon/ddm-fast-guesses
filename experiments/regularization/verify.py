"""Independently verify stored likelihoods, identities, and paired allocations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, AdaptiveParameters
from ddm_project.adaptive_pilot import COMMON_WINDOW
from ddm_project.adaptive_simulation import GuessGenerator, generate
from ddm_project.adaptive_study import dataset, digest
from ddm_project.ddm import CONDITIONS, DDMLikelihood, DDMParameters, SolverSettings
from ddm_project.mixture import MixtureLikelihood
from ddm_project.mle import PARAMETER_NAMES
from ddm_project.regularized_mixture import MAPLikelihood, MixturePrior
from ddm_project.regularized_study import NAMES, input_artifact
from tools.evidence import checksum


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results/adaptive_mixture/pilot"
CHECKPOINTS = ROOT / "archive/records/regularization"
REUSE = ROOT / "archive/records/optimization/pilot"


def same_number(actual, stored, tolerance=1e-7):
    if stored is None:
        assert not np.isfinite(actual), actual
    else:
        assert abs(actual - stored) <= tolerance, (actual, stored)


def verify_folder(folders, expected_datasets, expected_methods, store):
    verified_source = set()
    paired = {}
    holdouts = {}
    counts = Counter()
    for path in sorted(path for folder in folders for path in Path(folder).glob("*/*.json")):
        record = json.loads(path.read_text())
        assert record["complete"], path
        spec, config, identity = (record[k] for k in ("dataset", "configuration", "identity"))
        location = {**spec, "path": str(PILOT / Path(spec["path"]).name)} if "path" in spec else spec
        trials, labels, generation, historical = dataset(location)
        artifact = input_artifact(spec, config, reuse_root=REUSE)
        source = record["provenance"]
        for expected_hash in set(source["source"].values()) - verified_source:
            assert checksum(store / expected_hash) == expected_hash, path
            verified_source.add(expected_hash)
        assert identity == {
            "config": digest(config), "source": digest(source["source"]),
            "environment": digest({k: v for k, v in source.items() if k != "source"}),
            "dataset": digest([spec, trials.to_dict("records"), labels, generation, historical]),
            "reused_fit": digest(artifact),
        }, path
        paired.setdefault(path.stem, set()).add(identity["dataset"])
        counts[path.stem] += 1
        # Hold-out samples never feed the reference, Powell starts, or priors.
        summary, method = record["summary"], config["method"]
        if summary["state"] == "failed":
            continue
        settings = SolverSettings(**config.get("settings", {}))
        estimate = summary["estimate"]
        ddm = DDMParameters(*(estimate[name] for name in PARAMETER_NAMES))
        rates = [estimate[k] for k in NAMES[5:7]]
        posterior = np.asarray(summary["posterior"])
        if method == "map":
            bounds = AdaptiveBounds(**config.get("bounds", {}))
            prior = MixturePrior.from_config(config.get("prior", {}))
            likelihood = AdaptiveLikelihood(trials, settings)
            model = MAPLikelihood(likelihood, bounds, prior, normalized=config.get("normalized", False))
            parameters = AdaptiveParameters.from_vector([estimate[k] for k in NAMES])
            scores = model.evaluate(parameters)
            same_number(scores.log_likelihood, summary["log_likelihood"])
            same_number(scores.log_prior, summary["log_prior"])
            same_number(scores.map_objective, summary["map_objective"])
            nested = record["nested_candidate"]
            if nested and nested["map_objective"] is not None:
                assert scores.map_objective >= nested["map_objective"] - 1.01e-7
            assert len(record["attempts"]) == 3
            for attempt in record["attempts"]:
                scores = model.evaluate(AdaptiveParameters.from_vector(attempt["estimate"]))
                same_number(scores.log_likelihood, attempt["log_likelihood"])
                same_number(scores.log_prior, attempt["log_prior"])
                same_number(scores.map_objective, attempt["map_objective"])
            ddm_allocation, guess_allocation = likelihood.responsibilities(parameters)
            np.testing.assert_allclose(posterior, guess_allocation, atol=1e-12, rtol=0)
            np.testing.assert_allclose(ddm_allocation + posterior, 1., atol=1e-12, rtol=0)
        elif method == "uniform_mle":
            likelihood = MixtureLikelihood(trials, COMMON_WINDOW, settings)
            same_number(likelihood.log_likelihood(ddm, rates), summary["log_likelihood"])
            np.testing.assert_allclose(posterior, likelihood.guess_posterior(ddm, rates), atol=1e-12, rtol=0)
        else:
            retained = trials.rt_s >= .250
            training = trials.loc[retained] if method == "mle_trim250" else trials
            same_number(DDMLikelihood(training, settings).log_likelihood(ddm), summary["log_likelihood"])
            expected_posterior = (~retained).to_numpy() if method == "mle_trim250" else np.zeros(len(trials))
            np.testing.assert_array_equal(posterior, expected_posterior)
        heldout = summary.get("heldout")
        if heldout:
            seed = [spec["seed"], 2, 1, spec["index"], spec["replicate"]]
            assert heldout["seed"] == seed
            if path.stem not in holdouts:
                holdouts[path.stem] = generate(
                    DDMParameters(**generation["parameters"]),
                    dict.fromkeys(CONDITIONS, spec["holdout_per_condition"]),
                    [generation["rates"][c] for c in CONDITIONS],
                    GuessGenerator(**generation["distribution"]), seed=seed,
                    settings=SolverSettings(**generation["settings"]))[0]
            holdout = holdouts[path.stem]
            if method == "map":
                log_density = np.logaddexp(*AdaptiveLikelihood(holdout, settings).components(parameters))
            elif method == "uniform_mle":
                log_density = MixtureLikelihood(holdout, COMMON_WINDOW, settings).log_density(ddm, rates)
            else:
                log_density = DDMLikelihood(holdout, settings).log_density(ddm)
            assert heldout["n"] == len(log_density)
            assert heldout["zero_density_trials"] == int(np.isneginf(log_density).sum())
            same_number(log_density.sum(), heldout["log_likelihood"])
        assert len(posterior) == len(labels)
        assert ((0 <= posterior) & (posterior <= 1)).all()
        assert np.array_equal(labels, record["labels"])
    assert len(counts) == expected_datasets and set(counts.values()) == {expected_methods}, counts
    assert all(len(hashes) == 1 for hashes in paired.values())
    assert len({next(iter(hashes)) for hashes in paired.values()}) == expected_datasets
    print(f"{', '.join(p.name for p in folders)}: {sum(counts.values())} identity and numerical records verified on "
          f"{len(counts)} paired datasets", flush=True)


def verify_sensitivity(store):
    paths = sorted((CHECKPOINTS / "analysis/cross-initialized").glob("*.json"))
    checks = 0
    for path in paths:
        record = json.loads(path.read_text())
        assert record["complete"]
        for expected_hash in record["identity"].values():
            assert checksum(store / expected_hash) == expected_hash
        trials = dataset({"path": str(PILOT / f"{path.stem}.json")})[0]
        model = AdaptiveLikelihood(trials)
        scores = {}
        for key, fit in record["fits"].items():
            values = fit["selected"]["estimate"]
            np.testing.assert_array_equal(values, np.clip(values, *np.array(fit["bounds"]).T))
            scores[key] = model.log_likelihood(AdaptiveParameters.from_vector(values))
            same_number(scores[key], fit["selected"]["log_likelihood"])
            assert scores[key] >= fit["original"]["log_likelihood"] - record["tolerance"]
        for test in record["nested_inequalities"]:
            gap = scores[test["outer"]] - scores[test["inner"]]
            same_number(gap, test["gap"])
            assert gap >= -record["tolerance"]
            checks += 1
    assert len(paths) == 5 and checks == 50
    print(f"Constraint sensitivity: {checks} nested inequalities verified on {len(paths)} datasets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    store = parser.parse_args().store
    verify_sensitivity(store)
    verify_folder((CHECKPOINTS / "original", CHECKPOINTS / "supplement"), 12, 11, store)
    verify_folder((CHECKPOINTS / "independent",), 7, 9, store)
