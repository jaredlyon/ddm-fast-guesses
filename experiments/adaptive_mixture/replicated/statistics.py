"""Calibration and replicate-level uncertainty for Milestone 4.3."""

from itertools import combinations
from math import floor
from statistics import mean

import numpy as np
from scipy.stats import beta

from experiments.adaptive_mixture.replicated import runner

TARGETS = ("t0_contrast_ms", "boundary_contrast", *runner.PARAMETER_NAMES)
MIXTURE_METHODS = {"fixed_uniform", "fixed_broad", "adaptive_flat", "beta_1_9", "combined_9"}


def calibration_statistic(row, test):
    if test == "cognitive":
        return None if row.get("delta_t0_ms") is None else abs(row["delta_t0_ms"])
    return row.get("likelihood_gain_over_nested")


def interval(values, confidence=.95):
    """Order-statistic percentile interval, including unresolved infinite thresholds."""
    tail = (1 - confidence) / 2
    return np.quantile(values, [tail, 1 - tail], method="inverted_cdf").tolist()


def empirical_p(calibration, observed):
    if observed is None:
        return None
    return (1 + np.count_nonzero(np.asarray(calibration) >= observed)) / (len(calibration) + 1)


def calibration_table(records, plan, rng):
    alpha = plan["analysis"]["alpha"]
    repetitions = plan["analysis"]["bootstrap_repetitions"]
    confidence = plan["analysis"]["confidence"]
    b = plan["calibration_repetitions"]
    thresholds, references = [], {}
    for (n, method), rows in records.items():
        if len(rows) != b:
            raise ValueError(f"Expected {b} calibration replicates for n={n} {method}")
        tests = ("cognitive", "contamination") if method in MIXTURE_METHODS else ("cognitive",)
        for test in tests:
            vals = [calibration_statistic(row, test) for row in rows]
            values = np.array([np.inf if v is None else v for v in vals])
            references[n, method, test] = values
            # At p <= alpha, at most floor(alpha * (B + 1) - 1) calibration values
            # may equal or exceed the evaluation statistic. The threshold is strict.
            rank = floor(alpha * (b + 1))
            index = b - rank
            threshold = np.partition(values, index)[index]
            samples = values[rng.integers(0, b, size=(repetitions, b))]
            bootstrap = np.partition(samples, index, axis=1)[:, index]
            lo, hi = interval(bootstrap, confidence)
            finite = values[np.isfinite(values)]
            thresholds.append({"n": n, "method": method, "test": test, "calibration_n": b,
                               "resolved": len(finite), "failures": b - len(finite),
                               "threshold_strictly_greater": threshold,
                               "threshold_low": lo, "threshold_high": hi,
                               "count_equal_threshold_including_unresolved": int((values == threshold).sum()),
                               "finite_tie_excess_count": len(finite) - len(np.unique(finite)),
                               "minimum_conservative_p": (1 + b - len(finite)) / (b + 1)})
    return thresholds, references


def binomial(k, n, confidence=.95):
    if n == 0:
        return None, None
    tail = (1 - confidence) / 2
    return (float(beta.ppf(tail, k, n - k + 1)) if k else 0.,
            float(beta.ppf(1 - tail, k + 1, n - k)) if k < n else 1.)


def detection_rows(by_cell, plan):
    confidence = plan["analysis"]["confidence"]
    output = []
    for (scenario, n, contrast, method), rows in by_cell.items():
        tests = ("cognitive", "contamination") if method in MIXTURE_METHODS else ("cognitive",)
        for test in tests:
            decisions = [row["tests"][test]["detected"] for row in rows]
            resolved = [decision for decision in decisions if decision is not None]
            total, valid, detected = len(decisions), len(resolved), sum(resolved)
            low, high = binomial(detected, valid, confidence)
            output.append({"scenario": scenario, "n": n, "contrast_ms": contrast, "method": method,
                           "test": test, "attempted": total, "resolved": valid,
                           "unresolved": total - valid, "detected": detected,
                           "rate_among_resolved": detected / valid if valid else None,
                           "binomial_low": low, "binomial_high": high,
                           "unresolved_lower_bound": detected / total,
                           "unresolved_upper_bound": (detected + total - valid) / total})
    return output


def average(rows, key):
    valid = [row[key] for row in rows if row.get(key) is not None]
    return {"mean": mean(valid) if valid else None, "denominator": len(valid)}


def parameter_recovery(rows, analysis, rng):
    output = []
    for target in TARGETS:
        errors = [row["errors"][target] for row in rows if row["errors"] is not None]
        y = np.asarray(errors)
        if not len(y):
            output.append({"parameter": target, "valid": 0})
            continue
        sample = y[rng.integers(0, len(y), size=(analysis["bootstrap_repetitions"], len(y)))]
        bias_low, bias_high = interval(sample.mean(axis=1), analysis["confidence"])
        rmse_low, rmse_high = interval(np.sqrt((sample ** 2).mean(axis=1)), analysis["confidence"])
        output.append({"parameter": target, "valid": len(y), "bias": y.mean(),
                       "bias_low": bias_low, "bias_high": bias_high, "rmse": np.sqrt((y ** 2).mean()),
                       "rmse_low": rmse_low, "rmse_high": rmse_high})
    return output


def paired_comparisons(by_cell, analysis, rng):
    group = {}
    for (scenario, n, contrast, method), rows in by_cell.items():
        group.setdefault((scenario, n, contrast), {})[method] = {row["replicate"]: row for row in rows}
    intervals, predictions = [], []
    for (scenario, n, contrast), methods in group.items():
        for method_b, method_a in combinations(methods, 2):
            # Positive values mean greater error for method_a than method_b.
            left, right = methods[method_a], methods[method_b]
            paired = [(left[r], right[r]) for r in sorted(left.keys() & right.keys())]
            identity = {"scenario": scenario, "n": n, "contrast_ms": contrast,
                        "method_a": method_a, "method_b": method_b, "attempted_pairs": len(paired)}
            rate_targets = {f"pi_{condition}_vs_{basis}": (condition, basis)
                            for condition in runner.CONDITIONS for basis in ("nominal", "realized")}
            include_rates = {method_a, method_b} <= MIXTURE_METHODS
            targets = (*TARGETS, *rate_targets) if include_rates else TARGETS
            valid = [(a, b) for a, b in paired if a["errors"] is not None and b["errors"] is not None]
            for target in targets:
                values = {"parameter": target, "valid_pairs": len(valid)}
                if valid:
                    if target in rate_targets:
                        condition, basis = rate_targets[target]
                        x, y = np.asarray([tuple(
                            row["summary"]["estimate"][f"pi_{condition}"] -
                            row["summary"][f"{basis}_rates"][condition] for row in pair
                        ) for pair in valid]).T
                    else:
                        x, y = np.asarray([(a["errors"][target], b["errors"][target]) for a, b in valid]).T
                    draw = rng.integers(0, len(x), size=(analysis["bootstrap_repetitions"], len(x)))
                    bias_difference = x - y
                    rmse_difference = np.sqrt((x ** 2).mean()) - np.sqrt((y ** 2).mean())
                    low, high = interval(bias_difference[draw].mean(axis=1), analysis["confidence"])
                    rmse_low, rmse_high = interval(np.sqrt((x[draw] ** 2).mean(axis=1)) -
                                                  np.sqrt((y[draw] ** 2).mean(axis=1)), analysis["confidence"])
                    values.update(bias_difference=bias_difference.mean(), bias_difference_low=low,
                                  bias_difference_high=high, rmse_difference=rmse_difference,
                                  rmse_difference_low=rmse_low, rmse_difference_high=rmse_high)
                intervals.append({**identity, **values})
            scored = [(a["predictive_log_likelihood"], b["predictive_log_likelihood"]) for a, b in paired
                      if a["predictive_log_likelihood"] is not None and b["predictive_log_likelihood"] is not None]
            score_pairs = np.asarray(scored, dtype=float).reshape((-1, 2))
            all_finite = np.isfinite(score_pairs).all(axis=1)
            finite = score_pairs[all_finite]
            delta = finite[:, 0] - finite[:, 1]
            interval_low, interval_high = None, None
            if len(delta):
                draw = rng.integers(0, len(delta), size=(analysis["bootstrap_repetitions"], len(delta)))
                interval_low, interval_high = interval(delta[draw].mean(axis=1), analysis["confidence"])
            predictions.append({**identity, "valid_pairs": len(scored), "both_finite_pairs": len(finite),
                                "method_a_wins": int((score_pairs[:, 0] > score_pairs[:, 1]).sum()),
                                "method_b_wins": int((score_pairs[:, 0] < score_pairs[:, 1]).sum()),
                                "both_minus_infinity": int(np.isneginf(score_pairs).all(axis=1).sum()),
                                "ties_including_both_minus_infinity":
                                    int((score_pairs[:, 0] == score_pairs[:, 1]).sum()),
                                "finite_pairs_mean_difference": delta.mean() if len(delta) else None,
                                "finite_pairs_mean_difference_low": interval_low,
                                "finite_pairs_mean_difference_high": interval_high})
    return intervals, predictions
