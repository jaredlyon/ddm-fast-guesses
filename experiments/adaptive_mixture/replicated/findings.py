"""Write a concise findings brief from the verified cell-level results."""

import argparse
import csv
from pathlib import Path

from experiments.adaptive_mixture.replicated import runner
from experiments.adaptive_mixture.replicated.report import LABELS


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key, default=0):
    return float(row[key]) if row.get(key) else default


def integer_sum(rows, key):
    return sum(int(number(row, key)) for row in rows)


def pair_summary(rows, method_a, method_b, *, clean):
    paired = [row for row in rows if row["parameter"] == "t0_contrast_ms"
              and row["method_a"] == method_a and row["method_b"] == method_b
              and (row["scenario"] == "clean") == clean and int(row["valid_pairs"]) > 0]
    effects = [number(row, "rmse_difference") for row in paired]
    denominators = [int(row["valid_pairs"]) for row in paired]
    improving = sum(x < 0 for x in effects)
    worsening = sum(x > 0 for x in effects)
    low = sum(number(row, "rmse_difference_high") < 0 for row in paired)
    high = sum(number(row, "rmse_difference_low") > 0 for row in paired)
    span = f"{min(effects):+.1f} to {max(effects):+.1f}" if effects else "Unavailable"
    valid = f"{min(denominators)}–{max(denominators)}" if denominators else "0"
    return (f"| {LABELS[method_a]} vs {LABELS[method_b]} | {'Clean' if clean else 'Contaminated'} | "
            f"{improving} / {worsening} / {len(paired)} | {span} | {low} / {high} | {valid} |")


def clean_table(detection, recovery):
    rows = []
    for row in detection:
        if row["scenario"] != "clean" or row["test"] != "cognitive":
            continue
        speed = next(r for r in recovery if r["scenario"] == "clean" and r["n"] == row["n"]
                     and r["contrast_ms"] == row["contrast_ms"] and r["method"] == row["method"]
                     and r["condition"] == "speed")
        accuracy = next(r for r in recovery if r["scenario"] == "clean" and r["n"] == row["n"]
                        and r["contrast_ms"] == row["contrast_ms"] and r["method"] == row["method"]
                        and r["condition"] == "accuracy")
        low, high = (number(row, key) for key in ("binomial_low", "binomial_high"))
        rate_range = f"{100 * low:.0f}–{100 * high:.0f}%" if int(row["resolved"]) else "Unavailable"
        alloc = [f"{100 * number(r, 'mean_false_assignment_fraction'):.2f}%"
                 if r["mean_false_assignment_fraction"] else "Unavailable" for r in (speed, accuracy)]
        rows.append(f"| {row['n']} | {row['contrast_ms']} | {LABELS[row['method']]} | "
                    f"{row['detected']}/{row['resolved']} | {rate_range} | {alloc[0]} | {alloc[1]} |")
    return rows


def finding_lines(path, plan, sizes):
    paired = read(path / "paired-errors.csv")
    detection = read(path / "detection.csv")
    recovery = read(path / "contamination-recovery.csv")
    numerical = read(path / "numerical.csv")
    prediction = read(path / "prediction.csv")
    thresholds = read(path / "calibration-thresholds.csv")
    n_label = " and ".join(str(n) for n in sizes)
    yield "# Milestone 4.3 findings"
    yield ""
    yield f"This report covers {n_label} training trials per condition."
    yield "The primary benchmark used 20 independent replicates per scenario, size, and true contrast."
    yield "The broader fixed window used the first five evaluation replicates in each cell."
    yield "The cell-level results give the estimates and denominators before any summaries across cells."
    yield "[Parameter recovery](parameter-recovery.csv) · [Detection](detection.csv) · [Contamination recovery](contamination-recovery.csv)"
    yield ""
    yield "## Cognitive recovery"
    yield ""
    yield "The table counts cells where non-decision-time contrast RMSE was lower or higher for the first method. Each difference uses the same valid replicates for both estimators. The intervals are pointwise 95% paired bootstrap intervals."
    yield ""
    yield "| Comparison | Data | Lower / higher / valid cells | RMSE differences (ms) | Intervals below / above 0 | Valid pairs per cell |"
    yield "| --- | --- | ---: | ---: | ---: | ---: |"
    for method_a, method_b in (("adaptive_flat", "fixed_uniform"), ("beta_1_9", "adaptive_flat"),
                               ("combined_9", "adaptive_flat")):
        for clean in (True, False):
            yield pair_summary(paired, method_a, method_b, clean=clean)
    yield ""
    yield "See paired results to identify the scenarios and true contrasts that drive these counts. The boundary contrast and individual DDM parameters have their own bias and RMSE estimates."
    yield "[Paired error differences](paired-errors.csv)"
    yield ""
    for method_a, method_b in (("adaptive_flat", "fixed_uniform"), ("combined_9", "adaptive_flat")):
        rows = [row for row in paired if row["parameter"] == "t0_contrast_ms"
                and row["scenario"] != "clean" and row["method_a"] == method_a
                and row["method_b"] == method_b and int(row["valid_pairs"])]
        if not rows:
            continue
        by_difference = sorted(rows, key=lambda row: number(row, "rmse_difference"))
        yield f"For {LABELS[method_a]} versus {LABELS[method_b]}, the following cells had the lowest and highest observed RMSE differences."
        yield ""
        for row in (by_difference[0], by_difference[-1]):
            d = number(row, "rmse_difference")
            lo = number(row, "rmse_difference_low")
            hi = number(row, "rmse_difference_high")
            yield (f"- {row['scenario'].title()}, n = {row['n']}, true contrast {row['contrast_ms']} ms. "
                   f"Paired RMSE difference {d:+.1f} ms, 95% interval {lo:+.1f} to {hi:+.1f} ms, "
                   f"{row['valid_pairs']} valid pairs.")
        yield ""
    yield "## Clean-data detection and false allocation"
    yield ""
    yield "Clean cognitive rejections at 0 ms estimate false-positive rates. Rejections at +40 ms estimate power. Hard allocations use an estimated contaminant probability of at least .5. The trim rule classifies deleted observations."
    yield ""
    yield "| Trials per condition | True contrast (ms) | Method | Rejections / resolved | 95% binomial interval | Speed false allocation | Accuracy false allocation |"
    yield "| ---: | ---: | --- | ---: | ---: | ---: | ---: |"
    yield from clean_table(detection, recovery)
    yield ""
    unresolved = integer_sum(thresholds, "failures")
    yield f"The calibration table records {unresolved} unresolved calibration statistics across the method-specific cognitive and contamination distributions."
    yield "The contamination test uses the selected fit’s observed log likelihood gain over its ordinary reference. The cell-level tables report nominal and realized rate recovery, false assignments in uncontaminated conditions, and shape recovery conditional on an active fitted contaminant."
    yield "[Calibration thresholds](calibration-thresholds.csv) · [Empirical p-values](empirical-p-values.csv)"
    yield ""
    yield "## Prediction and numerical performance"
    yield ""
    yield "| Method | Held-out −∞ / scored | Zero-density trials | Complete failures | Finite nonconverged winners | Nested selections |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    for method in LABELS:
        scores = [r for r in prediction if r["method"] == method]
        diagnostics = [r for r in numerical if r["method"] == method]
        yield (f"| {LABELS[method]} | {integer_sum(scores, 'minus_infinity_scores')} / "
               f"{integer_sum(scores, 'scored')} | {integer_sum(scores, 'zero_density_trials')} | "
               f"{integer_sum(diagnostics, 'complete_failures')} | "
               f"{integer_sum(diagnostics, 'selected_finite_incumbents')} | "
               f"{integer_sum(diagnostics, 'selected_nested')} |")
    yield ""
    probe_rows = [r for r in numerical if r["method"] in {
        "adaptive_flat", "beta_1_9", "combined_9"}]
    probe_flags = integer_sum(probe_rows, "probe_gain_above_1e_5")
    n_probed = integer_sum(probe_rows, "probed")
    posterior_range = max((number(row, "max_near_optimal_posterior_range") for row in probe_rows), default=0)
    yield f"Coordinate probes found improvements above 10⁻⁵ in {probe_flags} of {n_probed} selected adaptive fits. The largest within-fit trial allocation range among near-optimal adaptive candidates was {posterior_range:.3f}."
    yield "The prediction tables retain zero-density scores and report finite-only score differences alongside counts of common pairs and comparisons that include −∞. The numerical tables report search, initialization, probing, and predictive time."
    yield "[Prediction](prediction.csv) · [Paired prediction](paired-prediction.csv) · [Numerical summaries](numerical.csv)"
    yield ""
    yield "## Scope of the evidence"
    yield ""
    yield "The paired intervals describe estimator differences under the frozen simulation scenarios, sample sizes, and search budget. Twenty replicates per cell give limited precision for small power or false-positive differences. The broader window’s five-replicate subset gives less precision."
    yield "Clean-null calibration supplies an empirical clean reference. Error rates in contaminated cells are empirical outcomes for these generating scenarios. A positive fitted rate describes the selected mixture, and optimizer termination describes the search. Claims about true latent membership, globally optimal fits, and across-trial variability require additional evidence."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(100, 400))
    parser.add_argument("--results", type=Path, default=runner.GENERATED / "results")
    args = parser.parse_args()
    plan, _ = runner.load_plan()
    sizes = plan["sizes"] if args.n is None else [args.n]
    path = args.results / ("all" if args.n is None else f"n{args.n}")
    path.joinpath("FINDINGS.md").write_text("\n".join(finding_lines(path, plan, sizes)) + "\n")


if __name__ == "__main__":
    main()
