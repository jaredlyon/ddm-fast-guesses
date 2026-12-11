# Milestone 4.3 findings

This report covers 400 training trials per condition.
The primary benchmark used 20 independent replicates per scenario, size, and true contrast.
The broader fixed window used the first five evaluation replicates in each cell.
The cell-level results give the estimates and denominators before any summaries across cells.
[Parameter recovery](parameter-recovery.csv) · [Detection](detection.csv) · [Contamination recovery](contamination-recovery.csv)

## Cognitive recovery

The table counts cells where non-decision-time contrast RMSE was lower or higher for the first method. Each difference uses the same valid replicates for both estimators. The intervals are pointwise 95% paired bootstrap intervals.

| Comparison | Data | Lower / higher / valid cells | RMSE differences (ms) | Intervals below / above 0 | Valid pairs per cell |
| --- | --- | ---: | ---: | ---: | ---: |
| Adaptive MLE vs Fixed 170–270 | Clean | 1 / 1 / 2 | -0.2 to +1.5 | 0 / 0 | 20–20 |
| Adaptive MLE vs Fixed 170–270 | Contaminated | 9 / 1 / 10 | -180.5 to +2.2 | 9 / 0 | 20–20 |
| Rate MAP vs Adaptive MLE | Clean | 1 / 1 / 2 | -0.3 to +0.1 | 1 / 0 | 20–20 |
| Rate MAP vs Adaptive MLE | Contaminated | 5 / 5 / 10 | -0.3 to +8.0 | 1 / 1 | 20–20 |
| Combined MAP vs Adaptive MLE | Clean | 2 / 0 / 2 | -1.2 to -0.4 | 0 / 0 | 20–20 |
| Combined MAP vs Adaptive MLE | Contaminated | 5 / 5 / 10 | -0.5 to +2.7 | 1 / 0 | 20–20 |

See paired results to identify the scenarios and true contrasts that drive these counts. The boundary contrast and individual DDM parameters have their own bias and RMSE estimates.
[Paired error differences](paired-errors.csv)

For Adaptive MLE versus Fixed 170–270, the following cells had the lowest and highest observed RMSE differences.

- Gamma, n = 400, true contrast 40 ms. Paired RMSE difference -180.5 ms, 95% interval -187.2 to -174.4 ms, 20 valid pairs.
- Substantial, n = 400, true contrast 0 ms. Paired RMSE difference +2.2 ms, 95% interval -1.7 to +6.8 ms, 20 valid pairs.

For Combined MAP versus Adaptive MLE, the following cells had the lowest and highest observed RMSE differences.

- Substantial, n = 400, true contrast 0 ms. Paired RMSE difference -0.5 ms, 95% interval -2.4 to +1.4 ms, 20 valid pairs.
- Substantial, n = 400, true contrast 40 ms. Paired RMSE difference +2.7 ms, 95% interval -1.7 to +9.2 ms, 20 valid pairs.

## Clean-data detection and false allocation

Clean cognitive rejections at 0 ms estimate false-positive rates. Rejections at +40 ms estimate power. Hard allocations use an estimated contaminant probability of at least .5. The trim rule classifies deleted observations.

| Trials per condition | True contrast (ms) | Method | Rejections / resolved | 95% binomial interval | Speed false allocation | Accuracy false allocation |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 400 | 0 | Ordinary | 1/20 | 0–25% | 0.00% | 0.00% |
| 400 | 0 | Trim 250 | 1/20 | 0–25% | 0.00% | 0.00% |
| 400 | 0 | Fixed 170–270 | 1/20 | 0–25% | 0.00% | 0.00% |
| 400 | 0 | Adaptive MLE | 2/20 | 1–32% | 0.60% | 1.23% |
| 400 | 0 | Rate MAP | 0/20 | 0–17% | 0.30% | 0.60% |
| 400 | 0 | Combined MAP | 1/20 | 0–25% | 0.10% | 0.05% |
| 400 | 0 | Fixed 150–350 | 0/5 | 0–52% | 0.00% | 0.00% |
| 400 | 40 | Ordinary | 20/20 | 83–100% | 0.00% | 0.00% |
| 400 | 40 | Trim 250 | 20/20 | 83–100% | 0.00% | 0.00% |
| 400 | 40 | Fixed 170–270 | 20/20 | 83–100% | 0.00% | 0.00% |
| 400 | 40 | Adaptive MLE | 20/20 | 83–100% | 0.16% | 0.56% |
| 400 | 40 | Rate MAP | 20/20 | 83–100% | 0.01% | 0.38% |
| 400 | 40 | Combined MAP | 20/20 | 83–100% | 0.00% | 0.25% |
| 400 | 40 | Fixed 150–350 | 5/5 | 48–100% | 0.00% | 0.00% |

The calibration table records 0 unresolved calibration statistics across the method-specific cognitive and contamination distributions.
The contamination test uses the selected fit’s observed log likelihood gain over its ordinary reference. The cell-level tables report nominal and realized rate recovery, false assignments in uncontaminated conditions, and shape recovery conditional on an active fitted contaminant.
[Calibration thresholds](calibration-thresholds.csv) · Empirical p-values (`empirical-p-values.csv`, review archive)

## Prediction and numerical performance

| Method | Held-out −∞ / scored | Zero-density trials | Complete failures | Finite nonconverged winners | Nested selections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 23 / 240 | 31 | 0 | 0 | 0 |
| Trim 250 | 160 / 240 | 2649 | 0 | 0 | 0 |
| Fixed 170–270 | 29 / 240 | 61 | 0 | 0 | 185 |
| Adaptive MLE | 0 / 240 | 0 | 0 | 0 | 0 |
| Rate MAP | 0 / 240 | 0 | 0 | 0 | 1 |
| Combined MAP | 0 / 240 | 0 | 0 | 0 | 40 |
| Fixed 150–350 | 8 / 60 | 12 | 0 | 0 | 27 |

Coordinate probes found improvements above 10⁻⁵ in 18 of 720 selected adaptive fits. The largest within-fit trial allocation range among near-optimal adaptive candidates was 1.000.
The prediction tables retain zero-density scores and report finite-only score differences alongside counts of common pairs and comparisons that include −∞. The numerical tables report search, initialization, probing, and predictive time.
[Prediction](prediction.csv) · [Paired prediction](paired-prediction.csv) · [Numerical summaries](numerical.csv)

## Scope of the evidence

The paired intervals describe estimator differences under the frozen simulation scenarios, sample sizes, and search budget. Twenty replicates per cell give limited precision for small power or false-positive differences. The broader window’s five-replicate subset gives less precision.
Clean-null calibration supplies an empirical clean reference. Error rates in contaminated cells are empirical outcomes for these generating scenarios. A positive fitted rate describes the selected mixture, and optimizer termination describes the search. Claims about true latent membership, globally optimal fits, and across-trial variability require additional evidence.
