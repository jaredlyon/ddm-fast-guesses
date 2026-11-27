# Milestone 3 pilot results

The main pilot used one independent evaluation draw per factorial cell and two independent clean null calibration draws per trial count. These sample sizes check the benchmark and reveal individual recovery and runtime behavior. They cannot support conclusions about false-positive rates, detection power, or estimator ranking.

## Main experiment

All 36 calibration and main fits succeeded. The table shows estimated accuracy-minus-speed non-decision-time differences for the four contaminated draws. A dagger marks an estimate whose absolute value crossed its estimator- and size-specific threshold.

| Trials per condition | True difference (ms) | Realized speed guesses | EZ (ms) | Standard MLE (ms) | Mixture EM (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 0 | 5.00% | −91.12 † | +166.29 † | +12.83 † |
| 100 | +40 | 2.00% | −11.47 | +175.29 † | +49.75 † |
| 400 | 0 | 6.75% | +21.89 † | +189.64 † | +5.08 † |
| 400 | +40 | 4.25% | +60.90 † | +199.33 † | +46.98 † |

Mixture EM had smaller absolute non-decision-time error than either baseline on all four contaminated draws and matched the realized speed guess rates. It crossed its calibrated threshold on both contaminated nulls and both contaminated positive controls. Each 1/1 detection has a 95% Wilson interval of 20.7% to 100%. Each 0/1 detection has an interval of 0% to 79.3%. The two contaminated positive controls had absolute boundary-difference errors of 0.058 and 0.032 for mixture EM and 0.440 and 0.427 for standard MLE. The [cell summaries](summary.csv) include bias, both RMSEs, detection, and failures for the clean and contaminated cells. [Paired comparisons](paired_comparisons.csv) use each jointly successful dataset.

| Trials per condition | Clean null EZ threshold (ms) | Clean null MLE threshold (ms) | Clean null EM threshold (ms) |
|---:|---:|---:|---:|
| 100 | 41.71 | 12.64 | 12.64 |
| 400 | 15.89 | 1.33 | 1.33 |

The 400-trial MLE and EM cutoffs came from two small absolute calibration estimates. The cutoff instability makes the pilot detection rates especially sensitive to the master seed.

## Serial runtime and repetition recommendation

| Stage | Trials per condition | EZ median (s) | MLE median (s) | EM median (s) |
|---|---:|---:|---:|---:|
| Calibration | 100 | 0.001 | 16.4 | 19.8 |
| Calibration | 400 | 0.001 | 15.9 | 23.1 |
| Main evaluation | 100 | 0.001 | 11.3 | 25.3 |
| Main evaluation | 400 | 0.001 | 13.3 | 39.8 |

The 5% speed contamination cells took 34.7–44.8 seconds per EM fit at 100 trials and 52.1–54.8 seconds at 400. Scaling the observed serial fit time cell by cell gives about **8.3 hours for calibration** and **40.1 hours for main evaluation** with 400 repetitions, or **48.5 hours** combined. The projection uses two calibration draws per size and one main draw per cell and is sensitive to changes in optimization time and server load.

Use **400 calibration draws per trial count and 400 independent evaluation draws per main cell**. With 400 successful evaluation fits, the 95% Wilson interval is about 3.3%–7.6% for an observed 5% false-positive rate and 75.8%–83.6% for observed 80% power. At 100 repetitions the corresponding intervals are 2.2%–11.2% and 71.1%–86.7%. Those are evaluation intervals conditional on the calibrated threshold. At 400 successful calibration fits, roughly 20 observations contribute to the upper 5% tail. Use 100 repetitions per robustness cell for a separate, exploratory assessment.

## Separate robustness experiments

The robustness pilot used 100 trials per condition with one draw at each true difference for each scenario. The main clean calibration thresholds were held fixed.

In the overlap draws, 83 and 66 ordinary trials fell within the guess interval across the two conditions. EM estimated zero guesses in both draws, with realized speed guess rates of 3% and 4%. The estimated differences were −6.66 ms and +39.30 ms, effectively the same as standard MLE on these draws. Both EM fits converged, although one of the null fit's three optimizer starts reached the iteration limit. The EM runtimes were **650.6 seconds** and **548.7 seconds**. These draws illustrate how accurate recovery of the non-decision-time difference can coexist with poor recovery of the guess rate. [Overlap figure](overlap_error.pdf)

With the misspecified interval, the null draw had 7% realized speed guesses. EM estimated zero guesses and a spurious +184.99 ms difference, matching standard MLE. On the +40 ms draw it estimated +18.29 ms and recovered the realized 2% speed guess rate. The two draws give different results under the same interval shift.

With 5% nominal contamination in each condition, the realized speed and accuracy rates were 7% and 5% on the null draw and 4% and 8% on the +40 ms draw. EM recovered all four realized rates. Its estimated differences were −9.21 ms and +54.77 ms, compared with −19.81 ms and −83.96 ms for standard MLE.

All **54 fits on 18 datasets succeeded**, with 18 successful fits, zero failed fits, and zero non-converged fits per estimator. Total serial fit time was **33.0 minutes**, including 20.6 minutes for overlap fits across all three methods.

For the proposed 100 repetitions per robustness cell, the two overlap timings project to **69–88 hours** of the **82–104 hours** projected for robustness. The lower scenario assumes the observed 100-trial times also apply at 400 trials. The upper scenario scales MLE and EM times at 400 using their main-evaluation median runtime ratios of 1.18 and 1.58, respectively. The combined design projects to **130–153 serial hours**. These are planning scenarios based on two robustness draws per study and no 400-trial robustness timings. The 400-trial overlap time could fall outside this range.

## Figures

[Estimation error](t0_error.pdf) · [False positives](false_positive.pdf) · [Detection power](power.pdf) · [Guess-rate recovery](guess_rates.pdf) · [Overlapping guess times](overlap_error.pdf)
