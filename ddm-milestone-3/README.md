# CS 275P DDM project · Milestone 3

The benchmark simulates paired speed and accuracy conditions and runs the existing EZ, standard MLE, and mixture EM implementations on each identical trial table. Both reported differences use accuracy minus speed. The generating boundary separation difference is 0.45 and the non-decision-time difference is 0 or +40 ms.

## Run and resume

From this private directory, use a Python environment with NumPy, SciPy, pandas, PyDDM, and Matplotlib. The pilot used NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, PyDDM 0.9.0, and Matplotlib 3.11.2.

See the [Milestone 3.1 audit and launch instructions](MILESTONE_3_1.md) for the staged configurations, dry runs, runtime projections, and resume commands. The historical pilot contains 4 calibration, 8 main, and 6 robustness datasets, with three fits per dataset. Its original results and the historical `final_config.json` proposal are preserved. Use the staged configurations for new runs.

## Main analysis

For each estimator and trial count, the threshold is the linearly interpolated empirical 95th percentile of absolute accuracy-minus-speed non-decision-time differences among successful clean null calibration fits. Distinct dataset identifiers enter independent seed streams for calibration, main evaluation, and each robustness scenario. Evaluation detects a difference when the absolute estimate strictly exceeds the corresponding threshold.

Bias and RMSE use successful fits. False-positive rates and power also use successful fits and include 95% Wilson Monte Carlo intervals conditional on the fitted threshold. These intervals measure binomial evaluation uncertainty at that threshold. An order-statistic interval reports calibration uncertainty separately using the successful clean null draws. The summaries report planned, attempted, successful, failed, and non-converged fit counts. The non-converged count identifies failed MLE or EM fits whose selected result reports an iteration limit. Runtimes include successful and failed fits.

## Robustness

The exploratory robustness checkpoint uses its own clean null calibration at 100 trials per condition, applying the same method-specific cutoff rule as the main experiment.

| Study | Generating guess interval | EM fit interval | Guess rates, speed / accuracy |
|---|---|---|---|
| Overlap | 330–500 ms | 330–500 ms | 5% / 0% |
| Misspecified | 150–250 ms | 170–270 ms | 5% / 0% |
| Equal | 150–250 ms | 150–250 ms | 5% / 5% |

The overlap window intersects ordinary response times. For the misspecified condition, the fitted interval omits the earliest 20 ms of the generating window. Equal contamination provides a control for the asymmetry in the main experiment. Nominal rates specify independent trial-level replacement probabilities. Realized rates vary across draws.

## Outputs

The checkpoint preserves individual records. `summary.csv` and `summary.json` provide cell-level tables, including bias in milliseconds, RMSE in milliseconds and boundary units, detection counts and intervals, and mean, median, maximum, and total fit seconds. The paired comparison table reports
method-specific successes, mean change in absolute non-decision-time error, and
discordant detections for EM versus each baseline on jointly successful datasets.
Negative error changes favor EM. The PDF and PNG figures show main non-decision-time error, false-positive rate, detection power, guess-rate recovery against realized rates, and overlap error.
