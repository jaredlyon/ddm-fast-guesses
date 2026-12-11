# Milestone 4.3 · Replicated adaptive mixture evaluation

The six primary estimators are the ordinary DDM, the 250 ms trimmed DDM, the fixed 170–270 ms uniform mixture, the adaptive lognormal mixture, and the two weak MAP configurations from Milestone 4.2. The 150–350 ms fixed mixture is secondary. It uses the first five evaluation replicates in every cell and all 200 calibration replicates at each size. The two comparators use their fixed windows throughout the study. The protocol calls for no additional starts or stronger-prior runs.

## Results

Both sample sizes are complete. Numerical replay verified 5,800 calibration and evaluation fits across 880 datasets, plus 56 preflight fits. Each stage passed the timing and checkpoint checks. At n = 100, the run resumed from 315 identical completed dataset records after its command session ended. A separate delivery audit recomputed all 24 calibration thresholds and 5,040 empirical p-values and verified that the combined tables match the per-size reports. n = 100 replay (`m43/logs/n100-verification.json`, review archive) · n = 400 replay (`m43/logs/n400-verification.json`, review archive) · Resumption evidence (`m43/logs/n100-resume-verification.json`, review archive) · Delivery audit (`m43/logs/final-deliverable-audit.json`, review archive)

- Adaptive MLE had lower non-decision-time contrast RMSE than fixed 170–270 ms MLE in 18 of 20 contaminated cells, using 20 common replicates per cell. All four cells improved for each of separated, partial-overlap, lognormal, and gamma contamination. For substantial overlap, adaptive MLE improved RMSE at +40 ms at both sizes and had higher point RMSE at 0 ms at both sizes. The 400-trial substantial-overlap null produced cognitive rejection rates of 25% for adaptive MLE and 30% for combined MAP and the narrow fixed mixture. Clean calibration left substantial empirical false-positive rates in these misspecified cells. [Paired errors](../../../results/adaptive_mixture/replicated/all/paired-errors.csv) · [Detection](../../../results/adaptive_mixture/replicated/all/detection.csv)
- The broader fixed window narrowed the gap with adaptive MLE on separated and partial overlap in its five-replicate subset. Adaptive MLE still had much lower contrast RMSE in all four gamma cells on the same subsets. The broader comparator supplies evidence about widening the assumed support, with five pairs per evaluation cell. [Paired errors](../../../results/adaptive_mixture/replicated/all/paired-errors.csv)
- Combined MAP lowered clean hard false allocations in both conditions at both sample sizes and contrasts. It lowered contrast RMSE in four of four clean cells and nine of 20 contaminated cells relative to adaptive MLE. At n = 100 in the gamma null cell, it increased paired RMSE by 8.0 ms, with a pointwise 95% interval of 0.4–17.7 ms. [Contamination recovery](../../../results/adaptive_mixture/replicated/all/contamination-recovery.csv) · [Paired errors](../../../results/adaptive_mixture/replicated/all/paired-errors.csv)
- Each adaptive estimator produced four negative-infinity scores across 480 holdouts. The narrow fixed mixture produced 112. Coordinate probes still improved 43 of 1,440 selected adaptive evaluation fits by more than 10⁻⁵ objective units. Near-optimal candidates could span the full zero-to-one trial allocation range. [Prediction](../../../results/adaptive_mixture/replicated/all/prediction.csv) · [Numerical results](../../../results/adaptive_mixture/replicated/all/numerical.csv)

The [combined findings](../../../results/adaptive_mixture/replicated/all/FINDINGS.md), [figures](../../../results/adaptive_mixture/replicated/all/figures), and [cell-level and per-fit data](../../../results/adaptive_mixture/replicated/all) give the complete results. The clean detection intervals are wide with 20 replicates per cell. The pointwise comparisons describe the simulated grid.

## Frozen design and provenance

[m43/plan.json](../../../experiments/adaptive_mixture/replicated/plan.json) specifies the scenario grid, counts, seeds, estimators, search settings, analysis and timing gate. Its SHA-256 was recorded before preflight. Each training dataset has 200 or 800 observations across both conditions. Each evaluation dataset also has 800 independent held-out observations. Generation uses Bernoulli replacement and independent RT and fair choice draws for contaminated observations. The clean generator uses midpoint start and unit diffusion noise.

| Phase | Training datasets | Primary fits | Secondary fits | Held-out datasets |
| --- | ---: | ---: | ---: | ---: |
| Preflight | 8 | 48 | 8 | 8 |
| Clean-null calibration | 400 | 2,400 | 400 | 0 |
| Evaluation | 480 | 2,880 | 120 | 480 |

The calibration and evaluation stages comprise 440 datasets and 2,900 fits per sample size. The ordinary DDM is optimized once per training dataset, including its own two archived MLE starts. Every applicable mixture embeds that reference and records its complete checkpoint hash in the fit identity. The trimmed DDM uses the original ordinary fitter on retained observations. The adaptive and fixed mixtures use the original three-start Powell searches and endpoint rules. An exact nested candidate can win within 10⁻⁷ objective units. The initialization, search, and scoring code receives the observed trials and method configuration. Truth labels and held-out data enter the reporting path after fitting.

The new workspace is a copy of `~/ddm-milestone-4-2`. All 777 inherited file hashes were checked. The original `mle.py` and `mixture.py` are preserved under `m43/inherited-source` (review archive). The working copies add optional candidate and timing diagnostics. The optimization rules and legacy function defaults are preserved. The original review archive hash is recorded in `m43/logs/starting-archive.sha256` (review archive). New fit checkpoints also bind the experiment hash, interpreter, dependency versions, numerical-thread settings, and Python source hashes. The shared repository and interpreter are used read-only.

## Preflight

The first preflight attempt ended when added MLE diagnostics tried to write a parameter object directly to JSON. Its log and partial training files were retained. After converting the parameter diagnostics to plain records, a fresh preflight completed. The new tests exercise reference reuse, training and holdout identity, both fixed windows, actual process interruption after an adaptive-start checkpoint, and calibration ties. The interrupted test uses controlled candidate generation to check restart behavior. A replay of the completed real preflight held every checkpoint hash constant.

| Trials per condition | Preflight datasets | Mean primary seconds per dataset | Mean secondary seconds per dataset | Primary stop threshold |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 4 | 324.5 | 30.3 | 586.7 |
| 400 | 4 | 246.4 | 31.5 | 880.0 |

Each size includes two clean datasets and two with overlapping contamination. The gate compares mean primary worker time with 150% of the upper archive estimate at that sample size. The preflight replay checks the regenerated observations and labels, selected and nested objectives, support, posterior allocations, and predictive zeros. Its per-dataset timings list the ordinary reference once and itemize initialization, fitting, coordinate probes, and held-out scoring. The original 65 tests and six new tests passed. Preflight evidence (`m43/logs/preflight-verification.json`, review archive) · Legacy tests (`m43/logs/legacy-tests.log`, review archive) · New tests (`m43/logs/replicated-tests.log`, review archive) · Checkpoint hashes (`m43/logs/preflight-checkpoints.sha256`, review archive) · Initial failure (`m43/logs/preflight-serialization-failure.log`, review archive)

## Calibration and reporting

For each method and sample size, the cognitive statistic is the absolute fitted accuracy-minus-speed non-decision-time contrast. The contamination statistic for each mixture is its selected observed log likelihood minus the observed log likelihood of the same-replicate ordinary reference. The MAP penalty contributes solely to fitting and selection. The inclusive empirical tail uses `(1 + count(calibration >= observed)) / 201` at level .05. The critical value is the 10th largest calibration statistic, with strict exceedance required. The calibration tables record ties at the threshold, excess finite ties, and a 95% replicate-bootstrap interval for the threshold. An unresolved calibration statistic contributes an upper-tail value of +∞. An unresolved evaluation decision is retained with bounds obtained by counting all unresolved decisions at either endpoint. The decision-rate intervals are exact 95% binomial intervals among resolved fits.

The main accuracy summaries include finite nonconverged selections and nested selections. The separate terminated-only table is a numerical sensitivity analysis. Bias, RMSE and pairwise differences use 95% percentile bootstrap intervals with 2,000 draws from the simulation replicates within a cell. Matched methods share the bootstrap indices and use common valid pairs. Precision, recall, AUC and Brier scores are computed within each replicate and summarized across replicates. The rate tables compare fitted rates with both nominal and realized rates. For ordinary and trimmed DDMs, the model rate is zero. The trim rule’s excluded fraction is additionally recorded as an allocation measure. Unknown latent membership is approximated by fitted posterior allocations and checked against the simulator labels in evaluation only.

The predictive score sums unconditional joint RT/choice log densities over the same 800 holdout observations for each method. An exact zero contributes −∞ and is counted. Pairwise predictive summaries count wins and ties with −∞ in its natural order and separately give differences on pairs with two finite scores. An undefined score from a completely failed fit has its own status. Coordinate probes and all available near-optimal candidates are search diagnostics. A component’s shape is summarized when at least one of its fitted condition rates is positive. The stronger-prior configurations from Milestone 4.2 are kept in their archived runs.

## Reproduce or resume

Run from `~/ddm-milestone-4-3`. The commands use the existing shared interpreter.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/srv/project/.venv/bin/python -B -m m43.runner design
/srv/project/.venv/bin/python -B -m unittest discover -s tests -v
/srv/project/.venv/bin/python -B -m m43.runner preflight --workers 8
/srv/project/.venv/bin/python -B -m m43.verify preflight
bash m43/run-stages.sh
```

The staged script checks preflight, waits for n = 100 calibration and evaluation, verifies checkpoint completeness and numerical replay, and writes the preliminary n = 100 summaries before starting n = 400. It chooses at most eight workers at each stage given CPU affinity, quota, and sampled idle capacity. It runs one job per dataset. A dataset lock serializes checkpoint writes. Adaptive jobs write an atomic checkpoint after each start. Interrupted ordinary or fixed-uniform jobs can restart the current method from its archived settings while completed fits are reused. The same command resumes unchanged checkpoints. A source, plan, configuration, data, or ordinary-reference identity change requires a new checkpoint location.

The main progress log is `m43/logs/stages.log` (review archive). Per-stage run logs record completed datasets and separate stderr logs record processing errors. The script writes exit status to `m43/logs/stages.exit` on termination. Once a stage completes, `m43/results/n100` or `m43/results/n400` contains the machine-readable and figure outputs. The combined reports go to `m43/results/all`. Numerical verification can be run independently.

```bash
/srv/project/.venv/bin/python -B -m m43.verify stage --n 100
/srv/project/.venv/bin/python -B -m m43.verify stage --n 400
/srv/project/.venv/bin/python -B -m m43.report --n 100
/srv/project/.venv/bin/python -B -m m43.findings --n 100
/srv/project/.venv/bin/python -B -m m43.report
/srv/project/.venv/bin/python -B -m m43.findings
```

Each `*.fit.json` stores search and selection evidence. Each `*.result.json` stores diagnostics and posterior values in training row order. Training and holdout files store their observations and row-aligned truth labels with independent identities. Aggregate CSV files report scenario, size, and contrast. Per-fit JSONL includes checkpoint paths and the calibration or evaluation metrics. `Infinity` marks a conservative unresolved upper-tail reference and `-Infinity` marks a genuine zero-density predictive score.
