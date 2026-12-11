# Milestone 3.1 benchmark audit and execution plan

## Audit findings

| Topic | Finding |
|---|---|
| Calibration and evaluation | Calibration uses clean datasets under the zero non-decision-time contrast. The clean null evaluation, contaminated nulls, and +40 ms evaluation cells have distinct dataset keys and random streams. The benchmark hashes the study, size, contamination rates, contrast, and repetition into the seed spawn key, then spawns separate clean and guess streams. The 8,356 scalar PyDDM condition seeds for the pilot, full main design, and exploratory design were checked for collisions. All were distinct. |
| Paired comparisons | All three estimators receive the same observed trial table for each dataset. Reported EM differences use the intersection of successes with each baseline in that exact cell. The table gives the jointly successful count and the two directions of discordant success. Pairwise complete-case results can be selective when failure rates differ. Compare those counts alongside each contrast. |
| Detection and bias | Signed bias is the mean estimated minus true contrast. A detection is a strict exceedance of the cutoff by the absolute estimated contrast. Detections at 0 ms estimate false-positive rates and detections at +40 ms estimate power for that contrast. Equal contamination is a symmetric generating scenario even though realized guess counts may differ. |
| Cutoff construction | Each method and trial count has its own linear empirical 95th percentile of absolute estimates from successful clean null fits. The cutoff is published once all calibration fits in that group have been recorded and at least one succeeded. The strict comparison excludes ties. A finite calibration sample, ties, and selection on fit success can shift clean evaluation away from 5%. The contaminated and altered-window results measure transfer of a clean, fast-window calibration rule. In particular, the overlap and misspecified EM fit windows differ from its calibration window. |
| Fit failures | Failed estimates are excluded from inferential summaries. A finite failed estimate previously triggered the non-convergence flag even when the failure had another cause. The flag now identifies a reported iteration cap on the selected failed fit. The checkpoint retains statuses and per-start diagnostics. Standard MLE and EM can select an unsuccessful start with a higher finite likelihood than a successful start. This behavior is retained to preserve the estimators and their convergence requirements. |
| Checkpoint reproducibility | SQLite commits each fit, including recorded failures. Resume regenerates a partially completed dataset and verifies its hash before fitting missing methods. New checkpoints also record source hashes alongside configuration and numerical library versions. Resume requires an exact manifest match. The pilot checkpoint remains readable for reporting under its original schema. |

The report retains conditional Wilson intervals for evaluation counts. Separately, it adds an order-statistic interval for the population 95th percentile among successful calibration fits. Its coverage calculation uses independent draws from a continuous null distribution. With very small calibration samples the upper rank may be unavailable, recorded as a blank or null upper endpoint. The successful calibration count accompanies each cutoff. The two intervals describe different sources of uncertainty and should be read alongside each other. The report also gives bounds over attempted fits by counting missing detections first as all negative and then as all positive. These are sensitivity bounds, with no confidence level attached. In-progress figures are labeled and the JSON report records whether all planned fit records are present.

## Serial runtime projections

Calibration and main repetition counts apply to each size and factorial cell, respectively. Robustness uses 100 trials per condition and 10 repetitions per scenario and true contrast. Its own 100 clean null calibration datasets use an independent master seed and keep the exploratory checkpoint self-contained.

| Configuration | Calibration datasets | Evaluation datasets | Fits | Calibration | Evaluation | Total |
|---|---:|---:|---:|---:|---:|---:|
| [Initial](../../../experiments/parameter_recovery/configs/initial_config.json) | 200 | 800 | 3,000 | 2.09 h | 10.03 h | 12.12 h |
| [Expanded](../../../experiments/parameter_recovery/configs/expanded_config.json) | 400 | 1,600 | 6,000 | 4.17 h | 20.06 h | 24.23 h |
| [Full](../../../experiments/parameter_recovery/configs/full_config.json) | 800 | 3,200 | 12,000 | 8.35 h | 40.12 h | 48.47 h |
| [Exploratory robustness](../../../experiments/distribution_misspecification/configs/robustness_config.json) | 100 | 60 | 480 | 1.00 h | 4.08 h | 5.08 h |

These are standalone serial projections. Each uses the pilot's sum of elapsed fit times per cell, divided by the pilot repetitions in that cell and multiplied by the staged count. Calibration had two pilot datasets per size and every evaluation cell had one. Generation took about half a second across the whole pilot. Projections exclude report rendering and checkpoint overhead, and can move with server load and optimizer behavior. Overlap alone accounts for 3.43 hours of the exploratory fit projection. [Pilot timing details](../../../results/parameter_recovery/benchmark_pilot/RESULTS.md)

The fitting loop spends nearly all measured time in the optimizers and already caches the last exact analytic decision density per condition. Independent datasets could run in separate single-threaded workers with a single SQLite writer. Before adopting this, check available CPU and memory and verify that a fixed set of cases produces identical estimates, statuses, and likelihoods. Configurations here use the existing serial path. Another candidate is a bounded cache keyed by the exact separation, drift, and solver settings, with profiling to establish hit rate and memory cost. Neither option requires a coarser grid, altered likelihoods, fewer starts, changed tolerances, or early termination. No speedup is included in the projections.

## Minimum useful final experiment

Use the initial stage to check calibration tail size, fit success and elapsed time, and to review whether the clean null evaluation behaves plausibly. For a final comparison that emphasizes broad bias and power differences, 200 calibration and 200 evaluation repetitions is a practical minimum if fit success remains high, with approximately 10 successful calibration observations in the upper 5% tail. Use 400 each when the final claim depends on false-positive rates near 5% or on smaller power differences. With 200 successful evaluation fits, observed rates of 5% and 80% yield conditional Wilson intervals of 2.7–9.0% and 73.9–85.0%. With 400 successes these become 3.3–7.6% and 75.8–83.6%. Assess adequacy from the realized success counts and cutoff intervals. Treat the 10-repetition robustness cells as exploratory.

The three main stages share a master seed. Their repetitions are nested, so results may be compared for stability without pooling them as independent evidence. Each stage has its own checkpoint and runs from scratch. Running every main stage costs about 84.8 serial hours at pilot rates.

## Validate, launch, and resume

Run from the private directory using the same Python environment and source for each launch and resume.

```bash
cd /home/snedpie/ddm-milestone-3
for stage in initial expanded full robustness; do
    python -B -m ddm_project.benchmark "${stage}_config.json" --validate-only
done
```

After authorization, launch the selected stage by setting `stage` to `initial`, `expanded`, `full`, or `robustness`. Repeat the same launch command after an interruption. Committed fit records, including failures, are skipped, and the first uncommitted fit is retried. The runner allows one process at a time in this private copy. Use the configured stage name for reporting once a checkpoint exists.

```bash
stage=initial
python -B -m ddm_project.benchmark "${stage}_config.json" --allow-large-run
python -B -m ddm_project.benchmark_report "benchmark_${stage}"
```

The four configured output directories are separate from the pilot and from one another. Reports in a stage directory can be refreshed from its checkpoint, including during an active run. Preserve the original pilot files by keeping report generation pointed at the selected stage.
