# CS 275P — Milestone 4.2

## Study and deliverables

The study uses the original bounded joint DDM and lognormal mixture likelihood and the three legacy Powell starts. It compares ordinary DDM MLE, a conventional 250 ms trim, a fixed-uniform mixture on 170–270 ms, adaptive MLE, three rate priors, and two configurations with combined shape and rate regularization. The 12-dataset original rerun also includes location-only and scale-only priors. The independent plan uses seven prespecified scenarios, independent training observations, and 100 fresh held-out trials per condition. All training datasets have 100 trials per condition and one seed per scenario. [Methods and derivation](MILESTONE_4_2_METHODS.md) · [Original plan](../../../experiments/regularization/configs/original-pilot.json) · [Weak combined supplement](../../../experiments/regularization/configs/original-pilot-combined-weak.json) · [Independent plan](../../../experiments/regularization/configs/independent-panel.json)

## Constraint-sensitivity repair

The original sensitivity results and checkpoints remain under `m41-analysis/` and `m41-sensitivity/`. The repair scored complete original candidates on their original observations, used the best improving feasible solution from each available source configuration as a warm start, retained the start when the search could not improve it, then evaluated the resulting candidate pool in every box where each vector was feasible. The audit checked 50 containing-box inequalities over five datasets at a tolerance of $10^{-7}$ log-likelihood units. There were 29 warm starts. [Corrected fits](../../../results/regularization/analysis/corrected-sensitivity.csv) · [Inequalities](../../../results/regularization/analysis/nested-inequalities.csv) · Warm-start checkpoints (`m42-analysis/cross-initialized/`, review archive)

| Dataset | Box | Previous observed log likelihood | Corrected observed log likelihood | Corrected Δt₀ (ms) |
| --- | --- | ---: | ---: | ---: |
| Clean +40 ms | Scale floor 0.04 | 7.56145 | 10.80334 | 42.26 |
| Clean +40 ms | Rate cap 0.15 | 10.62291 | 10.80334 | 42.26 |
| Greater overlap +40 ms | Original scale floor 0.08 | 5.34076 | 8.03380 | 42.18 |
| Greater overlap +40 ms | Scale floor 0.04 | 7.70414 | 8.03380 | 42.18 |
| Greater overlap null | Scale floor 0.04 | 0.84797 | 0.84797 | −55.35 |

The repaired search removes contradictions among retained likelihoods by admitting each subset’s feasible candidates to its containing boxes. It leaves the statistical problem visible. The greater-overlap null fit at the 0.04 scale floor still prefers a narrow early cluster and an estimated Δt₀ of −55.35 ms. Under the original box that dataset’s selected contrast is −5.61 ms at an observed log likelihood of 0.65644.

## Reading the results

The tables summarize paired simulation errors against the generating DDM parameters. Each dataset contributes one error to bias and RMSE regardless of the number of trials. The fit tables give individual parameter errors, rate estimates alongside nominal and realized rates, fitted contaminant RT quantiles and errors where shape is active, and condition-specific posterior allocation and classification. A guess label is counted at a fitted probability of at least 0.5. The trimmed estimator’s allocation column is a deterministic trim indicator. Its in-sample fit likelihood uses retained rows. Every held-out evaluation uses the full joint RT/choice model on the same held-out observations within a dataset. A single zero density makes the joint log score negative infinity. The files report zero-density counts explicitly.

Optimizer termination, finite incumbents, and selection of the exact nested candidate have separate fields. Probe gains, likelihood evaluation counts, and ranges among candidates within one unit of the fitted objective are in the fit tables. Runtime in those tables covers individual searches and separately identifies reference and probe time. Original unregularized and fixed-uniform searches reused Milestone 4.1 fits after checking the observations, configuration, and likelihood. Ordinary/trimmed original fits were also reused. Their original timing can reflect a different system load. The independent panel fits were computed together with the same configuration and fresh checkpoints. Fit-level and start-level evidence (`m42-analysis/`, review archive) · [Replicated evaluation proposal](MILESTONE_4_2_BENCHMARK.md)

## Original pilot

| Estimator | Δt₀ bias (ms) | Δt₀ RMSE (ms) | Δa bias | Δa RMSE | Clean false flags | True guesses flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary MLE | 87.61 | 110.46 | -0.279 | 0.338 | 0 | 0 |
| 250 ms trim | 26.76 | 40.93 | -0.121 | 0.164 | 0 | 20 |
| Fixed uniform | 37.60 | 69.00 | -0.140 | 0.201 | 0 | 15 |
| Adaptive MLE | 1.82 | 7.60 | -0.038 | 0.071 | 14 | 29 |
| Beta(1,9) | 1.83 | 7.72 | -0.038 | 0.071 | 9 | 28 |
| Beta(1,19) | 1.99 | 7.88 | -0.039 | 0.072 | 8 | 28 |
| Beta(1,39) | 2.15 | 8.20 | -0.039 | 0.074 | 6 | 28 |
| Location only | 2.72 | 8.77 | -0.045 | 0.079 | 0 | 28 |
| Scale only | 1.20 | 7.93 | -0.038 | 0.076 | 10 | 28 |
| Combined Beta(1,9) | 2.56 | 8.63 | -0.045 | 0.079 | 0 | 28 |
| Combined Beta(1,19) | 2.66 | 8.72 | -0.045 | 0.079 | 0 | 28 |

The unregularized adaptive fit flagged 14 ordinary trials across the two clean datasets. On the clean null dataset it attributed 10.8% of speed observations to contamination. Weak and moderate rate shrinkage reduced that estimate to 7.0% and 3.6%, respectively. On clean +40 ms, the unregularized fit attributed 14.2% of accuracy observations to contamination, versus 11.2%, 8.5% and 4.8% as rate shrinkage increased. All four rate configurations still put the selected clean +40 ms component at the 800 ms median cap. The false-positive trial count on the two clean datasets fell to 9, 8 and 6 across the three rate priors, while each rate prior classified 28 of 45 genuine guesses across the original pilot versus 29 for adaptive MLE.

In the greater-overlap +40 ms dataset, adaptive MLE assigned 13.6% contamination to the clean accuracy condition and flagged nine of those ordinary responses. It missed all four genuine speed guesses while estimating a 42.2 ms contrast. Moderate rate regularization lowered the accuracy estimate to 7.9% and still flagged eight accuracy trials. The combined moderate prior selected the ordinary DDM, removing those false flags and still missing all four genuine speed guesses. Its contrast estimate was 49.2 ms. This is a case where cognitive parameter accuracy and latent classification moved independently.

Location regularization alone removed the four active components with a median above 400 ms and the 14 clean false flags, while three fitted components stayed at the scale floor. Scale regularization alone removed the five scale-floor hits while retaining four late components and ten clean false flags. The moderate combined fit avoided both behaviors and had a larger non-decision-time RMSE than adaptive MLE (8.72 vs 7.60 ms). Near-best spread also did not consistently shrink. The mean within-dataset Δt₀ range within one objective unit was 0.50 ms with adaptive MLE, 1.45 ms under weak rate-only regularization, and 2.17 ms under the moderate combined prior. [Original fit details](../../../results/regularization/analysis/original-fits.csv) · [Original aggregate metrics](../../../results/regularization/analysis/original-aggregate.csv) · Original starts (`m42-analysis/original-starts.csv`, review archive) · Original trial allocation (`m42-analysis/original-trial-allocation.csv`, review archive)

The weak combined fit also removed late components, scale-floor hits and clean false flags. Its mean near-candidate contrast range was 0.10 ms on these datasets. In two original null cells the moderate combined fit had near-candidate contrasts differing by more than 12 ms. Small changes in posterior allocation accompanied those large contrast changes. Among the original adaptive searches one location-only start failed to terminate successfully before its iteration limit. The selected candidates had successful optimizer status or came from a successfully fitted nested DDM. No selected adaptive or nested probe found a coordinate gain above the stated tolerance. The median raw fit time was 59.2 s for the historical adaptive MLE, 79.5 s for weak rate-only shrinkage, 71.8 s for combined weak shrinkage, and 66.0 s for combined moderate shrinkage. These are timing diagnostics from different run loads. Median objective evaluations were 9,847, 8,740, 8,663, and 8,146 in the same order.

## Independent panel

| Estimator | Δt₀ bias (ms) | Δt₀ RMSE (ms) | Δa bias | Δa RMSE | Clean false flags | True guesses flagged | Held-out joint log likelihood |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary MLE | 82.18 | 126.48 | -0.184 | 0.312 | 0 | 0 | −∞ |
| 250 ms trim | 20.85 | 52.69 | -0.030 | 0.148 | 0 | 14 | −∞ |
| Fixed uniform | 47.91 | 103.74 | -0.092 | 0.232 | 0 | 9 | −∞ |
| Adaptive MLE | 7.20 | 29.65 | 0.035 | 0.165 | 8 | 39 | -66.22 |
| Beta(1,9) | 1.03 | 21.68 | 0.037 | 0.166 | 4 | 36 | -65.97 |
| Beta(1,19) | 9.03 | 33.35 | 0.026 | 0.158 | 4 | 25 | -77.63 |
| Beta(1,39) | 9.78 | 33.28 | 0.021 | 0.144 | 3 | 24 | -79.07 |
| Combined Beta(1,9) | 2.85 | 18.53 | 0.016 | 0.101 | 0 | 36 | -59.41 |
| Combined Beta(1,19) | 10.64 | 31.12 | 0.003 | 0.099 | 0 | 25 | -72.55 |

On the clean null dataset, adaptive MLE estimated 8.0% speed and 7.0% accuracy contamination and flagged seven ordinary trials. Both combined fits selected zero contamination and increased the held-out joint log likelihood from −9.65 to −3.61. The estimated contrast still moved only from −40.5 to −29.2 ms on this null draw. On the separated low-rate dataset, every adaptive variant identified all four guesses. The unregularized estimate matched the realized 4.0% rate and the strongest rate prior estimated 2.9%. Estimated Δt₀ was 37.1 ms across the adaptive fits. The active fitted contaminant medians were about 209 ms versus the 200 ms generating median. The fixed uniform fit encountered two zero-density trials on the fresh holdout despite identifying all four training guesses.

The substantially overlapping scenario had nominal rates of 23% speed and 8% accuracy and realized rates of 11% and 6%. Every adaptive method estimated zero speed contamination. Adaptive MLE estimated 12.9% contamination in accuracy and flagged five genuine guesses and six ordinary trials. Weak rate shrinkage estimated 2.0% accuracy contamination and flagged two genuine guesses and zero ordinary trials. The weak and moderate combined fits also flagged two of 17 guesses in total. The estimated contrast improved from 96.8 ms with adaptive MLE to 55.7 ms with weak combined and 53.7 ms with moderate combined, against 40 ms truth. The generating contaminant median was 415 ms, compared with 432 ms under adaptive MLE, 384 ms under weak combined, and 340 ms under moderate combined. This cell exposes a trade-off between preventing false allocations, recovering the contaminant distribution, and recovering the DDM contrast.

The higher-rate gamma scenario realized 23% speed contamination and no accuracy contamination. Adaptive MLE estimated 19.9%, weak rate shrinkage 15.4%, and weak combined shrinkage 15.9%. Each flagged 13 genuine guesses and zero ordinary trials. Beta(1,39) and the moderate combined prior instead estimated 1.7% and 2.9% and flagged only two genuine guesses each. Their estimated Δt₀ values were 108.7 and 107.6 ms, versus 50.8 ms for adaptive MLE and 40 ms truth. Their held-out log likelihoods fell to −14.98 and −14.42 from −2.91 under adaptive MLE. The weak combined fit scored −3.01 with a 51.7 ms contrast. This is direct evidence of overshrinkage on the diagnostic draw, with deterioration in cognitive recovery, latent allocation and prediction.

Sums in the final column use 1,400 paired holdout observations per method. Ordinary MLE, trimmed MLE and fixed uniform encountered 2, 20 and 2 zero-density trials, respectively. All adaptive scores were finite. Weak combined regularization had the lowest Δt₀ RMSE and the highest held-out joint score in this panel, while the moderate combined fit had the lowest boundary contrast RMSE. The weak combined fit flagged 36 of 65 guesses versus 39 for adaptive MLE and produced no clean false flags versus eight for adaptive MLE. Its median search time was 99.7 s (8,437 evaluations), versus 103.7 s (11,510 evaluations) for adaptive MLE and 123.4 s (11,401 evaluations) for the weak rate-only fit. There were no failed starts in the independent panel and no probe gains above $10^{-5}$. Four fixed-uniform fits and one fit from each combined prior selected the exact nested candidate.

For weak combined regularization, the average contrast spread among near-best candidates was 13.9 ms versus 7.3 ms for adaptive MLE. The weak combined gamma fit had a 55.0 ms contrast spread among candidates within one objective unit. Their trial allocation probabilities differed by as much as 0.97. Nearby objective values permitted substantively different cognitive and latent estimates, even when fitted estimates performed well in aggregate. [Independent fit details](../../../results/regularization/analysis/independent-fits.csv) · [Aggregate metrics](../../../results/regularization/analysis/independent-aggregate.csv) · Trial allocation (`m42-analysis/independent-trial-allocation.csv`, review archive) · Start diagnostics (`m42-analysis/independent-starts.csv`, review archive) · [Paired comparisons figure](../../../results/regularization/analysis/independent-panel.pdf)

## Prior configurations for replication

Carry forward adaptive MLE and Beta(1,9) rate-only as principal comparators. Weak rate shrinkage retained genuine early and high-rate gamma classifications on this panel, while some false late allocations persisted. Carry forward Beta(1,9) with the location and scale priors when the task supplies an independent reason to discourage late or highly concentrated guesses. It removed late and floor-hitting components in the original pilot and preserved most of the unregularized gamma performance under high contamination in the independent panel. Keep moderate and strong shrinkage as sensitivity analyses. The substantial-overlap and higher-rate examples show why a prior that performs well on clean trials needs separate assessment of true-guess recovery. This recommendation is for the next replicated analysis. It does not change the independent analysis plan.

## Limitations and validation

Each scenario contributes one training dataset. The original pilot shares random draws across contamination scenarios at the same contrast. The independent panel adds genuine holdout scoring and new draws, but cannot establish reproducible method rankings, false-positive rates, or power. The joint model assumes one contaminant RT shape and equal probabilities for its two choices. With overlapping RT and choice distributions, the data can leave cognitive contrasts and latent allocations only weakly identified. A light penalty may leave near-equivalent fits across distinct components. Shape regularization can move bias from latent classification to DDM parameters. Plug-in held-out likelihood evaluates predictions at the selected parameter values. Trial posterior allocations and start-to-start differences contain no posterior uncertainty over parameters.

The Powell budget and coordinate probes expose some numerical issues and leave coupled or distant alternatives unresolved. RT density interpolation and the moving non-decision-time support can introduce local irregularity. The weighted DDM step in MAP-EM inherits the support restriction from Milestone 4.1, and effective counts near machine precision can contribute negligible changes in its rate update. A selected nested fit is a boundary candidate, with the contaminant shape determined by the prior convention and no empirical information about it. Counts above the 0.5 classification threshold describe allocation at that threshold. Statistical detection is reserved for the independently calibrated replicated design.

The full suite passed 65 tests. The 11 targeted tests exercised normalized prior densities, analytical rate and shape updates, endpoint behavior, equality with the legacy flat-prior search, nested selection, phase separation, MAP-EM monotonicity, and interruption recovery. Full test log (`m42-logs/full-tests.log`, review archive) · Targeted test log (`m42-logs/targeted-tests.log`, review archive) · Preservation audit (`m42-logs/preservation.log`, review archive)

An independent numerical replay verified all 50 nested inequalities and all 195 completed fit records, including per-start observed likelihood and prior values for adaptive fits, paired data and recorded holdout scores. Resumption preserved all 195 checkpoint files byte for byte. Numerical verification (`m42-logs/verification.log`, review archive) · Main original replay (`m42-logs/original-resume-checksums.log`, review archive) · Independent and supplemental replay (`m42-logs/panel-and-supplement-resume-checksums.log`, review archive)

## Reproduction

From the private workspace, use the existing interpreter and retain the numerical-thread settings recorded in the checkpoints. Running the same plan and output root resumes interrupted starts and reuses completed cells.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/srv/project/.venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=. /srv/project/.venv/bin/python -B m42-analysis/cross_initialize.py 5
/srv/project/.venv/bin/python -B -m ddm_project.adaptive_study m42-config/original-pilot.json m42-original --workers 10
/srv/project/.venv/bin/python -B -m ddm_project.adaptive_study m42-config/original-pilot-combined-weak.json m42-extra --workers 4
/srv/project/.venv/bin/python -B -m ddm_project.adaptive_study m42-config/independent-panel.json m42-independent --workers 10
PYTHONPATH=. /srv/project/.venv/bin/python -B m42-analysis/summarize.py
PYTHONPATH=. /srv/project/.venv/bin/python -B m42-analysis/verify.py
```
