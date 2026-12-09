# Methods and Results

## Methods

### Model and estimation

We modeled the joint distribution of response choice and response time (RT) with a midpoint-start drift-diffusion model (DDM). Evidence follows dX = v dt + dW between symmetric absorbing boundaries separated by a; the diffusion noise scale is fixed to unity. RT is the boundary hitting time plus non-decision time t₀. Boundary separation represents response caution. Our contrasts are Δt₀ = t₀,accuracy − t₀,speed and Δa = a_accuracy − a_speed; positive values indicate larger accuracy-condition parameters.

EZ estimates each condition separately from response accuracy and the mean and variance of correct RTs, following Wagenmakers, van der Maas, and Grasman. Standard maximum likelihood (MLE) fits trial-level joint choice/RT densities with shared drift v and condition-specific a and t₀. Because a DDM assigns no mass before t₀, the standard fit constrains each condition's t₀ strictly below its fastest retained RT. The fixed-window mixture adds a condition-specific guess probability π: p(RT,choice) = (1 − π) f_DDM(RT,choice) + π g(RT,choice), where g is uniform over the specified RT window and assigns equal probability to either choice. Generalized expectation-maximization (EM) alternates guess posterior weights, rate updates, and numerical weighted-DDM optimization. The window is supplied, not estimated. Bounded multistart optimization retains the best finite likelihood and reports the selected fit's convergence status; local optimization does not guarantee a global maximum.

Analytical decision-time densities were evaluated on a 1 ms grid with a 16 s horizon and interpolated continuous t₀ shifts. The proposal's improvement criterion was reduced false detection and Δt₀ bias under contamination while retaining similar power to standard MLE; the null false-positive rate must be considered when interpreting apparent power.

Trimming baselines discard RTs strictly below 200 or 250 ms in both conditions before fitting EZ or standard MLE. They fit the ordinary, untruncated likelihood to retained trials, without a truncation-normalization correction. Free-drift MLE and EM allow v, a, and t₀ (and π for EM) to vary by condition. They fit conditions separately through the existing shared-drift estimator using duplicated condition labels, retaining the condition-matched estimates. Free-drift EM initializes both duplicated slots with the boundary start appropriate to that condition. This is a sensitivity analysis of the shared-drift restriction, not a different generating model.

The proposal connects the contamination mechanism to Ratcliff and Tuerlinckx's contaminant modeling, and uses the Dutilh dot-motion data as a secondary check. Smith and Lilburn's time-varying-diffusion interpretation provides an alternative account of fast errors; the empirical comparison below cannot identify that mechanism or prove the fitted uniform component represents actual guesses.

### Simulation design and calibration

The main factorial crossed trials per condition (100 or 400), nominal speed-condition guess probability (0% or 5%), and true Δt₀ (0 or +40 ms). Accuracy trials were uncontaminated. Drift was 1.5; boundary separations were 1 for speed and 1.45 for accuracy (true Δa = 0.45). Speed t₀ was 300 ms, and accuracy t₀ was shifted by the designated contrast. Each cell contained 100 independently seeded datasets. Independent Bernoulli replacements selected guesses, with random choices and uniform RTs over 150–250 ms; realized contamination rates therefore varied. Every estimator received the same observed table within a dataset, although trimming changed its retained subset.

The straddle study used the same trial-count and true-contrast levels, nominal speed-only contamination, and 100 datasets per cell, widening the guess window to 150–350 ms so guesses could overlap genuine responses. EM was supplied the true study-specific window. This is a correctly specified-window test, not a test of window estimation. Calibration and evaluation have distinct hashed dataset identifiers and random streams. Each method and trial count used 100 independent clean, zero-contrast calibration datasets. Its detection threshold was the linearly interpolated empirical 95th percentile of |Δt₀| among successful calibration fits. A detection required strict absolute exceedance. The straddle fits reused these clean main-study cutoffs; neither contaminated evaluation nor empirical data set a cutoff.

A separate exploratory robustness study used 100 trials per condition, its own 100 clean null calibration datasets (independent master seed), and 10 datasets per cell at true Δt₀ of 0 and +40 ms. It had three contamination scenarios, each at a 5% guess rate:

- **Late guesses:** speed-only guesses uniform over 330–500 ms, inside the range of genuine responses. EM was given this window.
- **Misspecified window:** speed-only guesses generated over 150–250 ms, but EM was told 170–270 ms.
- **Equal contamination:** 150–250 ms guesses in both conditions.

Every estimator, including the trimmed and free-drift variants, was fitted to the same 160 datasets. With 10 datasets per cell, a 1-in-10 false-positive rate has a 95% Wilson interval of 2–40%, so this study detects only large differences.

### Outcomes and empirical data

False-positive rate is the detection fraction under the true null; power is the fraction under the positive contrast. Signed bias is mean estimate minus truth, and RMSE is the square root of mean squared error, for both Δt₀ and Δa. Inferential summaries exclude failed fits; attempted, successful, and failed counts remain visible in the tables. Detection intervals are 95% Wilson Monte Carlo intervals conditional on the estimated cutoff; they do not include calibration uncertainty. Finite calibration samples and selection on fit success can shift clean evaluation rates away from the nominal tail probability. Paired changes in absolute Δt₀ error use jointly successful fits and are defined as EM minus comparator; negative values favor EM. Failure imbalance can make complete-case comparisons selective.

We used the public trial-level Dutilh factorial data from [OSF](https://osf.io/download/ktmhu/), with the source hash pinned by the loader. We retained hard, unbiased trials (`ease == hard`, `bias == no`), mapped speed/accuracy instructions and correct/error responses, and retained slow responses. This subset contained 15,572 trials from 20 participants. Standard MLE, untrimmed EZ, and wide-window EM used all subset trials. The narrow empirical EM discarded RTs below 150 ms because its 150–250 ms guess component cannot explain them; wide-window EM instead used 1–300 ms on all trials. The trimming rules were otherwise unchanged. Consequently, comparisons across preprocessing variants are not same-data likelihood comparisons.

Empirical intervals are 95% Student t intervals across participants, not simulation detection decisions. Fit checks compare predicted and observed accuracy and the 10, 30, 50, 70, and 90th correct/error RT percentiles, using each estimator's retained data. Quantile checks require at least 10 responses of the corresponding choice class. Mean absolute errors average check rows equally, not individual trials. EZ's fitted accuracy is a moment identity, not an independent goodness-of-fit success. These are in-sample descriptive checks, and trimming alters their targets.

For the participant-calibrated null, each participant's free-drift wide-window EM fit supplied condition-specific drifts, boundaries, guess rates, and original condition counts. We set both t₀ values to their fitted average, preserving other parameters, and generated 10 datasets per participant, replacing guesses uniformly over the wide window. All estimators were refitted. Null means first average successful replicates within participant, then average those participant means with equal participant weight. Their t intervals use participants, not simulation replicates, as independent units. This is a fitted-model parametric diagnostic, not an independent confirmation: its generating assumptions deliberately favor the wide-window mixture, and fitted-parameter uncertainty is not propagated.

To test whether missing across-trial variability explains the remaining empirical contrast, we fitted three further models to the Dutilh data by maximizing the observed likelihood directly with bounded multistart Powell search, without EM:

- **The wide-window mixture itself, fitted directly.** Same likelihood and 1–300 ms window as wide-window EM; it shows whether EM reached the likelihood maximum.
- **Standard MLE with across-trial variability.** Drift is drawn per trial from N(v, sv²), with the decision density integrated analytically over drift. Non-decision time is drawn uniformly from [t₀, t₀ + st0], with t₀ the condition-specific lower edge. sv and st0 are shared across conditions, so Δt₀ is the difference in mean non-decision time.
- **The wide-window mixture with the same sv and st0.** Its starts derive from the direct mixture fit, so it can only gain likelihood.

A second participant-calibrated null used each participant's variability-mixture fit with the two lower t₀ edges set to their average. It generated 5 datasets per participant by sampling the fitted choice/RT density on the 1 ms grid, then replaced trials with uniform 1–300 ms guesses at the fitted rates. Wide-window EM, the direct mixture, and the variability mixture were refitted.

## Results

### Main study: a few early responses distort standard likelihood fits

[Table A](tables/detection.md) gives detection counts, cutoffs, conditional intervals, and failures for the main and straddle studies, including clean controls. [Table B](tables/recovery.md) gives contaminated-null Δt₀ and Δa bias/RMSE and paired absolute-error changes. [Figure A](figures/detection.png) shows contaminated-cell false positives and power, with conditional Wilson intervals and a dashed nominal-error reference; n denotes trials per condition. [Figure B](figures/recovery.png) shows contaminated-null Δt₀ bias and RMSE without uncertainty bars. Vector versions are [Figure A PDF](figures/detection.pdf) and [Figure B PDF](figures/recovery.pdf).

In Table B, blank paired-error entries denote EM's self-comparison. In the empirical figures, EM denotes the narrow window and EM wide the wider window; the free-drift suffix permits condition-specific drift. Figure C intervals quantify between-participant t uncertainty after averaging null replicates within participant. Figure D averages unweighted in-sample quantile discrepancies; preprocessing variants target different retained RT distributions.

In contaminated main-study nulls, standard MLE's Δt₀ bias was +172.3 and +175.1 ms at the smaller and larger trial counts, with false-positive rates of 100% and 100%. Its Δa bias was -0.448 and -0.447, nearly erasing the generating caution contrast. EM's Δt₀ biases were +1.6 and -0.7 ms, with false-positive rates 10% and 5%; corresponding Δa biases were -0.005 and +0.005. Its positive-contrast powers were 81% and 100%. The untrimmed EZ biases were +13.7 and +15.4 ms, smaller than MLE's but accompanied by greater RMSE than EM (Table B). A high detection rate for biased MLE is not evidence of useful power when its null false-positive rate is equally high.

### Why trimming matches EM in the separated-window design

All main-study guesses fall below 250 ms, whereas genuine responses begin only after the generating non-decision time of 300 ms. The 250 ms trim therefore removes precisely the guesses, without dropping genuine trials. In this separated-support setting the mixture can assign early trials entirely to the guess component; its remaining DDM likelihood is the trimmed likelihood up to mixture-weight terms. Numerical optimization need not give identical parameter values, but the largest absolute difference between EM and 250 ms-trimmed MLE *cell-mean Δt₀ biases* across main-study cells was 0.025 ms, with identical cellwise detection counts. This is an approximate numerical equivalence, not a universal advantage of mixture modeling over trimming.

The 200 ms trim left later guesses in the sample: its MLE false-positive rates were 93% and 100%. Thus the original separated-window experiment supports contamination sensitivity of standard MLE, but cannot establish superiority of EM over an appropriately placed conventional trim. The observed small-sample EM false-positive excess was also present with 250 ms trimming; it is not specific to mixture fitting.

### Straddle study: guesses later than the cutoff defeat a 250 ms trim

With the wider guess window, 250 ms-trimmed MLE retained the guesses between 250 and 350 ms. At the smaller and larger trial counts, its null Δt₀ biases were +43.7 and +55.2 ms, and false-positive rates were 69% and 100%. EM reduced biases to +3.2 and +1.0 ms and false positives to 6% and 4%, while retaining powers of 82% and 100%. 250 ms-trimmed EZ also had low null bias, but powers of only 11% and 59%. There was 1 failed EM fit across 400 attempts. Results therefore favor the correctly specified mixture over these fixed trims, not over every possible trimming or contaminant model. Raising a trim into the overlap region would also discard genuine responses.

### Free drift: simulation conclusions persist

Allowing condition-specific drift did not remove the standard-likelihood artifact. For example, in the larger contaminated main-study null, shared/free-drift MLE biases were +175.1 / +174.0 ms, whereas shared/free-drift EM biases were -0.73 / -0.71 ms. Across calibration, main, and straddle datasets, 1400 of 1400 free-drift EM fits succeeded. Full detection and boundary recovery results remain in Tables A–B; this sensitivity check is under a shared-drift generating model and does not establish equivalence of the estimators for arbitrary datasets.

### Robustness: each method needs its cutoff or window to cover the guesses

| Scenario (true Δt₀ = 0, n = 100) | Standard MLE | MLE, 250 ms trim | Fixed-window EM | EZ |
|---|---:|---:|---:|---:|
| Misspecified EM window (guesses 150–250 ms, EM told 170–270 ms) | +166.7 ms, 10/10 | +7.5 ms, 1/10 | +97.5 ms, 5/10 | +32.3 ms, 1/10 |
| Equal contamination (150–250 ms guesses in both conditions) | −33.7 ms, 6/10 | −2.3 ms, 0/10 | −2.3 ms, 0/10 | −11.2 ms, 1/10 |
| Late guesses (330–500 ms, speed only) | +1.6 ms, 1/10 | +1.6 ms, 1/10 | +11.5 ms, 2/10 | −15.5 ms, 2/10 |

Entries are Δt₀ bias and false detections, from `benchmark_robustness/summary.csv`.

**Misspecified window: the trim beats EM.** When the assumed window excluded guesses between 150 and 170 ms, EM had to assign those trials to the DDM, and its speed t₀ collapsed as standard MLE's does: +97.5 ms bias and 5 of 10 false detections. The 250 ms trim still removed every guess (+7.5 ms, 1 of 10). At +40 ms the trim kept 8 of 10 detections with +1.8 ms bias, whereas EM's 10 of 10 detections came with +110.2 ms bias. Free-drift EM behaved the same (+97.2 ms, 5 of 10).

**Equal contamination: the trim and EM agree again.** With guesses below 250 ms in both conditions, the 250 ms trim and EM gave the same bias (−2.3 ms) and the same detections. Standard MLE was biased negative (−33.7 ms), because guesses now lowered both conditions' t₀ and the accuracy condition's further.

**Late guesses: nothing to trim and little bias to correct.** Guesses at 330–500 ms lie inside the genuine RT range. No trim removed any of them, so both trims reproduced standard MLE exactly, and standard MLE was nearly unbiased (+1.6 ms). EM with the correct window was not better (+11.5 ms, 2 of 10), and the difference is within Monte Carlo error at this replication count.

Taken together with the main and straddle studies, neither approach dominates. A 250 ms trim fails when guesses extend beyond the cutoff (straddle). Fixed-window EM fails when guesses fall outside its assumed window (misspecified). Each works when its cutoff or window covers the guesses.

### Dutilh estimates and descriptive fit quality

[Table C](tables/dutilh.md) gives all empirical estimators, participant intervals, fit quality, and calibrated-null comparisons. [Figure C](figures/dutilh_null.png) ([PDF](figures/dutilh_null.pdf)) compares real and null means; [Figure D](figures/fit_quality.png) ([PDF](figures/fit_quality.pdf)) displays correct/error quantile errors. All 200 real-data fits succeeded, with 0 flagged boundary hits under the implemented boundary-separation and drift checks (not an exhaustive check of every parameter constraint). There were 12 participants with speed RTs below 250 ms. The mean Δt₀ was +27.2 ms for EZ, +126.2 ms for standard MLE, +83.4 ms for 250 ms-trimmed MLE, +88.1 ms for narrow-window EM, and +73.7 ms for wide-window EM. Free drift changed the MLE and wide-window EM means to +125.1 and +72.3 ms, respectively. The wide-window shared-drift EM participant interval was [46.8, 100.7] ms, while EZ's was [-8.1, 62.5] ms.

The MLE-minus-wide-EM contrast correlated with each participant's number of fast speed responses (Spearman ρ = 0.70, p = 0.0006). Participant 3 had 69 such responses: standard MLE estimated +186.1 ms, wide EM +23.8 ms, and 250 ms-trimmed MLE -4.5 ms. This association is consistent with fastest-RT sensitivity, but is not proof that all early human responses were guesses or that the mixture identifies a causal non-decision-time effect.

Correct-RT quantile MAE was 27.7 ms for EZ, 72.4 ms for standard MLE, 56.1 ms for wide EM, and 53.7 ms for free-drift wide EM. Error-RT quantile MAEs for EZ and wide EM were 79.5 and 72.5 ms. Thus mixture fitting improved on standard MLE's correct-RT fit but did not uniformly outperform EZ across descriptive targets. Residual quantile discrepancies caution against treating a positive fitted t₀ contrast as a uniquely identified psychological explanation.

### Participant-calibrated null versus real data

The calibrated null reproduced much of the standard-MLE artifact: its mean was +176.9 ms, exceeding the real-data mean. 250 ms-trimmed MLE retained a null mean of +24.0 ms. In contrast, shared/free-drift wide EM had null means of +4.3 / +3.1 ms, compared with real means of +73.7 / +72.3 ms; their real-minus-null gaps were +69.4 / +69.3 ms. Across estimators, 3 of 2,000 null fits failed, with failures confined to narrow EM, wide EM, and free-drift wide EM (one each). Summaries condition on successful replicates.

These results do not support explaining the remaining wide-mixture human contrast solely by uniform fast guesses or unequal condition drifts within this fitted-model null. They leave genuine non-decision differences and other model misspecification unresolved. In particular, the null uses a fitted uniform guess distribution that need not resemble the human contaminant distribution and is correctly specified for the wide-mixture estimator by construction. The real-minus-null gaps are descriptive contrasts, not a calibrated hypothesis test or a guarantee of physiological interpretation.

### Direct likelihood maximization and across-trial variability

| Dutilh estimator | Real mean Δt₀ (ms) [95% CI] | Correct / error RT quantile MAE (ms) | Variability-null mean Δt₀ (ms) [95% CI] |
|---|---|---|---|
| EZ | +27.2 [−8.1, 62.5] | 27.7 / 79.5 | |
| Wide-window EM | +73.7 [46.8, 100.7] | 56.1 / 72.5 | +18.5 [10.6, 26.5] |
| Wide-window mixture, direct likelihood | +54.9 [29.1, 80.8] | 51.4 / 71.6 | +15.3 [7.6, 23.0] |
| Standard MLE + sv + st0 | +87.4 [58.6, 116.2] | 26.1 / 51.4 | |
| Wide-window mixture + sv + st0 | +57.2 [33.8, 80.6] | 21.6 / 48.6 | −1.4 [−4.4, 1.6] |

Sources: `dutilh_results/summary.csv` and `dutilh_var_null/null_summary.csv`. All 60 real-data and 300 null fits succeeded.

**EM did not reach the mixture's likelihood maximum.** The direct fit maximizes the identical likelihood; Haesung's mixture-likelihood code returns the same values at both solutions. It found a higher likelihood than wide-window EM for 15 of 20 participants, by 1.1 to 22.1 log-likelihood units, and tied for the rest. In 14 of those 15, EM had stopped with a lower speed t₀. The mean Δt₀ fell from +73.7 to +54.9 ms. This matches a known property of the generalized EM update: once early trials carry positive DDM weight, the weighted M-step cannot move t₀ above them.

**Across-trial variability improved the fit markedly but left Δt₀ in place.**

- Adding sv and st0 raised the mixture's log-likelihood by a median of 75 units for two extra parameters.
- Correct-RT quantile error fell from 51.4 to 21.6 ms, below EZ's 27.7 ms.
- Error-RT quantile error fell from 71.6 to 48.6 ms.
- The mean Δt₀ stayed at +57.2 ms, with an interval excluding zero.

**The variability null separates the explanations.** On data generated from each participant's variability fit with equal t₀:

- The no-variability mixture reported a spurious +15.3 ms (direct) or +18.5 ms (EM). So missing variability does inflate Δt₀, but only modestly.
- The variability mixture was unbiased (−1.4 ms), yet estimated +57.2 ms on the real data.

Within this model family, about 59 ms of the Dutilh speed–accuracy difference in mean non-decision time is not attributable to fast guesses, unequal drifts, or missing drift and non-decision variability. The model family is: shared sv and st0, no starting-point variability, fixed boundaries, and uniform guesses.

Several alternatives remain untested: condition-specific st0, collapsing or time-varying boundaries (Smith and Lilburn), and non-uniform contaminant distributions. Participant 6's sv estimate lay on its upper bound.
