# Milestone 4.4 empirical methods

## Source and selected observations

The starting adaptive implementation is the local Milestone 4.3 copy. The shared repository was at revision `470511f31eee6b0916e00419ce55a7e4f6d7cd80` and its tracked working tree was clean at inspection. The shared Milestone 4.3 and local 4.3 Python sources matched before the extension. The current Dutilh implementation resides in shared Milestone 3. It differs from the Dutilh code inherited in Milestone 4.3 and contains direct fits with across-trial variability. A private copy of the current code, checkpoints, null summaries, and paper is in `historical` (review archive). The stage-4.3 plan, archive hash, original source hashes, and shared revision are recorded in [manifests](../../../experiments/empirical_analysis/manifests). The shared repository and Python environment were read-only. The fit checkpoints record Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, and PyDDM 0.9.0.

The raw CSV has 56,097 rows. The current loader selects `ease == 1` and `bias == "no"`, the hard, unbiased motion-discrimination subset. All 20 participants (IDs 1–20) have trials in both instruction conditions. Instruction code `sa == 1` is speed and `sa == 2` is accuracy. Choice is 1 for correct and 0 for error. Every retained correctness value equals `stim == resp`. RT is stored in seconds and enters the likelihood in seconds. We multiply RT contrasts and displayed quantiles by 1,000 where the unit is milliseconds.

The selection retains 15,572 observations (9,348 speed and 6,224 accuracy), with 465–468 speed trials and 308–312 accuracy trials per participant. The selected fields have no missing values, and every retained RT is finite and strictly positive. The observed range is 54 ms to 3,028 ms. The primary analysis has no lower or upper cutoff. Every point has a stable ID based on its row in the source CSV and a separate session trial number. [Counts and observed RT summaries](../../../experiments/empirical_analysis/manifests/trial-counts.csv)

| Historical estimator | Historical observations and fit |
|---|---|
| EZ | All selected trials. Fit by condition using accuracy and the mean and sample variance of correct RTs. |
| Ordinary MLE | All selected trials. Shared-drift and separate-drift checkpoints are kept. |
| EZ and MLE trims | Historical 200 ms and 250 ms cutoffs retain RTs at or above the threshold. The main comparison uses the 250 ms MLE cutoff, which excludes 115 observations from full-data training. |
| Narrow uniform EM | Window 150–250 ms. Historical analysis also excluded 11 observations below 150 ms, all under speed instructions. |
| Broad uniform EM | Window 1–300 ms. All selected trials. Historical shared-drift and free-drift estimates are preserved. |
| Broad direct uniform mixture | Window 1–300 ms. All selected trials. It uses the historical direct Powell implementation and starts. |
| Across-trial variability | Historical ordinary and broad mixture fits use all selected trials. The mixture with variability is the paper comparator. |

The numerical audit replays the 260 historical fits against the current loader and archived estimators. It checks the participant set, window, observation counts, cutoffs, objectives or EZ moments, and the historical direct bounds. Historical free-drift EM and MLE were fitted by condition. Splitting was valid for those models because neither had a fitted shape shared across conditions. Historical fits remain identified as archived. Newly fitted fixed-uniform models maximize the observed-data likelihood with the Milestone 4.3 search and include all selected observations even when they lie outside the narrow window. Historical replay (`logs/historical-replay.csv`, review archive)

The observations, trial counts, fold assignments, and manifest were written before fitting and made read-only. The manifest pins the raw CSV, codebook, observations, assignments, source snapshot, and design by SHA-256. The CSV checksum matches the original shared loader's pinned value and the raw CSV in the local Milestone 4.3 workspace. Running the freezer again verifies byte equality. [Empirical manifest](../../../experiments/empirical_analysis/manifests/empirical.json) · [Observations](../../../experiments/empirical_analysis/manifests/observations.csv) · [Fold assignments](../../../experiments/empirical_analysis/manifests/folds.csv)

## Model and fitting

The midpoint DDM uses unit diffusion noise, total boundary separations ($a_S, a_A$), and nonnegative shifts ($t_{0S}, t_{0A}$). The joint RT/correctness density comes from the analytic first-passage densities, interpolated on the unchanged 1 ms, 16 s decision-time grid. The numerical likelihood retains exact zeros. All fits use the frozen Milestone 4.3 cognitive bounds. The ordinary DDM's $t_0$ support is constrained by the fastest training RT. The fixed mixture's $t_0$ support is constrained by the fastest RT outside its window. A uniform component contributes equal probabilities of a correct and an error choice and is zero outside its fixed window.

The adaptive model is
$$
p(t,y\mid c)=(1-\pi_c)\,p_{\mathrm{DDM}}(t,y\mid c)
+\pi_c\,\operatorname{LogNormal}(t;\mu,\sigma)/2.
$$

The two conditions share the lognormal shape within each participant. Each condition has separate boundary, non-decision time, and mixing weight, regardless of the drift specification. The free-drift model adds one bounded drift coordinate and estimates the full mixture jointly. The original speed and accuracy drift bounds are both −4 to 4, both boundary ranges are 0.25 to 2.5, and both non-decision-time ranges are 0 to 0.8 seconds. The rate bounds are 0 to 0.5, the fitted log location is bounded by log(0.05) to log(0.8), and log scale by 0.08 to 1.0. EZ is native condition-specific. Its separate moment-based drift estimates need no shared-drift counterpart.

Unregularized adaptive MLE maximizes the observed log likelihood. Rate MAP adds independent Beta(1,9) kernels for the two rates. Combined MAP adds the same rate kernels and Normal kernels on $\mu$ and $\sigma$, with centers log(0.25) and 0.35 and standard deviations 0.4 and 0.15, respectively. The existing finite box truncates these priors. Optimization omits additive normalization constants. Rate, location, and scale priors use the same parameters as Milestone 4.3. [Frozen simulation plan](../../../experiments/adaptive_mixture/replicated/plan.json) · [Empirical design](../../../experiments/empirical_analysis/design.json)

The ordinary reference uses the original scaled two-start bounded Powell procedure with `xtol = 1e-5`, `ftol = 1e-9`, and at most 100 iterations. The trimmed fit uses the same procedure on retained training observations. Fixed and adaptive mixtures use the Milestone 4.3 three-start search and endpoint checks with `xtol = 1e-6`, `ftol = 1e-10`, and at most 100 iterations per start. The free-drift starts duplicate the initial shared drift in the new coordinate. A mixture can select the same-training-data ordinary DDM with both rates exactly zero. The nested shape is the prior mode for each configuration. We prefer the nested candidate on objective ties within $10^{-7}$. We retain finite candidates with unsuccessful optimizer termination and record complete failures. Raw MAP objectives compare candidates within the same prior configuration. Contrast differences and observed likelihoods can be compared across prior configurations.

The historical variability model uses normal across-trial drift variability with shared standard deviation `sv` and uniform across-trial non-decision-time variability with shared width `st0`. The displayed $t_0$ is the lower endpoint of the uniform interval. Because `st0` is shared, the difference of those endpoints equals the difference of means. This model has a shared drift, the broad uniform component, and its own documented initialization and numerical integration. Its archived estimate is an external model comparison within the same participant population. [Archived variability implementation](../../../ddm_project/dutilh.py) · Current paper (`historical/paper-main.tex`, review archive)

## Preflight and fit checkpoints

The smallest and largest participant IDs (1 and 20) define the preflight. Numerical checks compare new ordinary and trimmed likelihoods with historical fits for these participants, verify finite objective replay and joint mass, and check the shared model against the free model with the drift coordinates set equal. The audit also checks exact nested likelihood and posterior values. Every completed checkpoint has a hash and verifies its identity on reuse. The adaptive checkpoints are written atomically after initialization and every start. Other fits checkpoint at method completion. A per-dataset lock serializes writers, and the identity binds the observations, fit configuration, interpreter, versions, thread settings, source files, and ordinary reference. A resumed run keeps verified completed candidates. The runtime logs record CPU-heavy search stages, checkpoint reuse, and whole-job wall time. The full numerical replay evaluates selected likelihoods and posterior probabilities against the frozen observations. The drift-objective table flags free-drift selections below the feasible shared-drift objective. Such gaps measure the limits of the two independent searches. The cross-prior diagnostic evaluates each selected adaptive candidate under the target estimator's prior on identical training rows. All diagnostic evaluations leave the prespecified selections in place. Preflight logs (`logs`, review archive)

## Participant-level inference and model interpretation

All contrasts are accuracy minus speed. Group means, medians, sample standard deviations, and positive counts use the participant as the unit. Pointwise percentile intervals use 10,000 participant-bootstrap resamples with the frozen seed. Each pairwise comparison resamples aligned participants with both estimates. The tables give group mean and median intervals and paired mean and median intervals. A paired median summarizes the within-participant differences. Participant resampling describes uncertainty in the group summary. Within-participant estimation uncertainty remains outside that bootstrap. Positive prevalence is descriptive.

Posterior allocations use the exact fitted joint mixture. In the inherited trim checkpoint, the allocation field records the training exclusion indicator. We report the posterior mean, the count above 0.5, and the correct/error composition for each participant and condition. The RT-bin table describes the posterior distribution by observed RT and correctness. The fitted lognormal quantiles are conditional on an active component and remain empty when both weights are zero. As descriptive rules, a late median is at or above the median observed RT of a condition, and concentration at the hard scale floor is recorded separately. Rank correlations relate the proportion of speed responses below 250 ms to the change in a participant's non-decision-time contrast relative to matched ordinary MLE.

Identifiability tables preserve all starts and exact nested candidates, including finite nonconverged results. The main candidate range uses fits within one objective unit of the selected solution under the same method and drift specification. Separate columns include improving coordinate probes and label their origin. These ranges describe the search and may miss other solutions. The two illustrative participants are the lower median of the shared adaptive-MLE contrast and the largest absolute difference between shared adaptive MLE and combined MAP. The objective slices vary pairs of speed $t_0$, speed contamination rate, and lognormal location while holding the other coordinates fixed. The fixed-nuisance slices and one-unit contours describe local objective geometry.

## Prediction

We stratify three folds within each participant and instruction condition, permuting source rows with a NumPy generator seeded by the frozen fold seed, participant ID, and condition index. Folds are assigned cyclically after permutation. Each held-out condition sample contains at least 102 observations, and the corresponding training sample contains at least 205. All primary CV models use shared drift. Each estimator uses only its training rows. In particular, 250 ms trimming acts exclusively on the training rows, and the resulting ordinary DDM is scored on every held-out RT and response. The CV prediction target is additional trials from a participant already observed in the training folds. The variability extension refits the archived `mix_wide_var` implementation and its original initializations on the same training folds, then scores its joint RT/correctness density on the full held-out fold.

Predictive scores are sums of joint RT/correctness log densities. A zero contributes exactly −∞. An unsuccessful fit with a finite selected candidate is scored normally. A complete fit failure receives a separate unresolved status. The fold and participant tables record both. Per-observation means are reported for finite full scores. Pairwise comparisons also summarize score differences on the exact intersection of observations with finite density under both methods. Those subsets can differ across model pairs, and the exact supportive and zero-density counts remain alongside these conditional comparisons. The paired bootstrap uses participant summaries. EZ contributes only moment-based parameters.

## Reproduction

Run from `~/ddm-milestone-4-4`. Commands use the existing shared interpreter, cap the three numerical thread variables at one, and use at most eight processes for fitting.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/srv/project/.venv/bin/python
"$PY" -B -m empirical.data
"$PY" -B -m unittest discover -s tests -v
"$PY" -B -m empirical.audit historical
"$PY" -B -m empirical.fit preflight --workers 4
bash empirical/stages.sh 8
```

The variability comparator uses the original code on the frozen folds. Its timing check used fold 1 for participants 1 and 20. The measured 46.79 and 168.06 worker seconds made a complete predictive comparison feasible.

```bash
"$PY" -B -m empirical.legacy_cv pilot --workers 2
"$PY" -B -m empirical.legacy_cv fit --workers 7
"$PY" -B -m empirical.legacy_cv audit
"$PY" -B -m empirical.report cv
"$PY" -B -m empirical.figures cv
"$PY" -B -m empirical.delivery
```

The staged runner verifies preflight and its restart, completes and audits the full-data fit grid, writes summary tables, runs and audits predictive CV, and renders PDF and PNG figures. Run individual phases with `empirical.fit`, `empirical.audit`, `empirical.report`, and `empirical.figures`. Use the same source and manifests to resume. The full-data and predictive checkpoints are under `runs` (review archive). The complete delivery audit checks the full-data grid, held-out trial coverage, posterior row counts, and figure files. Delivery audit (`logs/delivery-verification.json`, review archive)

## Earlier participant-calibrated null simulations

The team's original null generated trials from each participant's broad free-drift EM fit with equal non-decision times and retained fitted boundary differences. Its nominal generator hard-coded the broad-window form. The second null generated trials from each participant's broad uniform mixture with drift and non-decision-time variability and fitted the same archived methods. The paper's −1.4 ms null mean comes from the latter experiment. These simulations establish behavior conditional on their source fits and generating models. [Original null results](../../../results/empirical_analysis/historical/ordinary_null/null_summary.csv) · [Variability null results](../../../results/empirical_analysis/historical/variability_null/null_summary.csv)
