# Milestone 4 pilot

## Design

The pilot uses one draw of 100 trials per condition for each of six generating
scenarios and two true accuracy-minus-speed non-decision contrasts (0 and
+40 ms). The DDM has drift 1.50, separation 1.00 in speed and 1.45 in accuracy,
and speed onset 300 ms. Accuracy onset is 300 or 340 ms. The contaminated
cells use 5% nominal speed replacement and 0% accuracy replacement.
Each fit uses the same observations within a cell. Cells share clean draws
and Bernoulli replacement masks across contaminant families within a contrast,
using common random numbers. The two contrasts have distinct seeds. Every
adaptive fit uses the same bounds and quantile-based starts.

The common fixed interval is 170–270 ms. Oracle fixed fits receive the
generating window in the three uniform scenarios. The lognormal and gamma
scenarios use comparable speed-side onset overlap. The two distributions
have nearly identical medians and standard deviations.

| Generating distribution | 5th / 25th / 50th / 75th / 95th percentile (ms) | Mass below speed onset | Mass below accuracy onset at 0 / +40 ms |
| --- | --- | ---: | ---: |
| Uniform 150–250 ms | 155 / 175 / 200 / 225 / 245 | 100% | 100% / 100% |
| Uniform 150–350 ms | 160 / 200 / 250 / 300 / 340 | 75% | 75% / 95% |
| Uniform 330–500 ms | 338.5 / 372.5 / 415 / 457.5 / 491.5 | 0% | 0% / 5.9% |
| Lognormal, mu = log(0.225), sigma = 0.22 | 156.7 / 194.0 / 225.0 / 261.0 / 323.1 | 90.5% | 90.5% / 97.0% |
| Gamma, shape 20, scale 0.0114 seconds | 151.1 / 191.9 / 224.2 / 260.0 / 317.8 | 91.3% | 91.3% / 97.7% |

The accuracy mass describes the generating distribution evaluated at the
accuracy onset. Accuracy trials have no replacements in this pilot. Ordinary
responses begin after the onset and typically need additional decision time.
Consequently onset mass alone understates how much of the contaminant
distribution is practically separated.

Pilot adaptive fits use at most 40 generalized EM iterations per start and a
likelihood gain tolerance of 0.0001. Runtime for fast and overlapping cells
is measured in the same existing environment, with one numeric-library thread
per process. Several independent cells run concurrently, so the measured
wall-clock times reflect host load.

## Reading the records

[Individual fit results](../../../results/adaptive_mixture/pilot/fits.csv) give signed errors and individual
parameters. [Scenario-level summaries](../../../results/adaptive_mixture/pilot/summary.csv) give the mean
signed error and RMSE across the available contrasts for each method, with
separate denominators for converged results and all finite incumbents. The
boundary contrast is in total boundary-separation units. Non-decision errors
are in milliseconds. With one repetition per contrast, each cell's signed
error is its single-draw bias estimate, and its absolute error is its
single-draw RMSE. The aggregates are descriptive. No population-level error
rates or power are estimated.

The JSON files preserve each observation, label and fitted posterior in
matching order. Classification uses posterior at least 0.5, with AUC where
both trial types occur. Trimming is scored by whether an observation was
removed. The distribution summaries and adaptive quantile errors characterize
fitted RT distributions even when there is considerable classification
uncertainty. Near-zero rates make the reported shape scientifically unstable.

## Pilot completion

All 12 datasets were generated and checkpointed. EZ, standard MLE, MLE
with 250 ms trimming, and common-window fixed EM were completed for all 12.
Oracle fixed EM completed for both separated and both partial-overlap
cells. Seven 40-iteration-budget adaptive fits completed, including
converged fits and finite iteration-limit results. The greater-overlap
0 ms shorter diagnostic is an eighth adaptive fit with a different budget.
Direct fits completed for separated 0 ms, lognormal 0 ms, and greater
overlap 0 ms.

| Scenario | Adaptive, 0 ms | Adaptive, +40 ms |
| --- | --- | --- |
| Clean | Wall-clock budget | Converged |
| Separated | Converged | Converged |
| Partial overlap | Wall-clock budget | Converged |
| Greater overlap | 12-iteration diagnostic and direct | Wall-clock budget |
| Lognormal | Iteration limit | Iteration limit |
| Gamma | Wall-clock budget | Iteration limit |

The absent greater-overlap oracle fits and the missing main adaptive
fits contribute no recovery errors to the aggregates. No larger benchmark
was run.

## Preliminary recovery and identifiability

The separated 0 ms fit recovered all five replacement trials at the 0.5
posterior cutoff with zero ordinary trials above that cutoff. It estimated
5.02% speed contamination, a 213 ms median versus the generating median
of 200 ms, and a non-decision contrast error of −6.45 ms. Its best start
converged after 36 iterations. Another converged to a distinctly different
mode, with speed onset 164 ms, speed separation 1.37, guess rate about
1.02% and the scale on its floor. That mode had a log likelihood 28.85
units lower. A third start had a similar DDM fit to the best start and a
much broader 9.34% contaminant component after 40 iterations, with a
log likelihood only 1.86 units lower. The mixture fit can therefore be
sensitive to initialization even when the ordinary and replacement RTs
are well separated in the generating process.

In the separated 0 ms fixed-nuisance slice, grid points within 2 log
likelihood units of the incumbent included speed guess rates 2.7% to 9.7%.
In the joint median/scale slice, the corresponding grid points spanned
about 190–269 ms in median and 0.106–0.397 in log-scale SD. Those ranges
describe the sampled grid and likelihood criterion. They are descriptive
and lack a confidence interval interpretation.

In the clean +40 ms dataset the estimator converged with 5.10% speed
contamination and a median of about 502 ms. The scale was on its 0.08
floor. The estimated mass was spread as fractional posterior assignments
among ordinary trials, with none reaching the 0.5 cutoff. A classifier
count alone would miss this invented component.

The lognormal generator had a 225 ms median. The adaptive incumbents fit
about 313 ms at 0 ms and 373 ms at +40 ms, with approximately 10% estimated
speed contamination in both cells (5% and 4% realized). Both winners
reached the iteration cap. They had contrast errors of −8.5 and +9.8 ms.
At the 0 ms contrast, all five guesses ranked above every ordinary trial
and exceeded the classification cutoff, yet the estimated distribution
and rate remained far from their generating values. At +40 ms the model
missed the single slowest replacement at the cutoff. The gamma +40 ms
cell was similar, with a fitted median of about 328 ms versus 224 ms,
6.15% versus 4% realized contamination, and a +9.5 ms contrast error.
These discrepancies illustrate the distinction between recovering
DDM parameters, trial labels, and the contaminant distribution.

For partial overlap at +40 ms, adaptive, common-window EM and 250 ms
trimming each had about +11.7 ms contrast error. The oracle was similar
at +11.5 ms. All four identified only the fastest of the four replacements
at their cutoff. Adaptive estimated 1% speed contamination and put the
log-scale SD on the floor. Its AUC was about 0.986, showing that ranking
the replacements above most ordinary trials can coexist with assigning
three of them almost entirely to the DDM.

For the +40 ms gamma and lognormal draws, adaptive improved on the
common fixed window in both contrasts, with non-decision contrast errors
of +9.5 and +9.8 ms versus +30.0 and +38.3 ms. The corresponding boundary
contrast errors improved from −0.177 and −0.217 to −0.123 and −0.132.
These adaptive estimates are finite incumbents at the iteration cap.
They show where adaptive support can help when a common window excludes
early observations, alongside the poor recovery of the contaminant shapes.

The adaptive fits above took roughly 8–12 minutes at 100 trials per condition.
The weighted DDM optimizer dominates the cost. A one-iteration timing in
the separated dataset took 3.9, 5.4 and 13.2 seconds across the three starts
under pilot load. Oracle fixed-window EM also took 63 and 250 seconds
in the two partial-overlap cells. Using 9–16 single-worker minutes per
complete dataset as a planning range gives 18–32 worker-hours for 120
datasets and 270–480 worker-hours for 1,800. Eight workers would take
roughly 34–60 hours for the larger grid at that rate, before contingency
for higher trial counts, slow convergence, and direct or profile fits.
Record times by scenario and sample size before relying on that projection.

## When an assumed window excluded guesses

In the separated 0 ms draw, the common fixed interval excluded the 164 ms
replacement. Its speed guess rate fell to zero and its non-decision contrast
error was +159.2 ms. Adaptive, the oracle, and 250 ms trimming recovered
the contrast with errors near −6.4 ms. The separated +40 ms draw put all
four replacements inside both fixed intervals. Adaptive and both fixed
fits then gave nearly identical contrast errors of about +10.5 ms.
This comparison isolates a practical benefit of estimating the contaminant density when
an incorrect fixed interval leaves an early response to the DDM.

In the correctly specified lognormal 0 ms dataset, direct Powell reached
a log likelihood of −13.469 versus −16.576 for the 40-iteration adaptive
incumbent. Direct estimated 5% speed guesses and reached the scale floor.
This gap shows that the capped EM fit did not reach the best solution found
by the two searches. The direct fit still provides a finite-sample
estimate at a constraint boundary. Agreement and disagreement between
the two solvers are evaluated on the same constrained objective.

Direct and EM agree within 0.000001 log likelihood units in separated
0 ms, with indistinguishable estimates. In the greater-overlap 0 ms
diagnostic, direct scored 1.88 log likelihood units above the 12-iteration
EM incumbent. It estimated 12.6% speed contamination with a median of
509 ms and scale at the floor. It classified one replacement and five
ordinary responses as guesses at the cutoff. Across these three checks,
a higher likelihood could improve the recovered rate, as in lognormal
0 ms, or favor a spurious allocation, as in greater overlap.

## Greater-overlap diagnostic

The 40-iteration greater-overlap runs reached their wall-clock budgets while
fitting the fixed-window oracle. Their earlier baselines were checkpointed.
A separate 12-iteration-per-start adaptive fit for greater overlap at 0 ms
took 367 seconds and reached the iteration limit at all three starts.
It appears as `adaptive_budget12` in the results. The best incumbent estimated
0.009% speed guess rate versus 5% realized, and 0.326% accuracy guess rate
versus zero realized. Its fitted median was about 393 ms and its scale was on
the floor. All five replacement trials stayed below the classification cutoff.
The DDM contrast error was still −7.5 ms.

A second incumbent was only 0.68 log likelihood units lower, but estimated
18.1% speed contamination and 7.5% accuracy contamination. Relative to the
winning incumbent, its speed onset rose from 301 to 347 ms and its speed boundary
fell from 0.987 to 0.963. Both ran out of iterations, so the gap compares
finite solutions with different allocations rather than established optima.
The rate, onset and boundary differences show the assignment ambiguity under
overlap, where changing the DDM onset can move early responses into the
contaminant component. The winning component's near-zero speed weight leaves
its median and scale weakly constrained by speed observations. Inspect
[the two-dimensional slices](../../../results/adaptive_mixture/pilot/fixed_nuisance_slices.png) and
[their numerical values](../../../results/adaptive_mixture/pilot/fixed_nuisance_slices.csv).

## Known limitations

The DDM uses one shared drift and a midpoint starting point. The shared
lognormal has response probability one-half for each choice. A fit may assign
high posterior guess probability to ordinary responses to compensate for
misspecification of either component. With zero rates the contaminant shape is
unidentified. With small nonzero rates it can depend on a handful of trials or
the scale floor. Uniform and gamma generating families need only be approximated
by the lognormal. A large distribution error can coexist with accurate DDM
contrasts, and a high likelihood can coexist with poor classification.

EM is sensitive to its initial allocation of early trials because a positive
weighted DDM contribution has to stay in the DDM support in the M-step. Direct
Powell searches can move across those changes, but their outputs also depend
on initialization and the interpolation grid. A successful termination is
evidence that the local stopping rule was met. The starting-point results are
needed to assess stability across modes.

Likelihood slices hold all other parameters at a particular fitted value.
They show sensitivity and trade-offs around that fit. Profile likelihoods
would reoptimize the nuisance parameters at each grid point and can reveal
other modes or wider regions. The pilot does not include profiles. All
likelihoods use the legacy numerical density and its solver horizon.

## Test verification

The unchanged legacy suites passed all 39 tests, including the benchmark
checkpoint tests and the Dutilh data loader. The final adaptive suite passed
all 8 tests. The two synthetic recovery subcases use explicit, feasible
starts and an 8-second, 2 ms solver grid with separation bounds that retain
solver normalization. They check parameter recovery and monotonicity,
and the lognormal subcase checks agreement with direct optimization of
the same likelihood. A separate zero-rate test uses the original default
solver and confirms exact agreement with the standard DDM fit.
See the test log (`tests.log`, review archive).

## Larger evaluation design for review

Start with 10 matched replicates per pilot cell at 100 trials per condition.
Time a subset at 250 and 500 trials per condition before allocating the larger
grid. A first recovery study could use six families/overlap scenarios, both
contrasts, three sample sizes (100, 250, 500) and 50 replicates per cell
(1,800 datasets). Keep the same fit comparisons and add prespecified scale-floor
and rate-bound sensitivity on a subset. Vary accuracy contamination and
condition-specific distribution mismatch in a second stage. Include direct
multistart fits on a stratified subset, prioritizing likelihood gaps, false
assignments to ordinary responses and concentrated distributions at the scale
floor. A longer EM iteration budget with successive snapshots would help
separate slow convergence from distinct optima. Report finite incumbents and
converged-only results alongside failures, and compare matched estimator errors
with Monte Carlo uncertainty by cell.

Any study of detection error requires independent calibration draws and a
separate evaluation set with enough repetitions for the desired precision.
The present recovery study makes no such claim. This design leaves the
empirical analysis out of scope.
