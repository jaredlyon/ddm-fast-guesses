# Milestone 2 · Fast-guess contamination and EM

## Run the tests and pilot

```bash
cd ~/ddm-milestone-1
OPENBLAS_NUM_THREADS=1 ~/project/.venv/bin/python -B -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 ~/project/.venv/bin/python -B -m ddm_project.mixture_experiments \
  --seed 275 --repetitions 5 --n-per-condition 500 > mixture_pilot.json
```

## Interfaces

- `contaminate_trials(trials, rng, rates=(.05, 0), window=FAST_WINDOW)`
  makes independent Bernoulli replacement draws within each condition. It
  returns an observed table in input row order and a separate row-aligned
  `is_guess` mask. Rates can also be supplied by condition name. The windows
  are 150–250 ms for `FAST_WINDOW` and 330–500 ms for `OVERLAP_WINDOW`.
- `MixtureLikelihood(trials, window, settings)` evaluates joint RT/choice
  log densities, their sum, and guess posterior probabilities. The uniform
  component has density `1 / (2 * window_width)` for each choice within the
  window. A trial impossible under both components has log density
  `-inf` and an undefined posterior.
- `fit_weighted_ddm(likelihood, weights, initial, bounds)` uses the baseline
  interpolated DDM likelihood with one weight per row. Only strictly
  positive weights constrain onset and horizon coverage. Zero-weight rows
  contribute zero to the objective. If the broad Powell search loses
  likelihood, a local coordinate sweep keeps only moves that improve
  the weighted objective. This is a generalized EM update.
- `fit_em(trials, window, settings, bounds, ...)` runs two positive-rate
  starts and one zero-rate start by default. Its result retains each start,
  ending parameters and rates, observed log-likelihood history, and status.
  The initial likelihood precedes the iteration history. The default cap
  is 200 iterations per start. The selected fit has the highest finite
  likelihood, and a failure at that start is flagged even when an
  alternative start converged.
- `fit_direct(trials, window, settings, bounds)` runs independent bounded
  Powell searches over the same observed-data mixture likelihood for
  cross-checking. All rate tuples follow speed, accuracy order.

The pilot passes each identical contaminated table to EZ, standard MLE, and
EM. The known window is supplied to mixture estimators. The label mask is
used after fitting to evaluate realized rates and posterior assignments.
The DDM component uses unit diffusion noise, midpoint start, shared drift,
condition-specific total boundary separations, and continuous shifts on
the baseline 1 ms decision-time grid.
The JSON retains parameter estimates, timings, optimizer statuses, and
per-start EM histories. Signed bias is estimate minus truth. Parameter
summaries use successful fits, and runtime summaries include all attempts
at fitting each dataset.

## Automated tests

All 20 tests passed in 187.971 s, including all 12 Milestone 1 tests. The new tests
cover reproducible replacement, zero contamination, structural zeros,
fractional weights and posteriors, the local coordinate retry, optimizer
failure statuses, and
direct-likelihood agreement. A weighted-optimizer regression puts zero
weight on a 150 ms row and an out-of-horizon row. The EM regression puts
an exact 150 ms trial in a contaminated dataset, checks a recovered speed
t₀ within 20 ms of 300 ms, and verifies that the trial has guess posterior 1.

## Pilot results

Seed 275, five replicates per scenario, 500 trials per condition per
replicate. All pilot datasets used the 150–250 ms window and generating
guess rates of 5% in speed and 0% in accuracy.

| Scenario | Method | Δt₀ bias / RMSE (ms) | Speed t₀ bias / RMSE (ms) | Δa bias / RMSE | Failures / 5 | Mean fit (s) |
|---|---|---:|---:|---:|---:|---:|
| 0 ms | EZ | +29.435 / 35.316 | -15.561 / 18.073 | -0.045 / 0.059 | 0 | 0.001 |
| 0 ms | Standard MLE | +172.599 / 172.646 | -171.615 / 171.656 | -0.470 / 0.471 | 0 | 11.881 |
| 0 ms | Mixture EM | -0.504 / 5.241 | +0.534 / 3.573 | -0.001 / 0.046 | 0 | 66.073 |
| +40 ms | EZ | +18.700 / 29.378 | -15.003 / 18.060 | +0.001 / 0.049 | 0 | 0.001 |
| +40 ms | Standard MLE | +171.669 / 171.672 | -173.506 / 173.613 | -0.430 / 0.430 | 0 | 10.541 |
| +40 ms | Mixture EM | -2.825 / 6.871 | +0.145 / 1.947 | +0.030 / 0.043 | 0 | 63.023 |

Δt₀ and Δa are accuracy minus speed. The true boundary difference is
0.45. Bias and RMSE for every estimated parameter, median and maximum
runtimes, and per-dataset results are in `mixture_pilot.json`. These are
wall-clock measurements from the private workspace. The test suite was
running during part of the pilot.

| Scenario | Mean fitted speed rate | Mean fitted accuracy rate | Realized mean speed rate | Speed rate bias / RMSE (pp) |
|---|---:|---:|---:|---:|
| 0 ms | 4.32% | 0.00% | 4.32% | -0.680 / 1.163 |
| +40 ms | 4.96% | 0.00% | 4.96% | -0.040 / 0.237 |

## Convergence and likelihood cross-checks

- **0 ms.** 15/15 EM starts converged. Finite starts logged 2–9 iterations, with minimum likelihood step +0. On replicate 1, direct minus EM log likelihood was +2.9e-07 (36.09 s for direct optimization).
  Every planted guess received posterior probability 1 and every ordinary trial received 0 in this scenario.
  Zero-rate starts finished 182.0–218.2 log-likelihood units below the selected fits.
- **+40 ms.** 15/15 EM starts converged. Finite starts logged 2–10 iterations, with minimum likelihood step +0. On replicate 1, direct minus EM log likelihood was -1.45e-06 (29.95 s for direct optimization).
  Every planted guess received posterior probability 1 and every ordinary trial received 0 in this scenario.
  Zero-rate starts finished 194.8–225.3 log-likelihood units below the selected fits.
- **Zero contamination.** 3/3 starts converged. Minimum likelihood step +0. EM estimated speed/accuracy rates 0.00%/0.00%, Δt₀ 34.33 ms, and Δa 0.431. The comparator's log likelihood minus EM was -4.02e-08. Runtime was 24.34 s for EM and 14.53 s for the comparator.
- **Overlapping window.** 1/3 starts converged. Minimum likelihood step +0. EM estimated speed/accuracy rates 2.64%/0.00%, Δt₀ 34.21 ms, and Δa 0.434. The comparator's log likelihood minus EM was +0.0332. Runtime was 359.47 s for EM and 69.54 s for the comparator.
  The realized speed guess rate was 4.60%. 384 ordinary trials fell inside the window. Mean guess posterior was 0.053 for planted guesses and 0.012 for ordinary trials.
  Selected fit status was `weighted DDM optimizer failed: retained incumbent after objective loss of 5.45858e-05`.
  Failed start statuses were weighted DDM optimizer failed: retained incumbent after objective loss of 5.45858e-05, weighted DDM optimizer failed: retained incumbent after objective loss of 5.68283e-05.

- **Overlap continuation with the local retry.** The pilot above used the
  original weighted optimizer. Resuming its best overlap start with the
  coordinate sweep enabled converged after 99 additional
  iterations (242.71 s). The smallest likelihood step was
  +9.94e-06. Direct minus resumed EM log likelihood was
  +0.000217. Fitted speed and accuracy
  guess rates were 1.72% and 0.00%. Mean guess posterior was
  0.035 for planted guesses and
  0.008 for ordinary trials.

Across the ten contaminated datasets, EM speed t₀ ranged from 296.4 to 304.8 ms and exceeded the minimum observed speed RT in every fit. Standard MLE constrained speed t₀ below that minimum.

## Limits and full benchmark design

- The pilot has five replicates per generating scenario. Use more replicates to
  quantify Monte Carlo uncertainty for bias, RMSE, and failure rates. Compare
  estimators within matched datasets and report uncertainty for differences.
- Include clean, disjoint, and overlapping cases at several guess rates and
  trial counts. Add misspecified guess windows to measure sensitivity to
  treating the uniform window and equal-choice probabilities as known.
- Report per-start likelihood gaps, iteration limits, and runtime distributions,
  especially for overlap. Use direct likelihood comparisons on a prespecified
  subset and rerun flagged fits with additional diverse starts. Multistart
  local optimization offers no global-optimality guarantee.
- Keep label-based posterior evaluation separate from estimation. Report
  convergence failures alongside recovery summaries, plus rate error against
  both the generating and realized replacement rates.
