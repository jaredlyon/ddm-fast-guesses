# Milestone 4 — Adaptive contaminant DDM

See [source provenance](SOURCE.md), [the pilot report](PILOT_REPORT.md),
[individual fits](../../../results/adaptive_mixture/pilot/fits.csv), [contrast summaries](../../../results/adaptive_mixture/pilot/summary.csv),
[fixed-nuisance likelihood slices](../../../results/adaptive_mixture/pilot/fixed_nuisance_slices.csv) and
automated test results (`tests.log`, review archive). The per-cell JSON checkpoints contain the
observations, row-aligned truth labels, fitted posteriors, per-start results and
optimizer diagnostics.

## Interface

```python
from ddm_project.adaptive_mixture import AdaptiveBounds, AdaptiveLikelihood, fit_em, fit_direct

fit = fit_em(trials, bounds=AdaptiveBounds(), max_iterations=200)
if fit.best is not None:
    run = fit.best
    print(run.success, run.status, run.log_likelihood)
    print(run.estimate.ddm, run.estimate.rates, run.estimate.guess.median)
    p_ddm, p_guess = AdaptiveLikelihood(trials).responsibilities(run.estimate)
```

The DataFrame uses `condition` (speed or accuracy), `rt_s` (positive seconds)
and `choice` (1 correct or 0 error), with both conditions required. Rate
tuples follow speed, accuracy order. `DDMParameters` retains shared drift,
condition-specific total boundary separation and condition-specific non-decision
time. Contrasts are accuracy minus speed. `starts` optionally takes an iterable
of `AdaptiveParameters` within the bounds. Default starts combine three
observed RT quantile initializations with positive rates and a range of
contaminant locations and scales. Custom fixed-zero rates in both conditions
use the existing standard MLE with default starts. In that case the returned
lognormal is a placeholder. When both rates vanish the data likelihood has no
dependence on either contaminant parameter.

`fit.best` selects the highest finite likelihood, so it may carry an iteration
limit or optimizer failure status. `fit.attempts` contains all starts and their
final estimates, likelihood histories, distribution-update statuses and one
weighted-optimizer result per attempted step. `fit_direct` independently
searches the observed objective via bounded Powell from the same default starts
and checks coordinate endpoints of its solutions. Both are local searches.

`adaptive_simulation.generate` returns `(observations, labels, metadata)`.
A `GuessGenerator` takes uniform endpoints in seconds, lognormal log-location
and log-scale, or gamma shape and scale in seconds. It replaces trials with
independent condition-specific Bernoulli draws and uses fair binary guesses.
Replay passes the saved seed, parameters, counts, rates, distribution and solver
settings back to `generate` in the recorded library versions.

## Likelihood and generalized EM

For trial $i$ in condition $c$, with joint DDM density $f_i$, RT $t_i$,
and lognormal RT density $h(t_i, \mu, \sigma)$,

```text
P(t_i, choice_i | c) = (1 - pi_c) f_i + pi_c h(t_i; mu, sigma)/2
d_i = log(1 - pi_c) + log(f_i)
g_i = log(pi_c) + log(h(t_i; mu, sigma)) - log(2)
l_i = logaddexp(d_i, g_i)
u_i = exp(d_i - l_i)
w_i = exp(g_i - l_i)
```

The factor of one-half gives normalization over the two choices. The original
DDM interpolation and structural zeros are preserved. Computing both posteriors
directly avoids cancellation for the smaller one. Values below floating-point
range can still underflow.

The expected complete log likelihood splits into three terms. For the rates,
the term in condition $c$ is $\sum_{i\in c}[w_i\log\pi_c +
(1-w_i)\log(1-\pi_c)]$. Its concavity gives the mean responsibility projected
onto the rate interval. The DDM term is $\sum_i u_i\log f_i$ and uses
the existing weighted DDM optimizer. The lognormal term, after dropping
constants and the Jacobian terms independent of the parameters, is

```text
x_i = log(t_i in seconds), W = sum(w_i)
Q = -W log(sigma) - sum(w_i (x_i - mu)^2)/(2 sigma^2).
```

For $W>0$, the unconstrained location is the weighted mean of $x_i$
and the scale is the weighted population standard deviation. For every fixed
positive scale, the location that minimizes squared residuals on the box is the
clipped weighted mean. With that location fixed, differentiating with respect
to scale gives a unique positive maximum at the root mean square residual,
or the lower scale endpoint if the residual vanishes. Clip this **recomputed**
scale to its interval. Independently clipping the unconstrained location and
scale would generally give a different objective when the location hits its
bound. We retain the prior lognormal when the effective count is at most
$10^{-10}$. If the count is exactly zero, every location and scale has the
same weighted objective. Retaining the prior value also preserves the weighted
objective in the negligible case.

The procedure is generalized EM because the weighted DDM step seeks a local
improvement and may retain the incumbent or use a coordinate sweep. Candidate
iterations are checked against the observed likelihood. The tolerance for
numerical decreases is $10^{-7}$ by default. A fit that exhausts its iteration
budget reports that status separately from convergence. The observed objective
is local and piecewise smooth. Any trial with positive DDM responsibility
constrains the weighted update to retain positive DDM density for that trial.
Consequently EM can approach a different optimum from one found by direct
search, which can cross those support changes.

## Bounds and interpretation

The defaults inherit the legacy DDM bounds and constrain each guess rate to
0–50%, the median to 50–800 ms and the log-scale standard deviation to
0.08–1.0. These bounds target a minority fast-response component while allowing
substantial overlap and right skew. The upper median exceeds the usual
fast-guess range to let diagnostics reveal whether the model absorbs slower
ordinary responses. It is a bound on the median, with positive density allowed
throughout $t>0$. The scale floor enforces a coefficient of variation of at
least 8.0%, about 18 ms of dispersion around a 225 ms median. The floor is a
regularity assumption, and rate, median and scale bounds should be included in
sensitivity analyses. A fit on the floor can still be driven by one or a few
trials.

The estimator maximizes the likelihood **subject to constraints**, without a
penalty term. With an unrestricted `sigma`, centering the lognormal at one
observed log RT and taking `sigma` toward zero can make its density there
arbitrarily high while the ordinary DDM provides density elsewhere. The
bounds prevent this point-collapse path. They do not give an interpretation to
the estimated mixture when the components are weakly identified.

The log-location `mu` and log-scale `sigma` parameterize a normal distribution
on log-RT. On the original scale in seconds, median = exp(mu), mean =
exp(mu + sigma²/2), and SD = mean × sqrt(exp(sigma²) − 1).

## Reproduce

Run from this directory using the existing environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/srv/project/.venv/bin/python -m unittest discover -s tests -v
/srv/project/.venv/bin/python -m ddm_project.adaptive_pilot separated 0 --direct
/srv/project/.venv/bin/python -m ddm_project.adaptive_report --slices
sha256sum -c SOURCE.sha256
```

A pilot command fits one named cell (`clean`, `separated`, `partial`,
`greater`, `lognormal`, or `gamma`, with contrast `0` or `40` ms).
Use `--output` to select a new checkpoint directory. Repeated commands in the
Repeat `--method` to run selected estimators. Use `--max-iterations` with
a fresh output directory for a shorter or longer adaptive fit.
same directory check the observation hash and resume missing fits. To compare
changed settings use a new output directory. Run at most one writer per cell.
