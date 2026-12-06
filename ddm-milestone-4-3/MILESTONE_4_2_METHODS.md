# Milestone 4.2 methods

## Joint likelihood and MAP

Each row is an RT $t_i>0$, a binary choice $y_i$, and an observed condition $c_i$ (speed or accuracy). Let $d_i(θ)$ be the validated joint DDM density with shared drift, condition-specific boundary separations, and condition-specific non-decision times. The contaminant has equal choice probabilities and one shared lognormal RT distribution. The existing implementation evaluates

$$
g_i(μ,σ)=\frac{1}{2t_iσ\sqrt{2π}}\exp\left[-\frac{(\log(t_i/1\,\mathrm{s})-μ)^2}{2σ^2}\right],\qquad
\ell(θ,π,μ,σ)=\sum_i\log\{(1-π_{c_i})d_i(θ)+π_{c_i}g_i(μ,σ)\}.
$$

The summands use log-space addition. A zero-weight component contributes zero density. If its weight is exactly zero, it also receives posterior allocation zero wherever the total density is positive. An observation can have zero DDM density before its fitted onset and still contribute finite mixture likelihood.

The estimator maximizes $J=\ell+\log p(π,μ,σ)$ in the original box. The DDM coordinates have a flat prior kernel. The reported $\ell$ uses the original observation model, the log prior measures the penalty, and $J$ ranks candidates within a given prior configuration. Kernel values omit constants independent of the fitted coordinates. A constant shift in one prior leaves its maximizer unchanged. Normalizing the contaminant prior supplies a probability density on its bounded coordinates. The flat DDM density would add an additional common constant of $-\sum_j \log(U_j-L_j)$ for the five fixed DDM intervals.

MAP maximizes posterior density with respect to the stated parameter coordinates. Penalized maximum likelihood maximizes the same numerical criterion when the penalty is the log prior up to constants. A penalty can also be chosen without a probability model. Full Bayesian inference integrates over the resulting posterior, for example to quantify uncertainty or compute a posterior predictive distribution. The fitted trial probabilities in this study are $P(z_i=1\mid t_i,y_i,c_i,\widehat{θ},\widehat π,\widehat μ,\widehat σ)$, conditional on point estimates. Their variation across starts is a search diagnostic. MAP objective differences across distinct priors give neither likelihood ratios nor integrated model evidence.

## Prespecified priors and coordinates

Rates are independent a priori, with the same Beta shape in both conditions in the main study. The density is defined on the actual rate $π_c$, with the Beta distribution conditioned on each hard interval $[L_c,U_c]$, usually $[0,.5]$. This differs from evaluating a Beta density at $π_c/.5$. For a nondegenerate interval the normalized log density is

$$
(α-1)\log π_c+(β-1)\log(1-π_c)
-\log B(α,β)-\log\{I_{U_c}(α,β)-I_{L_c}(α,β)\}.
$$

$I_x$ is the regularized incomplete beta function. A rate fixed by the box has a point-mass prior with log contribution zero at the fixed value. The file records the unnormalized kernel by default. When $α=1$, the $\log π_c$ term vanishes, including at zero. For the four prespecified shapes the original box gives the following truncated means and modes.

| Rate prior | Truncated mean | Mode | Role |
| --- | ---: | --- | --- |
| Beta(1,1) | 25.00% | Flat | Unregularized reference |
| Beta(1,9) | 9.91% | 0% | Weak shrinkage |
| Beta(1,19) | 5.00% | 0% | Moderate shrinkage |
| Beta(1,39) | 2.50% | 0% | Strong shrinkage |

The mean is a property of the prior distribution. The mode at zero and the derivative $-(β-1)/(1-π_c)$ describe the effect of these priors on a MAP optimizer. A continuous Beta prior assigns zero point probability to the exact zero-rate submodel.

The original bounds on contaminant shape are $μ\in[\log .05,\log .8]$ and $σ\in[.08,1]$. The location-only configuration uses a truncated Normal on $μ$ centered at $\log .250$ with SD 0.40. A 0.40 increase in $μ$ multiplies the median RT by about 1.49. This uses the conventional 250 ms trim as a task-scale anchor and gives overlapping responses nonzero density. The scale-only configuration uses a truncated Normal on $σ$ centered at 0.35 with SD 0.15. $σ$ is the dimensionless standard deviation of log RT. The scale penalty changes by 1.62 log units from 0.35 to the 0.08 floor, allowing the data to support a tight component. The combined configurations apply both shape priors with Beta(1,19) or Beta(1,9). The second combination reuses the weak rate prior to vary rate shrinkage while holding shape shrinkage fixed. Both combinations were frozen before independent data generation and use the same values across datasets. Truth labels, realized rates, and generating shape parameters contribute to simulation diagnostics after fitting.

Each Normal penalty is $-(x-m)^2/(2s^2)$ on its fitted coordinate. Normalized densities use the Normal density divided by $Φ((U-m)/s)-Φ((L-m)/s)$. A shape coordinate with an absent prior uses the uniform kernel. The transformation to the contaminant RT median $m_t=\exp μ$ in seconds induces density $p_{m_t}(m_t)=p_μ(\log m_t)/m_t$. The transformation $ν=\log σ$ induces $p_ν(ν)=p_σ(e^ν)e^ν$. No coordinate transformation is needed in the implemented priors. The lognormal RT density already includes its own $1/t_i$ factor. A MAP mode can change under reparameterization of the density.

## Regularized EM and direct optimization

In the E-step, the expectation $w_i=E[z_i\mid t_i,y_i,c_i,\text{current parameters}]$ equals $π_{c_i}g_i/[(1-π_{c_i})d_i+π_{c_i}g_i]$. At fixed responsibilities, the expected log joint is the sum of a weighted DDM term, two rate terms, and the weighted contaminant-shape term with its priors. Zero weights omit their complete-data log-density terms.

Let $G_c=\sum_{i:c_i=c} w_i$ and $D_c=\sum_{i:c_i=c}(1-w_i)$. Dropping constants, the rate term is

$$
Q_c(π_c)=(G_c+α_c-1)\log π_c+(D_c+β_c-1)\log(1-π_c).
$$

Write the two coefficients as $A,B$. With both positive, $Q'_c=A/π_c-B/(1-π_c)$ vanishes at $A/(A+B)$ and $Q''_c=-A/π_c^2-B/(1-π_c)^2<0$. Clip that maximizer to $[L_c,U_c]$ and include exact endpoint values. For other signs, evaluate the endpoints directly. With both coefficients negative the interior stationary point is a minimum. A lone zero coefficient makes the term monotone unless both are zero, in which case it is flat and the incumbent is retained. Negative coefficients can make the endpoint value $+\infty$. The analytical rate solver handles these limits. The joint fitting routine rejects a singular prior on a reachable free endpoint because a finite optimizer result cannot represent its unbounded density. In this study $α=1$, so $π_c^{new}=G_c/(G_c+D_c+β-1)$, clipped to the permitted range, with exact zero when $G_c=0$. A zero-rate EM iterate is absorbing for these rate priors.

For shape, define $W=\sum_i w_i$, $S(μ)=\sum_i w_i(\log(t_i/1\,\mathrm{s})-μ)^2$. The shape objective is $-W\log σ-S(μ)/(2σ^2)$ plus the two shape kernels. At fixed $σ$ under a Normal location prior of mean $m_μ$ and SD $s_μ$, the bounded update clips

$$
μ^{new}=\frac{σ^{-2}\sum_i w_i\log(t_i/1\,\mathrm{s})+s_μ^{-2}m_μ}
{σ^{-2}W+s_μ^{-2}}
$$

to the location box. A flat prior gives the weighted mean when $W>0$. At fixed $μ$ and with a flat scale prior, the clipped update is $\sqrt{S/W}$. For a Normal scale prior of mean $m_σ$ and SD $s_σ$, the stationary scales are the admissible real roots of

$$
σ^4-m_σσ^3+Ws_σ^2σ^2-Ss_σ^2=0.
$$

The update compares the roots, incumbent, and box endpoints on the original conditional objective. With $W=0$, shape coordinates move to their prior modes or retain their incumbent on flat coordinates. The weighted DDM block retains an improving candidate from the existing weighted fitter. The optional generalized MAP-EM implementation performs one conditional shape sweep per E-step and accepts a step only when the observed MAP objective does not decrease. A tiny positive DDM responsibility can restrict that fitter’s onset search, as observed in Milestone 4.1.

The main search uses the three legacy adaptive starts and the existing scaled Powell budget (`xtol=1e-6`, `ftol=1e-10`, 100 iterations per start), followed by exact coordinate endpoint checks. The optimizer reports its termination status separately from a multi-scale coordinate probe. The probe tries three offset sizes, both directions, interval endpoints, and points at early RT support transitions in the two onset coordinates. An improvement above $10^{-5}$ objective units flags a remaining search opportunity. Directions that couple coordinates, other basins, and likelihood interpolation effects limit the diagnostic. The within-fit comparison includes all finite starts and the exact nested candidate within one objective unit of the selected fit. It records parameter and trial allocation ranges. Shape ranges use active components only.

For direct use, construct a `MixturePrior` and call `fit_map(trials, prior=prior)`. The `MAPFit` exposes the selected attempt, all search attempts, the nested candidate, and the selection status. Use `method="em"` and `em_options={"max_iterations": 25}` for the optional comparator. Its per-start objective history is kept in the fit and checkpoint.

### Nested candidate and failures

The ordinary DDM reference fits the same observations, settings, and DDM bounds, then embeds exact rates $(0,0)$. Its contaminant shape coordinates are placed at prior modes, with box midpoints for flat directions. This profiles the full MAP criterion on the nested submodel even though the likelihood is constant in shape there. When both zero rates are allowed and the nested objective is finite, select the nested candidate if it is within $10^{-7}$ objective units of the best finite adaptive candidate or if every adaptive candidate is nonfinite. Retain the adaptive incumbent and both status records. Otherwise use the best finite adaptive candidate, even if it stopped early, and report that status. If every eligible candidate is nonfinite, record a failure. The fixed uniform baseline uses the same nested selection rule on its observed likelihood. Zero-rate output alone gives no statistical evidence for or against contamination.

### Phase and checkpoint identity

New simulation plans specify `calibration_scenarios` and `evaluation_scenarios` independently. Calibration scenarios are clean and have zero non-decision-time contrast. The deterministic seed includes the phase, scenario index, and replicate. Fresh held-out trials use a separate seed domain. The old shared scenario field remains readable for historical plans. The independent diagnostic plan sets calibration replicates to zero because it is an exploratory evaluation panel. Future replicated work estimates thresholds using separate simulations.

Each fit checkpoint records the configuration, source and environment provenance, simulation or frozen data specification, labels and observations, imported fit identity where relevant, and complete starts. A per-cell file lock serializes concurrent execution. Atomic replacement after each start allows an interrupted cell to reuse completed starts. Source, package or numeric-thread changes and data, configuration or imported fit changes trigger an identity mismatch on existing checkpoints. Keep the original run configuration and interpreter settings to resume. Use a new output directory for a revised source snapshot. The five sensitivity repairs have a separate content-hashed cache of warm starts and preserve the historical results.
