# Numerical methods

## Likelihood and data-generating model

The ordinary DDM uses midpoint start, unit diffusion scale, total boundary separation `a`, and a continuous additive non-decision shift `t0`. The fitter works with the joint density of RT and correctness. The solver uses the analytic first-passage grid at 1 ms spacing with a 16 s decision-time horizon by default. Interpolation occurs at `RT - t0`. Density is exactly zero through the onset. A trial beyond the configured decision-time horizon is an error. The solver checks integrated mass before drawing samples or evaluating a likelihood. [Implementation](../ddm_project/ddm.py)

EZ uses accuracy and moments of correct RTs within each condition. Ordinary MLE varies condition-specific separation and non-decision time, with a shared drift by default. Its onset bound is constrained by the earliest training observation in each condition. Trimming keeps observations at or above the cutoff for the fit. When evaluating predictions, every held-out outcome stays in the scoring set. [EZ](../ddm_project/ez.py) · [MLE](../ddm_project/mle.py) · [Trimming](../ddm_project/benchmark.py)

## Contaminant models and optimization

The joint mixture for condition `c` is `(1 - π_c) f_DDM(RT, choice | c) + π_c g(RT) / 2`. The uniform model sets `g` to the density on a specified RT window. The adaptive model uses a lognormal with one location and scale shared across conditions and separate rates. An empirically estimated component can overlap ordinary responses and can describe later observations. Its allocation probabilities describe the fitted model. [Uniform mixture](../ddm_project/mixture.py) · [Adaptive mixture](../ddm_project/adaptive_mixture.py)

Generalized EM alternates responsibilities and bounded weighted updates. It preserves positive weighted support and records the observed likelihood after each accepted step. The adaptive studies also compare direct bounded Powell searches and EM/Powell hybrids. The fit records distinguish termination, finite candidates, and failures. Candidate ranges and coordinate probes describe the observed search neighborhood. [Optimization diagnostics](../results/optimization/analysis/)

The replicated and empirical studies use three mixture starts and the same-training-data ordinary estimate as a feasible zero-rate candidate. MAP adds bounded rate and optional lognormal shape priors to the observed likelihood. The rate and combined primary variants use Beta(1,9) rates. Combined MAP also includes normal kernels centered at log(0.25) for log location and 0.35 for log scale, with standard deviations 0.4 and 0.15. MAP uses the prespecified tie tolerance of (10^{-7}) for the nested candidate. The frozen plans specify the exact solver settings, bounds, prior choices, convergence criteria, and seed domains. [MAP implementation](../ddm_project/regularized_mixture.py) · [Replicated plan](../experiments/adaptive_mixture/replicated/plan.json) · [Empirical design](../experiments/empirical_analysis/design.json)

## Drift and across-trial variability

The historical free-drift benchmark fits each condition through the independent doubled-table construction and retains the boundary-specific EM initialization. The adaptive empirical free-drift model fits both conditions jointly, with a separate drift coordinate for each condition and shared lognormal shape. Setting the two drift coordinates equal gives the shared-drift joint density. [Historical benchmark](../ddm_project/benchmark.py) · [Adaptive empirical methods](history/4-4/MILESTONE_4_4_METHODS.md)

The historical across-trial comparator integrates normal drift variability and uniform non-decision-time variability. It uses the original Dutilh preprocessing, broad uniform contaminant mixture, direct solver, start rules, and tail checks. Its uniform non-decision width is shared across conditions, so the difference in lower endpoints equals the difference in means. [Dutilh implementation](../ddm_project/dutilh.py)

## Calibration and inference

The fixed-window simulation design calibrates each method and trial count on its own clean null. Reported recovery and power use the frozen study groups, including separately generated overlap, straddle, and misspecification designs. The replicated adaptive benchmark calibrates each method on 200 independent clean null datasets per trial count, evaluates 20 replicates per scenario, contrast and trial count, and draws a separate held-out sample for prediction. Rate-sensitivity and the independent seven-scenario panel serve different scientific purposes and have separate records. [Experiment designs](experiments.md)

The empirical analysis uses condition-stratified, within-participant folds. Score contributions are exact joint log densities, so zero density yields −∞. The analysis stores participant and fold scores, zero counts, and paired summaries on common finite observations. Group contrast intervals use a participant bootstrap with the frozen seed and 10,000 draws. Within-participant fit uncertainty is outside the bootstrap. [Adaptive methods](history/4-4/MILESTONE_4_4_METHODS.md)
