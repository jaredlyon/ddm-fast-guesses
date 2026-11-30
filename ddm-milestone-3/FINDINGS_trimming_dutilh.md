# Findings: RT trimming, overlapping guesses, free drift, and the Dutilh data

Δt₀ is accuracy minus speed non-decision time. Detection thresholds are each method's 95th percentile of |Δt₀| on the clean null calibration datasets (Haesung's procedure). All numbers come from `benchmark_initial/summary.csv`, `benchmark_robustness/summary.csv`, `dutilh_results/summary.csv` and `dutilh_null/null_summary.csv`.

## Methods added

| Method | What it does |
|---|---|
| `ez_trim200`, `mle_trim200`, `ez_trim250`, `mle_trim250` | Drop every response faster than 200 or 250 ms in both conditions, then fit EZ or standard MLE |
| `mle_freev`, `em_freev` | Drift, boundary and t₀ (and guess rate) free in each condition. The conditions then share no parameter, so each condition is fitted alone by copying its trials into both slots of the existing shared-drift estimator. `em_freev` starts both slots at the boundary EM uses for that condition (1.0 for speed data, 1.45 for accuracy data) |
| Dutilh only: `em` | Mixture EM with the 150–250 ms window; responses under 150 ms dropped as anticipations |
| Dutilh only: `em_wide`, `em_wide_freev` | Mixture EM with a 1–300 ms window on all trials |

## 1. Haesung's design: trimming at 250 ms equals EM

With 5% guesses at 150–250 ms in the speed condition and a true Δt₀ of 0:

| n per condition | Method | Bias (ms) | False positives |
|---:|---|---:|---:|
| 100 | Standard MLE | +172.3 | 100% |
| 100 | MLE, trim 200 | +109.4 | 93% |
| 100 | MLE, trim 250 | +1.6 | 10% |
| 100 | Mixture EM | +1.6 | 10% |
| 400 | Standard MLE | +175.1 | 100% |
| 400 | MLE, trim 200 | +118.8 | 100% |
| 400 | MLE, trim 250 | −0.7 | 5% |
| 400 | Mixture EM | −0.7 | 5% |

Every simulated guess is under 250 ms and every genuine response is over 300 ms, so a 250 ms cutoff removes exactly the guesses. MLE trimmed at 250 ms matches EM to within 0.03 ms of bias in every cell, with identical detection counts, including power at +40 ms (81% at n = 100, 100% at n = 400). **This design cannot show EM beating a conventional trim.** The 10% false-positive rate at n = 100 is shared by trimming, so it reflects the threshold and the 100 repetitions, not EM.

## 2. Overlapping guesses (150–350 ms): EM beats trimming

About 5% of genuine speed responses fall under 350 ms, so the guesses overlap them. EM is given the true 150–350 ms window.

| n per condition | Method | Bias at 0 ms | False positives | Power at +40 ms |
|---:|---|---:|---:|---:|
| 100 | Standard MLE | +140.3 | 96% | 100% |
| 100 | MLE, trim 250 | +43.7 | 69% | 97% |
| 100 | Mixture EM | +3.2 | 6% | 82% |
| 100 | EZ, trim 250 | +5.4 | 6% | 11% |
| 400 | Standard MLE | +159.6 | 100% | 100% |
| 400 | MLE, trim 250 | +55.2 | 100% | 100% |
| 400 | Mixture EM | +1.0 | 4% | 100% |
| 400 | EZ, trim 250 | +4.3 | 10% | 59% |

Trimming must either leave guesses in or cut genuine responses, and a 250 ms cutoff leaves the 250–350 ms guesses in. EM keeps nominal false positives and full power. EZ has low bias but little power. 1 of 400 EM fits failed (iteration limit).

## 3. Free drift changes nothing in the simulation

The simulation generates one shared drift. Free-drift MLE and EM track their shared-drift versions closely in every cell (e.g. main, n = 400, 5% guesses, 0 ms: EM −0.73 vs free-drift EM −0.71 ms; MLE +175.1 vs +174.0 ms), with almost the same thresholds (EM 15.0 vs 15.1 ms at n = 400). All 1,400 free-drift EM fits succeeded.

**Starting values.** The first version of `em_freev` used EM's default starts, which put the speed boundary (1.0) in the slot that also held the copied accuracy trials. For 22 of 1,400 simulation fits and 43 of 200 null fits, a slow accuracy response then had zero density at every start ("no finite EM start"), or the fit hit the iteration limit. Starting both slots at the condition's own boundary fixed all of them. Every `em_freev` and `em_wide_freev` fit, and the whole null simulation, was rerun with the fixed code. Changing the starts sometimes moves EM to a different local optimum. On the real data, the speed-condition log-likelihood got worse for participants 13 (−9.7) and 18 (−3.7) and better for participant 6 (+10.2); no participant's Δt₀ moved more than 0.8 ms. Simulation fits moved by at most 0.01 in log-likelihood.

## 4. Haesung's robustness study, with the trimmed and free-drift methods added

Haesung's finished robustness run (160 datasets, n = 100 per condition, its own 100 clean calibration datasets, 10 repetitions per cell) was imported unchanged and extended in place with the six methods above. All 960 new fits succeeded; his 480 original fits and all 160 datasets are byte-identical to the imported commit. With 10 repetitions per cell, rate intervals are wide (Wilson 95% for 1/10 is 2–40%), so only large differences count.

| Scenario (5% guesses, true Δt₀ = 0) | Standard MLE | MLE, trim 250 | Mixture EM |
|---|---:|---:|---:|
| Guesses 150–250 ms, EM told 170–270 ms (misspecified window) | +166.7 ms, 100% | **+7.5 ms, 10%** | +97.5 ms, 50% |
| Guesses 150–250 ms in both conditions (equal contamination) | −33.7 ms, 60% | −2.3 ms, 0% | −2.3 ms, 0% |
| Guesses 330–500 ms (inside the genuine RT range) | +1.6 ms, 10% | +1.6 ms, 10% | +11.5 ms, 20% |

Each entry is bias and false-positive rate.

- **Misspecified window: trimming beats EM.** Guesses between 150 and 170 ms fall outside EM's assumed window, so EM has to give them to the DDM and t₀ collapses as it does for standard MLE. A 250 ms trim still removes every guess. At +40 ms, trim250 keeps 80% power (bias +1.8 ms); EM detects 100% only because its bias is +110 ms. Free-drift EM is the same (+97.2 ms, 50%). EM is only as good as its assumed window.
- **Equal contamination: trim250 ≡ EM again** (−2.3 ms, 0% at Δ0; 80% power at +40). Standard MLE is now biased negative: the guesses pull both conditions' t₀ down, and the accuracy one further.
- **Guesses at 330–500 ms: nothing to trim, and little to fix.** These guesses sit inside the genuine RT range, so every trim equals plain MLE, and MLE is barely biased. EM with the correct 330–500 ms window does slightly worse (+11.5 vs +1.6 ms; 20% vs 10% false positives, intervals overlapping).

## 5. Dutilh et al. (2019) data

Hard, unbiased trials; 20 participants; 200 fits, 0 failures, none at a parameter bound.

| Method | Mean Δt₀ (ms) | 95% CI | Δt₀ > 0 | Correct-RT quantile error (ms) |
|---|---:|---|---:|---:|
| EZ | +27.2 | −8 to +62 | 14/20 | 28 |
| Standard MLE | +126.2 | +92 to +160 | 20/20 | 72 |
| MLE, trim 250 | +83.4 | +54 to +113 | 19/20 | 61 |
| EM, 150–250 ms | +88.1 | +59 to +118 | 20/20 | 61 |
| EM, 1–300 ms | +73.7 | +47 to +101 | 20/20 | 56 |
| MLE, free drift | +125.1 | +91 to +159 | 20/20 | 70 |
| EM 1–300 ms, free drift | +72.3 | +45 to +100 | 19/20 | 54 |

- **Fast guesses inflate standard MLE on real data.** MLE minus wide-window EM correlates with each participant's count of speed responses under 250 ms (Spearman ρ = 0.70, p = 0.0006). Participant 3 (69 such responses): MLE +186, EM +24, MLE trimmed at 250 −5 ms.
- **Freeing the drift barely moves anything** (MLE 126 → 125, wide EM 74 → 72 ms), so the shared-drift assumption doesn't explain the likelihood methods' positive Δt₀.

## 6. Null simulation calibrated to each participant

Each participant was simulated 10 times from their own free-drift, wide-window EM fit, with t₀ set equal across conditions (a true null) and guesses at their fitted rates, uniform over 1–300 ms.

| Method | Null mean Δt₀ (ms) | Real mean Δt₀ (ms) | Real − null |
|---|---:|---:|---:|
| EZ | +9.8 | +27.2 | +17 |
| Standard MLE | +176.9 | +126.2 | −51 |
| MLE, trim 250 | +24.0 | +83.4 | +59 |
| EM, 1–300 ms | +4.3 | +73.7 | +69 |
| EM 1–300 ms, free drift | +3.1 | +72.3 | +69 |

- **The ~+70 ms that wide-window EM finds on real data is not an artifact of fast guesses or of drift differences between conditions:** with both of those present and no true difference, the same estimator returns +4 ms. Either there is a real t₀ difference in these data, or some other misspecification shared by all likelihood fits (the model has no across-trial variability, and its RT quantile fit is clearly worse than EZ's). This simulation can't separate those two explanations.
- Standard MLE is worse on the null than on the real data because uniform 1–300 ms guesses include some responses faster than any in the real data. The null's guess distribution is the fitted model's, not the real one, which also favours `em_wide` (correctly specified by construction).
- 3 of 2,000 null fits failed, all on one dataset (participant 11, repetition 8): Haesung's `em` and `em_wide`, plus the speed half of `em_wide_freev`, all with "no finite EM start". That's a limit of EM's starting values on that dataset, not of the free-drift code.

## Claims that hold and claims that don't

- Holds: standard MLE with the fastest-RT cap is badly biased by a few fast guesses, in simulation and in real data.
- Holds: trimming at 250 ms fixes it only when the guesses stay faster than every genuine response. When guesses overlap genuine responses, EM keeps nominal error rates and trimming doesn't.
- Holds: when EM's assumed window misses some guesses, EM fails like standard MLE (+97 ms, 50% false positives) and a 250 ms trim doesn't (+7.5 ms, 10%). Neither method wins everywhere; each needs its cutoff or window to cover the guesses.
- Doesn't hold: "EM beats standard trimming" from Haesung's original design alone.
- Doesn't hold: "the Dutilh t₀ difference is a fast-guess artifact". After modeling the guesses, a difference of about +70 ms remains, and the null simulation says guesses and free drifts don't produce it.

## Reproduce

```
cd /srv/project/ddm-milestone-3
python -B -m ddm_project.benchmark initial_config.json --allow-large-run --extend --jobs 12
python -B -m ddm_project.benchmark robustness_config.json --allow-large-run --extend --jobs 12
python -B -m ddm_project.benchmark_report benchmark_robustness
python -B -m ddm_project.benchmark_report benchmark_initial
python -B -m ddm_project.dutilh --jobs 12
python -B -m ddm_project.dutilh --jobs 12 --null-repetitions 10
```
