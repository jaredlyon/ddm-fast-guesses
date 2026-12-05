# Milestone 4.1 results

## Pilot status and observed log likelihood

| Dataset | Nested MLE | Legacy EM | Legacy Powell | Data-driven Powell | EM then Powell | Powell then EM | Matched uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean-00 | 1.710 | 2.460 | 3.222 | 2.460 | 3.222 | 2.460 | 1.710 |
| clean-40 | 6.040 | 6.548 | 10.803 | 10.803 | 6.548 | 10.803 † | 6.040 |
| greater-00 | -1.350 | -0.323 † | 0.656 | 0.652 | 0.656 † | 0.656 † | -1.350 |
| greater-40 | 3.785 | 5.341 | 8.034 | 5.341 | 5.341 | 6.911 † | 3.785 |
| lognormal-00 | -37.080 | -16.576 † | -13.469 | -13.469 | -13.480 | -13.469 | -24.659 |
| lognormal-40 | -16.880 | -4.431 † | -3.270 | -3.270 | -3.276 | -3.270 | -7.632 |
| gamma-00 | -56.709 | -17.633 † | -17.482 | -17.482 | -17.482 | -17.482 | -56.709 |
| gamma-40 | -22.805 | -3.330 † | -2.494 | -2.494 | -2.494 | -2.494 | -6.758 |
| separated-00 | -53.091 | -16.174 | -16.174 | -16.174 | -16.174 | -16.174 | -53.091 |
| separated-40 | -41.559 | -6.789 | -6.789 | -6.789 | -6.789 | -6.789 | -5.349 |
| partial-00 | -47.832 | -14.088 † | -13.664 | -13.664 | -13.664 | -13.664 | -12.815 |
| partial-40 | -34.998 | 1.330 | 1.330 | 1.330 | 1.330 | 1.330 | 0.375 |

† finite incumbent. × failed. A dash indicates no completed result.

## Computational cost

| Method | Converged / finite / failed | Median optimizer wall s | Median observed evaluations | Median weighted evaluations |
| --- | ---: | ---: | ---: | ---: |
| legacy_em | 6 / 6 / 0 | 576.1 | 89.0 | 63077.0 |
| legacy_direct | 12 / 0 / 0 | 59.2 | 9847.0 | 0.0 |
| direct | 12 / 0 / 0 | 190.5 | 13718.0 | 0.0 |
| em_direct | 11 / 1 / 0 | 234.3 | 11889.5 | 8037.5 |
| direct_em | 9 / 3 / 0 | 122.8 | 13724.0 | 1677.0 |
| matched_uniform | 12 / 0 / 0 | 27.0 | 4817.5 | — |

## Paired optimizer comparisons

| New procedure | Reference | Pairs | Higher / tied / lower likelihood | Median wall ratio vs reference | Median total objective-call ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| legacy_direct | legacy_em | 12 | 9 / 3 / 0 | 0.11 | 0.17 |
| direct | legacy_direct | 12 | 0 / 7 / 5 | 3.12 | 1.37 |
| em_direct | direct | 12 | 2 / 7 / 3 | 1.06 | 1.53 |
| direct_em | direct | 12 | 4 / 8 / 0 | 0.99 | 1.11 |

The likelihood comparison uses a 0.0001 difference threshold. Total objective calls add observed and weighted evaluations and exclude responsibility calls. These calls have different costs.

Optimizer time excludes initialization, scoring, checkpoint I/O, and diagnostic probes. Legacy EM timings include seven historical measurements. Historical per-start time and E-step counts were unrecorded. Historical observed counts are reconstructed from accepted histories.

## Likelihood and generating-parameter recovery

| Dataset | Highest adaptive likelihood method | Gain over MLE | Δt0 error ms | Δa error | MLE Δt0 error ms | MLE Δa error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean-00 | legacy_direct | 1.512 | -5.74 | 0.029 | -7.50 | 0.029 |
| clean-40 | legacy_direct | 4.764 | 2.26 | -0.068 | 10.06 | -0.114 |
| greater-00 | em_direct | 2.006 | -5.61 | 0.032 | -7.85 | 0.034 |
| greater-40 | legacy_direct | 4.249 | 2.18 | -0.064 | 9.17 | -0.103 |
| lognormal-00 | direct_em | 23.611 | -6.42 | 0.020 | 98.52 | -0.247 |
| lognormal-40 | legacy_direct | 13.610 | 9.57 | -0.110 | 76.09 | -0.301 |
| gamma-00 | direct_em | 39.227 | -7.00 | 0.020 | 168.69 | -0.440 |
| gamma-40 | direct_em | 20.311 | 10.12 | -0.114 | 95.50 | -0.357 |
| separated-00 | direct_em | 36.917 | -6.45 | 0.020 | 159.22 | -0.411 |
| separated-40 | direct_em | 34.770 | 10.49 | -0.117 | 165.17 | -0.540 |
| partial-00 | legacy_direct | 34.167 | 6.83 | -0.005 | 142.25 | -0.396 |
| partial-40 | legacy_direct | 36.328 | 11.67 | -0.096 | 142.02 | -0.503 |

Among cells with a meaningful likelihood gain over legacy EM, negative changes in absolute recovery error indicate better recovery.

| Dataset | Likelihood gain over EM | Change in absolute Δt0 error ms | Change in absolute Δa error | Best speed rate error | Best accuracy rate error |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean-00 | 0.762 | -1.70 | -0.058 | 0.108 | 0.000 |
| clean-40 | 4.256 | -9.10 | -0.052 | 0.000 | 0.142 |
| greater-00 | 0.979 | -2.39 | -0.035 | 0.076 | 0.000 |
| greater-40 | 2.693 | -9.70 | -0.053 | -0.050 | 0.136 |
| lognormal-00 | 3.107 | -2.07 | 0.013 | 0.000 | 0.000 |
| lognormal-40 | 1.161 | -0.23 | -0.021 | -0.019 | 0.000 |
| gamma-00 | 0.151 | -0.32 | 0.003 | 0.003 | 0.000 |
| gamma-40 | 0.836 | 0.65 | -0.010 | -0.019 | 0.000 |
| partial-00 | 0.423 | 4.07 | 0.000 | -0.029 | 0.000 |

## Matched fixed-window comparator

| Dataset | Historical fixed-window log likelihood | Matched log likelihood | Matched speed rate | Matched accuracy rate |
| --- | ---: | ---: | ---: | ---: |
| clean-00 | 1.710 | 1.710 | 0.000 | 0.000 |
| clean-40 | 6.040 | 6.040 | 0.000 | 0.000 |
| greater-00 | -1.350 | -1.350 | 0.000 | 0.000 |
| greater-40 | 3.785 | 3.785 | 0.000 | 0.000 |
| lognormal-00 | -28.034 | -24.659 | 0.040 | 0.000 |
| lognormal-40 | -8.851 | -7.632 | 0.020 | 0.000 |
| gamma-00 | -56.709 | -56.709 | 0.000 | 0.000 |
| gamma-40 | -6.758 | -6.758 | 0.020 | 0.000 |
| separated-00 | -53.091 | -53.091 | 0.000 | 0.000 |
| separated-40 | -5.349 | -5.349 | 0.040 | 0.000 |
| partial-00 | -12.815 | -12.815 | 0.020 | 0.000 |
| partial-40 | 0.375 | 0.375 | 0.010 | 0.000 |

## Constraint sensitivity

| Dataset | Constraint change | Log likelihood | Δt0 ms | Δa | Speed / accuracy guess rates | Median ms | Scale | Ordinary FP | Mean ordinary posterior |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean-40 | scale ≥ .08 | 10.803 | 42.28 | 0.380 | 0.000 / 0.141 | 800.0 | 0.137 | 10 | 0.071 |
| clean-40 | median 80–400 ms | 6.040 | 50.06 | 0.336 | 0.000 / 0.000 | — | 1.000 | 0 | 0.000 |
| clean-40 | rates ≤ .15 | 10.623 | 36.93 | 0.432 | 0.000 / 0.150 | 800.0 | 0.145 | 10 | 0.073 |
| clean-40 | scale ≥ 0.25 | 9.698 | 41.67 | 0.383 | 0.000 / 0.173 | 800.0 | 0.250 | 10 | 0.086 |
| clean-40 | scale ≥ 0.04 | 7.561 | 48.20 | 0.350 | 0.000 / 0.017 | 800.0 | 0.073 | 0 | 0.015 |
| clean-40 | scale ≥ 0.15 | 10.776 | 42.01 | 0.383 | 0.000 / 0.148 | 800.0 | 0.150 | 10 | 0.074 |
| separated-00 | scale ≥ .08 | -16.174 | -6.45 | 0.470 | 0.050 / 0.000 | 213.4 | 0.147 | 0 | 0.000 |
| separated-00 | median 80–400 ms | -16.174 | -6.45 | 0.470 | 0.050 / 0.000 | 213.4 | 0.147 | 0 | 0.000 |
| separated-00 | rates ≤ .15 | -16.174 | -6.45 | 0.470 | 0.050 / 0.000 | 213.4 | 0.147 | 0 | 0.000 |
| separated-00 | scale ≥ 0.25 | -16.938 | -7.03 | 0.470 | 0.054 / 0.000 | 220.8 | 0.250 | 0 | 0.002 |
| separated-00 | scale ≥ 0.04 | -16.174 | -6.45 | 0.470 | 0.050 / 0.000 | 213.4 | 0.147 | 0 | 0.000 |
| separated-00 | scale ≥ 0.15 | -16.176 | -6.46 | 0.470 | 0.050 / 0.000 | 213.4 | 0.150 | 0 | 0.000 |
| lognormal-00 | scale ≥ .08 | -13.469 | -6.42 | 0.470 | 0.050 / 0.000 | 245.1 | 0.080 | 0 | 0.000 |
| lognormal-00 | median 80–400 ms | -13.469 | -6.42 | 0.470 | 0.050 / 0.000 | 245.1 | 0.080 | 0 | 0.000 |
| lognormal-00 | rates ≤ .15 | -13.469 | -6.42 | 0.470 | 0.050 / 0.000 | 245.1 | 0.080 | 0 | 0.000 |
| lognormal-00 | scale ≥ 0.25 | -16.266 | -8.03 | 0.466 | 0.068 / 0.000 | 273.8 | 0.250 | 0 | 0.009 |
| lognormal-00 | scale ≥ 0.04 | -13.429 | -6.42 | 0.470 | 0.050 / 0.000 | 245.1 | 0.073 | 0 | 0.000 |
| lognormal-00 | scale ≥ 0.15 | -14.922 | -8.15 | 0.480 | 0.052 / 0.000 | 248.9 | 0.150 | 0 | 0.001 |
| greater-00 | scale ≥ .08 | 0.652 | -6.30 | 0.486 | 0.125 / 0.000 | 509.0 | 0.080 | 5 | 0.059 |
| greater-00 | median 80–400 ms | -0.671 | -53.27 | 0.557 | 0.171 / 0.015 | 363.4 | 0.080 | 15 | 0.090 |
| greater-00 | rates ≤ .15 | 0.656 | -5.57 | 0.482 | 0.126 / 0.000 | 508.8 | 0.080 | 5 | 0.060 |
| greater-00 | scale ≥ 0.25 | -1.230 | -8.39 | 0.498 | 0.011 / 0.000 | 800.0 | 0.458 | 0 | 0.006 |
| greater-00 | scale ≥ 0.04 | 0.848 | -55.35 | 0.581 | 0.131 / 0.000 | 352.3 | 0.046 | 11 | 0.062 |
| greater-00 | scale ≥ 0.15 | -0.258 | -5.79 | 0.482 | 0.148 / 0.010 | 485.2 | 0.150 | 3 | 0.076 |
| greater-40 | scale ≥ .08 | 5.341 | 51.86 | 0.334 | 0.093 / 0.000 | 496.8 | 0.080 | 4 | 0.041 |
| greater-40 | median 80–400 ms | 3.785 | 49.17 | 0.347 | 0.000 / 0.000 | — | 1.000 | 0 | 0.000 |
| greater-40 | rates ≤ .15 | 7.864 | 44.47 | 0.351 | 0.000 / 0.150 | 800.0 | 0.128 | 9 | 0.073 |
| greater-40 | scale ≥ 0.25 | 6.866 | 42.17 | 0.383 | 0.000 / 0.163 | 800.0 | 0.250 | 10 | 0.083 |
| greater-40 | scale ≥ 0.04 | 7.704 | 37.49 | 0.389 | 0.000 / 0.128 | 800.0 | 0.130 | 9 | 0.065 |
| greater-40 | scale ≥ 0.15 | 7.992 | 41.75 | 0.388 | 0.000 / 0.143 | 800.0 | 0.150 | 10 | 0.073 |

Ordinary FP counts ordinary rows with contaminant posterior ≥ 0.5. The posterior tables contain trial-level probabilities and the original labels.

Every row below identifies a higher-scoring tested candidate feasible in the target box. The gain measures residual search error relative to a known candidate because the objective is identical.

| Dataset | Target box | Feasible candidate from | Available gain |
| --- | --- | --- | --- |
| clean-40 | rates ≤ .15 | scale ≥ .08 | 0.180 |
| clean-40 | scale ≥ 0.04 | scale ≥ .08 | 3.241 |
| greater-00 | scale ≥ .08 | rates ≤ .15 | 0.004 |
| greater-40 | scale ≥ .08 | scale ≥ 0.15 | 2.651 |
| greater-40 | rates ≤ .15 | scale ≥ 0.15 | 0.128 |
| greater-40 | scale ≥ 0.04 | scale ≥ 0.15 | 0.287 |

## EM diagnostics

Median weighted-DDM share across instrumented EM stages was 99.7%.
The smallest positive DDM responsibility recorded was 3.35e-162.
16 of 78 successful, newly probed single-stage starts admitted a coordinate gain above 0.0001.

7 of 11 historically converged starts admitted a coordinate gain above 0.0001.

| Dataset | Start | EM stopping gain | Probe gain | Coordinate | Speed t0 headroom (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean-40 | 1 | 0.00007134 | 0.000580 | pi_speed | 25.342135 |
| gamma-40 | 1 | 0.00000265 | 3.345854 | t0_speed | 0.000127 |
| lognormal-00 | 1 | 0.00000021 | 5.610210 | t0_speed | 0.000123 |
| lognormal-40 | 1 | 0.00008099 | 2.635727 | t0_speed | 0.000137 |
| partial-40 | 1 | 0.00003731 | 0.544432 | t0_speed | 0.000103 |
| separated-00 | 1 | 0.00003728 | 0.216708 | t0_speed | 0.000088 |
| separated-40 | 1 | 0.00000041 | 0.411565 | t0_speed | 0.000092 |

## Tiny benchmark

- calibration-000-0000 produced converged with 187.83 optimizer wall seconds and 246.78 seconds including initialization.
- evaluation-000-0000 produced converged with 64.92 optimizer wall seconds and 106.33 seconds including initialization.

## Replication cost projection

The available 100-trial-per-condition data-driven Powell runs have a median optimizer cost of 190.5 wall seconds under pilot load.
A 12-cell block with 40 replicates and two searches at that cost represents about 50.8 worker-hours before initialization and checkpoint overhead. The actual cost depends on the scenario and worker count.
