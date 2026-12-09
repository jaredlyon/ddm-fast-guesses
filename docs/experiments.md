# Experiments

All RTs in these inputs and numerical outputs are in seconds unless a field specifies milliseconds. Run the commands from the repository root after [environment setup](reproducibility.md). Original records live in `results/` and `archive/records/`. New analyses write to `generated/`.

| Study | Frozen inputs and entry point | Original records |
| --- | --- | --- |
| Clean DDM and contaminated pilot | `ddm_project.experiments` and `ddm_project.mixture_experiments`. Seed 275 and original settings are recorded in the JSON outputs. | [Early pilots](../results/parameter_recovery/early_pilots/) |
| Parameter recovery, trimming, and matched fixed-window EM | `ddm_project.benchmark` with [initial_config.json](../experiments/parameter_recovery/configs/initial_config.json). Includes 150–250 ms guesses and 150–350 ms straddle trials, with shared- and free-drift comparisons. | [Main summary](../results/parameter_recovery/fixed_window/) and SQLite checkpoint |
| Three-method benchmark pilot | `ddm_project.benchmark` with [pilot_config.json](../experiments/parameter_recovery/configs/pilot_config.json). The historical report has a three-method schema. | [Pilot summary](../results/parameter_recovery/benchmark_pilot/) and SQLite checkpoint |
| Further fixed-window studies | `ddm_project.benchmark` with [robustness_config.json](../experiments/distribution_misspecification/configs/robustness_config.json). Tests late overlap, an early-window mismatch, and equal contamination rates. The expanded, full, and final configurations are separately preserved under [parameter recovery](../experiments/parameter_recovery/configs/). | [Robustness summary](../results/distribution_misspecification/fixed_window/) and SQLite checkpoint |
| Adaptive lognormal pilot | `ddm_project.adaptive_pilot` and `ddm_project.adaptive_report`. Scenario and seed definitions are in `adaptive_simulation.py` and `adaptive_pilot.py`. | [Frozen pilot cells and summary](../results/adaptive_mixture/pilot/) |
| EM and direct optimization | `ddm_project.adaptive_study` with the [pilot, sensitivity, and tiny plans](../experiments/optimization/configs/). Compares EM, direct, and hybrid paths from documented starts. | [Optimization diagnostics](../results/optimization/analysis/) and checkpoint trajectories |
| Priors and regularization | `ddm_project.adaptive_study` with the [original and independent-panel plans](../experiments/regularization/configs/). The original panel reuses documented fits and includes a supplement. The independent seven-scenario panel has its own seeds. | [MAP results](../results/regularization/analysis/) and separate original, supplement, and independent checkpoint directories |
| Replicated adaptive benchmark | `experiments.adaptive_mixture.replicated.runner` with [plan.json](../experiments/adaptive_mixture/replicated/plan.json). The plan specifies the clean calibration, test sizes, scenario grid, independent holdouts, and secondary comparator subset. | [Combined and per-size results](../results/adaptive_mixture/replicated/) and checksummed per-dataset checkpoints |
| Historical Dutilh estimates and participant-calibrated nulls | `ddm_project.dutilh`. Original preprocessing, condition-specific legacy fits, direct likelihood, and variability model. | [Historical estimates and null summaries](../results/empirical_analysis/historical/) and fit JSONL |
| Adaptive Dutilh models and prediction | `experiments.empirical_analysis.data`, `fit`, and `legacy_cv` with [design.json](../experiments/empirical_analysis/design.json) and the frozen [fold manifest](../experiments/empirical_analysis/manifests/). | [Participant and predictive results](../results/empirical_analysis/adaptive/) and fit, posterior and score records |

## Run a simulation or validate a design

```sh
mkdir -p generated/smoke
python -B -m ddm_project.experiments --repetitions 1 --n-per-condition 100 --seed 275 \
  > generated/smoke/clean.json
python -B -m tools.smoke_estimators > generated/smoke/estimators.json
python -B -m ddm_project.benchmark experiments/parameter_recovery/configs/initial_config.json --validate-only
python -B -m ddm_project.benchmark experiments/distribution_misspecification/configs/robustness_config.json --validate-only
python -B -m experiments.adaptive_mixture.replicated.runner design
```

Run the clean and contaminated pilots at their original sizes using the recorded `--seed`, `--repetitions`, and `--n-per-condition`. The early pilot design and the separate three-method checkpoint are both retained.

## Start new simulation fits

These commands start fresh fits and can take substantial CPU time. Copy the frozen benchmark configuration into a fresh run directory so any embedded `output_directory` resolves below `generated/`. For a configuration without that field, supply the output directory as the second positional argument. For the historical adaptive pilot, use the recorded cells for exact objective replay. The working pilot CLI runs the consolidated optimizer.

```sh
mkdir -p generated/fixed_window
cp experiments/parameter_recovery/configs/initial_config.json generated/fixed_window/
python -B -m ddm_project.benchmark generated/fixed_window/initial_config.json --allow-large-run --jobs 1

python -B -m ddm_project.adaptive_pilot clean 0 --output generated/adaptive_pilot
python -B -m ddm_project.adaptive_study experiments/optimization/configs/pilot.json \
  generated/search_comparison --pilot-dir results/adaptive_mixture/pilot --workers 1
python -B -m ddm_project.adaptive_study experiments/regularization/configs/original-pilot.json \
  generated/prior_sensitivity --pilot-dir results/adaptive_mixture/pilot \
  --reuse-root archive/records/optimization/pilot --workers 1
python -B -m ddm_project.adaptive_study experiments/regularization/configs/independent-panel.json \
  generated/independent_panel --workers 1

python -B -m experiments.adaptive_mixture.replicated.runner preflight --workers 1
python -B -m experiments.adaptive_mixture.replicated.runner stage --n 100 --workers 1
python -B -m experiments.adaptive_mixture.replicated.runner stage --n 400 --workers 1
```

A fresh replicated run writes to `generated/adaptive_mixture/replicated/checkpoints/`. Pass that path as `--output` to the replicated report or verification reader for a fresh run. Preserve the original study cohorts when comparing estimates. The replicated designs, sensitivity runs, participant-calibrated nulls, and empirical folds provide different kinds of evidence.

## Refit the empirical models

The final empirical subset keeps the 15,572 hard, unbiased trials in the original seconds and retains every selected RT. The historical narrow EM analysis used its documented pre-fit exclusion, and the historical and adaptive fits have separate result directories.

```sh
python -B -m experiments.empirical_analysis.data
export DDM_EMPIRICAL_RUNS="$PWD/generated/empirical_refit/runs"
export DDM_EMPIRICAL_RESULTS="$PWD/generated/empirical_refit/results"
python -B -m experiments.empirical_analysis.fit preflight --workers 1
python -B -m experiments.empirical_analysis.fit full --workers 1
python -B -m experiments.empirical_analysis.fit cv --workers 1
python -B -m experiments.empirical_analysis.fit cv-rate --workers 1
python -B -m experiments.empirical_analysis.legacy_cv fit --workers 1
python -B -m experiments.empirical_analysis.report all
python -B -m experiments.empirical_analysis.figures all
```

The Dutilh historical CLI supports `--jobs`, `--output`, `--null-repetitions`, and `--var-null-repetitions`. Its default real-data fit destination is `dutilh_results/`. The two historical null commands use that directory for their training-fit inputs and write to `dutilh_null/` and `dutilh_var_null/`. The archived nulls used 10 and 5 simulations per participant, respectively. Consult [the historical methods](history/3/FINDINGS_trimming_dutilh.md) and [the archive mapping](provenance.md) before attempting a historical refit.
