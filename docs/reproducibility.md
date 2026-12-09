# Reproducibility

## Environment

The validation environment was Python 3.12.3 on Linux aarch64, with the six versions in [requirements.txt](../requirements.txt). The research files also record the interpreter path, Python version, and numerical libraries in their original checkpoint identities. On the Spark use the existing environment. Run the commands from the repository root.

```sh
source /srv/project/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/generated/matplotlib"
```

For an independent machine, run `python3.12 -m venv .venv`, activate it, and run `python -m pip install -r requirements.txt`. Run the repository modules with `python -B -m ...` from the root. Test discovery uses the standard-library `unittest`. Fresh refits include solver and optimization variability across platforms, so compare numerical results and statuses. For strict evidence comparisons use the archived files and original hashes.

## Restore original evidence

The independent review archive is `ddm-fast-guesses-final-review.tar.gz`. Obtain it and the checksum file from the project team. It includes the repository working tree, a Git bundle, and `evidence/objects/`. Every evidence file is stored once by SHA-256. The working repository on Spark uses a sibling object store at `~/ddm-fast-guesses-evidence/objects`. The staged results in `archive/records/` and the regenerated outputs in `generated/` are ignored by Git.

```sh
# In the extracted review archive
cd ddm-fast-guesses-final
export DDM_EVIDENCE="$PWD/../evidence/objects"
python -B tools/evidence.py --store "$DDM_EVIDENCE" verify
python -B tools/evidence.py --store "$DDM_EVIDENCE" restore
```

For the Spark integration workspace set `DDM_EVIDENCE` to `$HOME/ddm-fast-guesses-evidence/objects`. Use a study prefix after `restore` to recover only that study. Use `original SOURCE DIRECTORY [--prefix PATH]` to recover files at their former paths. Source labels and original path maps are in [the inventory](inventory/README.md).

The CSV and codebook can also be downloaded as [ktmhu](https://osf.io/download/ktmhu/) and [utkjf](https://osf.io/download/utkjf/). Place them in `data/dutilh/raw_factorial_data.csv` and `data/dutilh/description_variables_factorial_data.txt` respectively. The original data preparation and fold assignment are verified with `python -B -m experiments.empirical_analysis.data`.

## Reconstruct the simulation tables

```sh
for study in parameter_recovery/fixed_window distribution_misspecification/fixed_window; do
    python -B -m ddm_project.benchmark_report "archive/records/$study" --output "generated/$study"
done

```

Copy the frozen adaptive pilot cells to the report output directory before replay.

```sh
mkdir -p generated/adaptive_pilot
cp results/adaptive_mixture/pilot/*-??.json generated/adaptive_pilot/
python -B -m ddm_project.adaptive_report --directory generated/adaptive_pilot --slices

python -B -m experiments.optimization.verify
python -B -m experiments.optimization.summarize
python -B -m experiments.regularization.verify --store "$DDM_EVIDENCE"
python -B -m experiments.regularization.summarize

python -B -m experiments.adaptive_mixture.replicated.verify preflight --store "$DDM_EVIDENCE"
for size in 100 400; do
    python -B -m experiments.adaptive_mixture.replicated.report --n "$size"
    python -B -m experiments.adaptive_mixture.replicated.findings --n "$size"
done
python -B -m experiments.adaptive_mixture.replicated.report
python -B -m experiments.adaptive_mixture.replicated.findings
```

The replicated verifier also accepts `stage --n 100` and `stage --n 400` to replay all selected numerical objectives and predictions. The reports reconstruct all aggregate tables from original checkpoints. For the legacy three-method pilot use the [historical reporter](provenance.md#historical-implementations).

## Reconstruct the historical and adaptive empirical analyses

The adaptive report reads frozen observations, the original historical participant records, and the fit and score checkpoints. Set the run path for replay and retain the default generated output location.

```sh
export DDM_EMPIRICAL_RUNS="$PWD/archive/records/empirical_analysis/adaptive/runs"
export DDM_EMPIRICAL_RESULTS="$PWD/generated/empirical_analysis/results"
python -B -m experiments.empirical_analysis.data
python -B -m experiments.empirical_analysis.audit historical
python -B -m experiments.empirical_analysis.audit full
python -B -m experiments.empirical_analysis.audit cv
python -B -m experiments.empirical_analysis.legacy_cv audit
python -B -m experiments.empirical_analysis.report all
python -B -m experiments.empirical_analysis.figures all
python -B -m experiments.empirical_analysis.delivery
unset DDM_EMPIRICAL_RUNS DDM_EMPIRICAL_RESULTS
```

The historical empirical report uses the original `fits.jsonl` records. For aggregate or figure regeneration, copy the three exports into scratch directories and call the original report functions.

```sh
python -B -m experiments.empirical_analysis.historical_report
```

## Regenerate figures and claim tables

| Figures | Command | Destination |
| --- | --- | --- |
| Original methods and results draft | `python -B -m paper.make_figures` | `generated/report_draft/figures/` and `tables/` |
| Adaptive empirical contrasts, densities, prediction and identifiability | `python -B -m experiments.empirical_analysis.figures all` after the empirical report | `generated/empirical_analysis/results/figures/` |
| Replicated simulation and calibration | `python -B -m experiments.adaptive_mixture.replicated.report` | `generated/adaptive_mixture/replicated/results/all/figures/` |
| Optimization constraints | `python -B -m experiments.optimization.plot_sensitivity` | `generated/optimization/constraint-sensitivity.png` |
| Independent prior panel | `python -B -m experiments.regularization.plot_panel` | `generated/regularization/independent-panel.pdf` |

The draft figure script checks the historical claim text against its inputs and writes a fresh claim ledger and asset hashes. For the existing manuscript and the outstanding replacement, see [paper/README.md](../paper/README.md).

## Checkpoint identity

The archived files retain their original metadata, including absolute source or interpreter paths where recorded. Reads verify checkpoints and may map original paths to the evidence store. New fitting commands use fresh output directories because source or environment changes intentionally affect resume identity. A reported failure, a selected finite candidate with unsuccessful termination, and a zero held-out density are distinct outcomes preserved in the tables.
