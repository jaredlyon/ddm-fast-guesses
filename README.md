# Fast guesses and non-decision time in the drift-diffusion model

Can a small fraction of fast guesses under speed instructions make a drift-diffusion model (DDM) estimate a non-decision-time difference when the true difference is zero? We compare response-time trimming and explicit contaminant models on simulations with known parameters, then examine how modeling choices affect a reanalysis of Dutilh et al.’s speed–accuracy data. Throughout, Δt₀ is accuracy minus speed.

Course project for 275P (Fall 2026) by Leo Zheng, Wonjae Lee, Jichuan Wu, Jared Lyon, and Haesung Becker. Read the [project report](paper/report.pdf). See [CITATION.cff](CITATION.cff) and the Git history for attribution.

## Models and results

The package implements the midpoint DDM likelihood and simulator, EZ moment estimation, ordinary and trimmed maximum likelihood, a fixed-uniform mixture fitted by generalized EM or direct optimization, and a lognormal mixture fitted by direct maximum likelihood or regularized MAP. It also includes an empirical comparator with across-trial variability in drift and non-decision time. Both shared and condition-specific drift are available for the primary empirical fits. [Numerical methods](docs/numerical_methods.md)

- **Fixed-window simulations.** With 400 trials per condition, 5% speed-condition guesses at 150–250 ms, and true Δt₀ of zero, ordinary MLE estimated +175.1 ms on average and flagged 100 of 100 datasets. A 250 ms trim and the matched uniform EM mixture each estimated −0.7 ms and flagged 5 of 100. With guesses at 150–350 ms, the trim still estimated +55.2 ms while the matched mixture estimated +1.0 ms. A misspecified fixed window can leave fast guesses unexplained. [Fixed-window results](results/parameter_recovery/fixed_window/summary.csv) · [Misspecification results](results/distribution_misspecification/fixed_window/summary.csv)
- **Replicated adaptive benchmark.** The adaptive lognormal mixture had lower Δt₀ RMSE than the 170–270 ms mixture in 18 of 20 contaminated cells across the two sample sizes and contrasts. In the high-overlap lognormal scenario at 400 trials per condition and true Δt₀ of zero, adaptive MLE estimated −1.5 ms, versus +174.5 ms for the fixed mixture. Clean-null calibration and power varied by estimator and sample size. [Benchmark findings](results/adaptive_mixture/replicated/all/FINDINGS.md)
- **Dutilh reanalysis.** The across-trial variability mixture estimated mean Δt₀ of +57.2 ms. Refitting it to 100 datasets simulated with no true difference gave −1.4 ms. In the adaptive analysis of 20 participants, adaptive MLE estimated +34.6 ms with shared drift (participant-bootstrap 95% interval +9.0 to +60.4) and +67.5 ms with condition-specific drift (+42.0 to +92.7). Each shared-drift model in three-fold within-participant cross-validation assigned zero joint density to at least one held-out trial, giving an exact pooled log score of −∞. The analysis also reports paired scores on common finite trials and the zero-density counts. [Adaptive findings](docs/history/4-4/MILESTONE_4_4.md) · [Predictive summaries](results/empirical_analysis/adaptive/cv-summary.csv)

## Repository

| Path | Contents |
| --- | --- |
| [ddm_project/](ddm_project/) | Working Python package, including likelihoods, estimators, simulation, and shared study utilities |
| [experiments/](docs/experiments.md) | Frozen study configurations and experiment and analysis entry points |
| [results/](results/) | Original tables, participant summaries, and figures |
| [docs/](docs/provenance.md) | Development history, source and artifact inventories, and integration notes |
| [paper/](paper/) | Project report PDF, its LaTeX source and figures, and the earlier report-draft figure script |
| [tests/](tests/) | Consolidated unit and regression tests |
| `archive/records/` | Not in Git: raw checkpoints, fit exports, and trial diagnostics restored from the review archive |

## Run from the repository root

Create a Python 3.12 virtual environment and install [the pinned requirements](requirements.txt). These are the package versions used for the research runs.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s tests -v
python -B -m ddm_project.experiments --repetitions 1 --n-per-condition 100 --seed 275
python -B -m experiments.adaptive_mixture.replicated.runner design
```

[Environment and replay instructions](docs/reproducibility.md)

Start with the archived checkpoints to reproduce aggregates and the empirical analysis. The replay commands write to `generated/`. For a complete refit, use the frozen plans and new output directories. [Experiment commands](docs/experiments.md) · [Figure commands](docs/reproducibility.md#regenerate-figures-and-claim-tables)

## Data and evidence

The Dutilh CSV and codebook are from the Dutilh et al. (2019) OSF project. Their hashes and the frozen trial and fold assignments are under [empirical manifests](experiments/empirical_analysis/manifests/). The existing data copy is included under `data/dutilh/`. [Dutilh et al. (2019)](https://doi.org/10.3758/s13423-017-1417-2) · [OSF project](https://osf.io/jy7pi/) · [CSV](https://osf.io/download/ktmhu/) · [Codebook](https://osf.io/download/utkjf/)

The project review archive, `ddm-fast-guesses-final-review.tar.gz`, includes a SHA-256-addressed evidence store and the Git history. Use it to recover the paired simulation and empirical checkpoints, the full trial-level diagnostics, and source snapshots at their original paths. The evidence store is external to the Git working tree. [Archive access and integrity checks](docs/reproducibility.md#restore-original-evidence)

## License and references

Project code and documentation are under the [MIT license](LICENSE). The Dutilh dataset and original codebook are covered by their source terms. Please credit the dataset authors when reusing them. The manuscript’s bundled style file retains its original notices.

- EZ moment equations follow Wagenmakers, van der Maas, and Grasman (2007). [EZ-diffusion paper](https://doi.org/10.3758/BF03194023)
- The project uses PyDDM for the underlying DDM solutions and its native solver comparison. [Shinn, Lam, and Murray (2020)](https://doi.org/10.7554/eLife.56938)
- NumPy, SciPy, pandas, Matplotlib, and joblib support numerical computing, optimization, data handling, plotting, and parallel evaluation. [Pinned versions](requirements.txt)
