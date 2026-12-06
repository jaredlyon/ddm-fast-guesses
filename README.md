# Fast guesses and non-decision time in the drift-diffusion model

Can a few fast guesses under speed instructions make a drift-diffusion model (DDM) report a difference in non-decision time (Δt₀ = accuracy − speed) when there is none? Does a model with an explicit guess component fix it, and does a plain RT cutoff do just as well? We test this on simulated data with known parameters and on the trial-level data of Dutilh et al. (2019).

Course project for DATA 275P (Fall 2026) by Leo Zheng, Wonjae Lee, Jichuan Wu, [Jared Lyon](https://github.com/jaredlyon) and [Haesung Becker](https://github.com/snedpie).

> **Status:** course project in progress. Results and the report are drafts and may change.

<img src="ddm-milestone-3/report/figures/detection.png" alt="False-positive rate and power by estimator, main and overlapping-guess studies" width="520">

*False positives (true Δt₀ = 0) and power (true Δt₀ = +40 ms) with 5% speed-condition guesses. Top row: guesses at 150–250 ms. Bottom row: guesses at 150–350 ms, overlapping genuine responses.*

## Headline results

| Study | Standard MLE | MLE, 250 ms trim | Mixture EM |
|---|---:|---:|---:|
| Guesses 150–250 ms, n = 400, true Δt₀ = 0 | +175.1 ms, 100% false positives | −0.7 ms, 5% | −0.7 ms, 5% |
| Guesses 150–350 ms (overlapping), n = 400 | +159.6 ms, 100% | +55.2 ms, 100% | +1.0 ms, 4% |
| Guesses 150–250 ms, EM told 170–270 ms, n = 100 | +166.7 ms, 10/10 | +7.5 ms, 1/10 | +97.5 ms, 5/10 |

- A few fast guesses badly bias standard maximum likelihood, because it must place t₀ below the fastest response.
- A 250 ms cutoff works exactly like the mixture model when every guess is faster than every genuine response. The mixture wins when guesses overlap genuine responses. The cutoff wins when the mixture's assumed guess window misses some guesses.
- On the Dutilh data (20 participants, hard unbiased trials), the mixture with across-trial variability estimates a mean Δt₀ of +57 ms (95% CI +34 to +81). It recovers −1.4 ms on matched simulations with no true difference. Most of that difference is not a fast-guess artifact.

Details: [`ddm-milestone-3/FINDINGS_trimming_dutilh.md`](ddm-milestone-3/FINDINGS_trimming_dutilh.md) and the methods and results draft [`ddm-milestone-3/report/REPORT_DRAFT.md`](ddm-milestone-3/report/REPORT_DRAFT.md).

## Repository map

| Path | Contents |
|---|---|
| `ddm-milestone-1/` | Milestones 1–2: first simulator, EZ, MLE and mixture EM, with pilots. Superseded by `ddm-milestone-3`; kept for history. |
| `ddm-milestone-3/ddm_project/` | Current code. `ddm.py` (DDM and likelihood), `ez.py`, `mle.py`, `mixture.py` (fixed-window EM), `benchmark.py` (simulation benchmark), `benchmark_report.py` (summaries and figures), `dutilh.py` (real-data analysis, null simulations, variability models) |
| `ddm-milestone-3/tests/` | Unit tests |
| `ddm-milestone-3/*_config.json` | Benchmark designs: `initial` (main and overlapping-guess studies), `robustness`, and larger staged designs |
| `ddm-milestone-3/benchmark_initial/`, `benchmark_robustness/` | Resumable SQLite checkpoints of every fit, plus summary CSVs and figures |
| `ddm-milestone-3/dutilh_results/`, `dutilh_null/`, `dutilh_var_null/` | Dutilh fits, and the two participant-calibrated null simulations |
| `ddm-milestone-3/report/` | Report draft, final figures and tables, and the script that regenerates them |
| `ddm-milestone-3/data/dutilh/` | The Dutilh et al. trial-level data (see [Data](#data)) |
| `ddm-milestone-3/MILESTONE_3_1.md`, `README.md` | The benchmark design and audit notes |
| `ddm-milestone-4/` | Milestone 4: adaptive mixture with a fitted lognormal guess distribution, piloted on six contamination scenarios |
| `ddm-milestone-4-1/` | Milestone 4.1: optimization paths (EM, direct, hybrids) and constraint sensitivity for the adaptive mixture |
| `ddm-milestone-4-2/` | Milestone 4.2: regularized (MAP) adaptive mixture and an independent seven-scenario panel |
| `ddm-milestone-4-3/` | Milestone 4.3: replicated evaluation of six estimators at n = 100 and 400 with clean-null calibration ([`MILESTONE_4_3.md`](ddm-milestone-4-3/MILESTONE_4_3.md)) |
| `paper/` | Paper draft (introduction and literature review), exported from Overleaf |

## Reproduce

Python 3.12 with the pinned packages in [`requirements.txt`](requirements.txt):

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd ddm-milestone-3
export OPENBLAS_NUM_THREADS=1   # one thread per worker process

python -B -m unittest tests.test_benchmark tests.test_dutilh                                # about a minute
python -B -m ddm_project.benchmark initial_config.json --allow-large-run --extend --jobs 12
python -B -m ddm_project.benchmark robustness_config.json --allow-large-run --extend --jobs 12
python -B -m ddm_project.benchmark_report benchmark_initial
python -B -m ddm_project.benchmark_report benchmark_robustness
python -B -m ddm_project.dutilh --jobs 12
python -B -m ddm_project.dutilh --jobs 12 --null-repetitions 10
python -B -m ddm_project.dutilh --jobs 12 --var-null-repetitions 5
python -B report/make_figures.py
```

Every run is resumable and skips fits already in its checkpoint, so these commands only regenerate reports from the committed results. To refit from scratch, run them in a fresh copy without the result directories.

Fits are slow: standard MLE takes 10–20 s and mixture EM 25–60 s per dataset on one core, more with overlapping guesses. Haesung's original 3,000 benchmark fits took about 15 CPU-hours. The later extensions and Dutilh runs each took from under an hour to several hours on 12–16 cores.

## Data

`ddm-milestone-3/data/dutilh/raw_factorial_data.csv` and its codebook are from Dutilh et al. (2019). The original files are public on OSF: [osf.io/jy7pi](https://osf.io/jy7pi/), files [`ktmhu`](https://osf.io/download/ktmhu/) and [`utkjf`](https://osf.io/download/utkjf/). The loader checks the CSV's SHA-256 (`9e653b85936ae7061139ded6b70792b6e1b45d35e8cafb945934d88616961283`). The data belong to their authors and are **not** covered by this repository's license. Please cite:

> Dutilh, G., Annis, J., Brown, S. D., Cassey, P., Evans, N. J., Grasman, R. P. P. P., … Donkin, C. (2019). The quality of response time data inference: A blinded, collaborative assessment of the validity of cognitive models. *Psychonomic Bulletin & Review, 26*, 1051–1069.

## License

Code and documentation: [MIT](LICENSE). The Dutilh data are excluded, as above.
