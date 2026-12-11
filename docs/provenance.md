# Provenance

The integration branch starts at shared revision `470511f31eee6b0916e00419ce55a7e4f6d7cd80`. Every original commit remains reachable with its original author and timestamp. The shared tree supplied the license, citation, original Dutilh work, checkpoint extensions, and Overleaf draft. The seven workspaces and five existing review archives were inventoried by content before consolidation.

## Source-to-study map

| Source | Contribution | Consolidated location |
| --- | --- | --- |
| Milestone 1 and shared Milestones 1–2 | Ordinary likelihood and simulation, EZ and MLE, fixed-uniform EM, clean and contaminated pilot outputs | `ddm_project/`, `results/parameter_recovery/early_pilots/`, [initial methods](history/1/MILESTONE_2.md) |
| Local Milestone 3 | Three-method benchmark, calibration, original checkpoint and pilot, original reports before shared extensions | `experiments/parameter_recovery/configs/`, `results/parameter_recovery/benchmark_pilot/`, exact local variants in the evidence store |
| Shared Milestone 3 | Extensions for 200/250 ms trimming, straddle guesses and free drift, later checkpoint variants, original Dutilh and null fits, direct and across-trial variability fits, methods and results figures | `ddm_project/{benchmark,benchmark_report,dutilh}.py`, `results/parameter_recovery/fixed_window/`, `results/distribution_misspecification/fixed_window/`, `results/empirical_analysis/historical/`, `results/report_draft/` |
| Milestone 4 | Six-scenario adaptive pilot and special runtime diagnostic | `results/adaptive_mixture/pilot/`, `archive/records/adaptive_mixture/runtime_diagnostic/`, [pilot report](history/4/PILOT_REPORT.md) |
| Milestone 4.1 | Direct bounded search, hybrids and EM trajectories, nested DDM references, constraint sensitivity | `experiments/optimization/`, `results/optimization/analysis/`, `archive/records/optimization/`, [development report](history/4-1/MILESTONE_4_1.md) |
| Milestone 4.2 | Rate and shape priors, original and independent pilot panels, supplementary and cross-initialization records | `experiments/regularization/`, `results/regularization/analysis/`, `archive/records/regularization/`, [method notes](history/4-2/MILESTONE_4_2_METHODS.md) |
| Milestone 4.3 | Replicated adaptive benchmark, clean calibration, per-size and combined aggregates, held-out prediction | `experiments/adaptive_mixture/replicated/`, `results/adaptive_mixture/replicated/`, `archive/records/adaptive_mixture/replicated/`, [frozen study report](history/4-3/MILESTONE_4_3.md) |
| Milestone 4.4 | Final empirical Dutilh extension, condition-specific drift, exact scores and trial allocation, audit and report figures | `ddm_project/`, `experiments/empirical_analysis/`, `results/empirical_analysis/adaptive/`, `archive/records/empirical_analysis/adaptive/`, [findings](history/4-4/MILESTONE_4_4.md) |
| Shared paper and report | Final report PDF and LaTeX source, original compiled bundle of the earlier draft, hand-edited results draft and original claim ledger | `paper/`, `archive/records/paper/`, `results/report_draft/` |

The detailed [file inventories](inventory/README.md) map every research file, including different versions that originally shared a filename. The archived workspace reports retain their original prose. Their relative links now point to the consolidated copy when [locations.tsv.gz](inventory/locations.tsv.gz) maps the target to a byte-identical file in this repository. Other targets are shown as original paths marked "review archive"; restore them from the evidence store using the mapping or the original snapshot. Original logs and archive indexes also record the development tooling. The separately revised manuscript was prepared in ChatGPT Work. This integration and its verification were performed with Codex.

## Authoritative implementations

| Component | Selection |
| --- | --- |
| Core DDM, EZ, MLE, fixed mixture, adaptive MLE and MAP | The 4.4 sources, which preserve the shared-drift fit and add the joint condition-specific drift coordinate. The 4.3 and 4.4 variants were compared at the likelihood and optimizer interface. |
| Historical Dutilh implementation | The byte-identical shared Milestone 3 `dutilh.py`, including direct and variability methods and the two different participant-calibrated null generators. It supersedes the shorter Dutilh copy carried by the adaptive workspaces. |
| Fixed-window benchmark | Shared extension of the 3-series runner, including initial values for the independently fitted drift conditions, 200/250 ms trims, and the 150–350 ms straddle design. |
| Optimization and regularization studies | 4.4-compatible modules with the original 4.1 and 4.2 plans, checkpoints, independent panels, and historical probes taken from their source studies. Path overrides locate the original frozen pilot and reused fit artifacts. |
| Replicated and empirical experiment code | The 4.4 runner and empirical modules mapped under `experiments/`. The archived replicated results bind the 4.3 runner hash, even where several inherited source hashes also appear in the 4.4 starting manifest. |
| Tests | The expanded shared Dutilh suite, 4.4 adaptive and empirical suites, and inherited baseline, mixture, optimization and benchmark suites. Edits locate the consolidated modules and configs. |

## Historical implementations

- The early three-method SQLite pilot predates the shared reporter’s trimming and free-drift extensions. Reproduce its original table columns using the archived two-file reporting implementation. The later interval-reporting fields in that implementation can yield a wider CSV schema. The completed main and robustness SQLite checkpoints use the consolidated reporter and retain their original manifests and manifest history.
- The 4.1 archive preserves the pre-change `adaptive_mixture.py` and `mixture.py` in the original `m41-preserved/` path. The 4.3 archive preserves the inherited `mle.py` and `mixture.py` under `m43/inherited-source/`. These copies support source-hash provenance and historical optimizer replay. The 4.2 cross-initialization script and its source-bound checkpoints are likewise preserved. The active regularization verifier replays the stored candidates and validates their source hashes.
- The original empirical variability code is still the one used by the working historical and variability-CV paths. Its historical shared/free-drift fitting procedure remains distinguishable from the joint adaptive empirical fit. The archive also contains the exact old source snapshot for checking identities tied to old paths, versions, and interpreter metadata.

```sh
# Reproduce the early benchmark report in its original three-method schema family.
legacy="$PWD/generated/early_benchmark"
python -B tools/evidence.py --store "$DDM_EVIDENCE" original workspace-3 "$legacy" --prefix ddm_project/benchmark
mkdir -p "$legacy/pilot"
cp archive/records/parameter_recovery/benchmark_pilot/benchmark.sqlite3 "$legacy/pilot/"
(cd "$legacy" && python -B -m ddm_project.benchmark_report pilot)
```

Archived files remain byte-for-byte originals. The manifests identify specific historical versions even when the working package contains a compatible update. Existing public Git history still contains its previously committed large objects. New raw files are delivered through the separate evidence store.
