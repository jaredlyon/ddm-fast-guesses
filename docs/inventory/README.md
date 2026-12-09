# Source and artifact inventory

These are tab-separated indexes. Use `gzip -dc` on a compressed index to inspect it. SHA-256 identifies the original bytes. Each hash is a filename under the evidence store’s `objects/` directory.

| File | Look up |
| --- | --- |
| [sources.tsv.gz](sources.tsv.gz) | Original path, source, hash, size, and selected path when identical bytes appear in the integration mapping |
| [locations.tsv.gz](locations.tsv.gz) | Chosen input for each consolidated path before path-related edits |
| [duplicate-files.tsv.gz](duplicate-files.tsv.gz) | Every additional original path with identical bytes, paired with its first inventoried source |
| [consolidated-document-duplicates.tsv](consolidated-document-duplicates.tsv) | Redundant development document copies removed from the working tree |
| [large-artifacts.tsv.gz](large-artifacts.tsv.gz) | Materializable raw artifacts and the largest retained working results |
| [git-changes.tsv.gz](git-changes.tsv.gz) | Path-level additions, deletions, modifications and exact renames relative to the shared base. The index omits its own entry. |
| [original-review-archives.tsv](original-review-archives.tsv) | Checksums of the five supplied review tarballs. Their regular research files are indexed by archive member. |

`shared` paths are relative to the shared Git root. `workspace-1` through `workspace-4-4` are relative to each development workspace. `review-*` labels refer to paths inside the original portable bundles with the archive’s enclosing directory removed. A blank selected path means the original file is accessible by its hash or original-location restore. The location index records the source of edited active files as it existed before consolidation.

```sh
gzip -dc docs/inventory/sources.tsv.gz | rg 'SOURCE.sha256|INHERITED.sha256|starting-files.sha256'
gzip -dc docs/inventory/large-artifacts.tsv.gz | rg 'trial-posteriors|cv-trial-scores|benchmark.sqlite3'
python -B tools/evidence.py --store "$DDM_EVIDENCE" original workspace-4-2 generated/source_check --prefix m42-logs/
```

## Storage categories

- **Working results.** Compact original summaries, figures, participant and fold diagnostics, frozen study plans and provenance manifests.
- **Raw checkpoints.** Original SQLite, JSON, JSONL, per-fit summaries, held-out observation records, and stored empirical posteriors and scores. The replicated checkpoints are the largest group, followed by the empirical checkpoints and the fixed-window benchmarks.
- **Historical analyses and intermediates.** Detailed start and allocation tables, cross-initialized fits, empirical preflight tables, earlier source variants, and draft paper exports.
- **Execution evidence.** Original process and numerical-replay logs, stage exit records, runtimes, and hash manifests. Their bytes can be restored using the original source label and prefix.
- **Disposable state.** Installed packages, Git internals, locks, PID files, and ordinary runtime caches were excluded. The 19 cache files explicitly pinned by an inherited manifest were retained as source evidence.
