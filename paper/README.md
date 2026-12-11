# Manuscript and report figures

[report.pdf](report.pdf) is the submitted project report. Its LaTeX source is `main.tex` with `references.tex`, the figures in `figures/`, and the NeurIPS 2025 style file (`preprint` option). Upload these files to Overleaf, or compile `main.tex` with any LaTeX distribution, to rebuild the PDF.

`make_figures.py` renders the figures of the earlier hand-edited methods and results draft and checks its numeric claims. Run it from the repository root with `python -B -m paper.make_figures`. It writes new figures and tables under `generated/report_draft/`. [Regeneration instructions](../docs/reproducibility.md#regenerate-figures-and-claim-tables) · [Original claim verification](../results/report_draft/tables/numeric_claims.md) · [Empirical report material](../docs/history/4-4/REPORT_EMPIRICAL_RESULTS.md)
