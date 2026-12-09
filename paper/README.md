# Manuscript and report figures

`main.tex`, `neurips_2025.sty`, and `introduction.md` are the existing Overleaf draft from the shared Git repository. The separately revised ChatGPT Work manuscript was unavailable at integration time, so this draft is awaiting replacement. The historical compiled PDF and original Overleaf ZIP are preserved in the evidence archive.

Upload `main.tex` and the adjacent style file to Overleaf to work with the existing draft. The empirical results text is preserved as a research record. [Empirical report material](../docs/history/4-4/REPORT_EMPIRICAL_RESULTS.md)

Generate the historical report figures and claim ledger from the repository root with `python -B -m paper.make_figures`. This command checks the numeric claims against the historical methods and results draft and writes new figures and tables under `generated/report_draft/`. The empirical and replicated simulation figure commands have separate output directories. [Regeneration instructions](../docs/reproducibility.md#regenerate-figures-and-claim-tables) · [Original claim verification](../results/report_draft/tables/numeric_claims.md)
