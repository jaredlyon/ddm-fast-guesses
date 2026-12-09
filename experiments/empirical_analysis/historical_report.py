"""Rebuild the historical Dutilh reports in a separate output directory."""

from pathlib import Path
from shutil import copyfile

from ddm_project import dutilh


ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "archive/records/empirical_analysis/historical"
OUTPUT = ROOT / "generated/empirical_analysis/historical"


def main():
    for name in ("fits", "ordinary_null", "variability_null"):
        target = OUTPUT / name
        target.mkdir(parents=True, exist_ok=True)
        copyfile(RECORDS / name / "fits.jsonl", target / "fits.jsonl")
    fits = OUTPUT / "fits"
    dutilh.report(fits)
    dutilh.report_null(OUTPUT / "ordinary_null", source=fits)
    dutilh.report_null(
        OUTPUT / "variability_null", source=fits, methods=dutilh.VAR_NULL_METHODS,
        title="Real estimates vs simulations with equal t0, each participant's own\n"
              "sv + st0 mixture fit and guess rates · mean and 95% t interval",
    )


if __name__ == "__main__":
    main()
