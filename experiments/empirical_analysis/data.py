"""Freeze the empirical observations and condition-stratified fold assignment."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ddm_project.ddm import CONDITIONS, validate_trials
from ddm_project import dutilh
from experiments.adaptive_mixture.replicated.runner import PLAN

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"
DESIGN = HERE / "design.json"
DATA = ROOT / "data" / "dutilh" / "raw_factorial_data.csv"
CODEBOOK = DATA.with_name("description_variables_factorial_data.txt")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_write(path, body):
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Frozen artifact differs from replay at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(body)
        path.chmod(0o444)


def freeze():
    plan = json.loads(DESIGN.read_text())
    raw = pd.read_csv(DATA, float_precision="round_trip")
    use = raw.ease.eq(plan["subset"]["ease"]) & raw.bias.eq(plan["subset"]["bias"])
    selected = raw.loc[use]
    needed = ["pp", "trial", "ease", "bias", "sa", "rt", "correct", "stim", "resp"]
    if selected[needed].isna().any().any() or not selected.sa.isin([1, 2]).all():
        raise ValueError("Invalid or missing empirical fields")
    if not np.array_equal(selected.correct, selected.stim.eq(selected.resp)):
        raise ValueError("Correctness code disagrees with stimulus/response")
    trials = dutilh.load_trials(DATA)
    validate_trials(trials)
    if not np.array_equal(trials.rt_s, selected.rt):
        raise ValueError("Archived parser changed RT precision")
    trials.insert(0, "trial_id", selected.index + 1)
    trials.insert(2, "session_trial", selected.trial.to_numpy())
    if trials.duplicated(["participant", "session_trial"]).any():
        raise ValueError("Duplicate participant/session identifiers")
    folds = trials[["trial_id", "participant", "condition"]].copy()
    folds["fold"] = -1
    for (participant, condition), rows in trials.groupby(["participant", "condition"]):
        rng = np.random.default_rng([plan["fold_seed"], int(participant), CONDITIONS.index(condition)])
        folds.loc[rng.permutation(rows.index), "fold"] = np.arange(len(rows)) % plan["folds"]
    participants = sorted(map(int, trials.participant.unique()))
    counts = trials.groupby(["participant", "condition"]).rt_s.agg(
        n="size", min_rt_s="min", max_rt_s="max")
    for cutoff in (.15, .20, .25):
        counts[f"under_{int(1000 * cutoff)}ms"] = (
            trials.assign(early=trials.rt_s.lt(cutoff)).groupby(["participant", "condition"]).early.sum())
    counts["correct"] = trials.groupby(["participant", "condition"]).choice.sum()
    counts["error"] = counts.n - counts.correct
    frozen_write(MANIFESTS / "observations.csv", trials.to_csv(index=False).encode())
    frozen_write(MANIFESTS / "folds.csv", folds.to_csv(index=False).encode())
    frozen_write(MANIFESTS / "trial-counts.csv", counts.to_csv().encode())
    fold_counts = folds.groupby(["participant", "condition", "fold"]).size()
    identity = {
        "shared_revision": (MANIFESTS / "shared-revision.txt").read_text().strip(),
        "raw_csv_sha256": checksum(DATA), "codebook_sha256": checksum(CODEBOOK),
        "plan_43_sha256": checksum(PLAN), "design_sha256": checksum(DESIGN),
        "historical_loader_sha256": checksum(Path(dutilh.__file__)),
        "starting_snapshot_sha256": checksum(MANIFESTS / "starting-files.sha256"),
        "raw_rows": len(raw), "selected_rows": len(trials),
        "excluded_other_conditions": len(raw) - len(trials),
        "selected_missing": 0, "selected_rt_exclusions": 0, "participants": participants,
        "preflight_participants": [participants[0], participants[-1]],
        "rt_units": "seconds, unscaled", "choice": {"error": 0, "correct": 1},
        "min_validation_condition_n": int(fold_counts.min()),
        "min_training_condition_n": int((fold_counts.groupby(level=[0, 1]).transform("sum") - fold_counts).min()),
        "trial_id": "one-based source data row, excluding header",
        **{f"{name}_sha256": checksum(MANIFESTS / f"{name}.csv")
           for name in ("observations", "folds", "trial-counts")},
    }
    if participants != list(range(1, 21)) or fold_counts.max() < 1 or fold_counts.min() < 50:
        raise ValueError("Unexpected participant population or inadequate fold size")
    frozen_write(MANIFESTS / "empirical.json", (json.dumps(identity, indent=2) + "\n").encode())
    return identity


def load():
    identity = json.loads((MANIFESTS / "empirical.json").read_text())
    inputs = {"observations": MANIFESTS / "observations.csv", "folds": MANIFESTS / "folds.csv",
              "raw_csv": DATA, "codebook": CODEBOOK, "design": DESIGN, "plan_43": PLAN}
    for key, path in inputs.items():
        if checksum(path) != identity[f"{key}_sha256"]:
            raise ValueError(f"Frozen empirical input changed at {path}")
    data = pd.read_csv(inputs["observations"], float_precision="round_trip")
    folds = pd.read_csv(inputs["folds"])
    merged = data.merge(folds, on=["trial_id", "participant", "condition"], validate="one_to_one")
    if len(merged) != len(data) or len(folds) != len(data):
        raise ValueError("Fold rows do not match observation rows")
    return merged, identity


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
