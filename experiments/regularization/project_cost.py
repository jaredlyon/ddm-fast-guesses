"""Project replicated evaluation from observed diagnostic fit times and kernel timing."""
import csv
import json
from pathlib import Path
from statistics import median


root = Path(__file__).resolve().parents[2]
output = root / "generated/regularization"
output.mkdir(parents=True, exist_ok=True)
methods = {"ordinary", "trim250", "fixed_uniform", "adaptive_flat", "beta_1_9", "combined_9"}
with (root / "results/regularization/analysis/independent-fits.csv").open() as file:
    rows = [row for row in csv.DictReader(file) if row["method"] in methods]
by_dataset = {}
for row in rows:
    by_dataset.setdefault(row["dataset"], []).append(row)
assert len(by_dataset) == 7 and all(len(records) == len(methods) for records in by_dataset.values())

per_dataset = [sum(float(row["seconds"]) + float(row["probe_seconds"] or 0) for row in records)
               for records in by_dataset.values()]
baseline = median(per_dataset)
projection = {}
for n, multipliers in ((100, (1., 1.)), (400, (1., 1.5))):
    projection[str(n)] = {"per_dataset_seconds": [baseline * m for m in multipliers],
                          "calibration_worker_hours": [baseline * m * 200 / 3600 for m in multipliers],
                          "evaluation_worker_hours": [baseline * m * 160 / 3600 for m in multipliers],
                          "ideal_ten_way_wall_hours": [baseline * m * 360 / 36000 for m in multipliers]}
result = {"methods": sorted(methods), "per_dataset_observed_seconds": per_dataset,
          "cost_with_shared_reference": projection,
          "profiling_400_to_100_evaluation_ratio": {}}
profile = json.loads((root / "results/regularization/analysis/objective-profile.json").read_text())
for key in profile["100"]:
    result["profiling_400_to_100_evaluation_ratio"][key] = profile["400"][key] / profile["100"][key]
(output / "benchmark-cost.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
