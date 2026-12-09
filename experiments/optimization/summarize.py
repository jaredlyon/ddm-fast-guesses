"""Consolidate checkpoint results without changing the underlying records."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import math

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generated/optimization"
PILOT_INPUT = ROOT / "results/adaptive_mixture/pilot"
CHECKPOINTS = ROOT / "archive/records/optimization"
PILOT = ["clean", "greater", "lognormal", "gamma", "separated", "partial"]
NAMES = ("drift", "a_speed", "a_accuracy", "t0_speed", "t0_accuracy", "pi_speed", "pi_accuracy", "mu", "sigma")
METHODS = ["legacy_em", "legacy_direct", "direct", "em_direct", "direct_em", "matched_uniform"]


def write(name, records):
    if not records:
        return
    keys = list(dict.fromkeys(k for record in records for k in record))
    with (OUT / name).open("w") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def collect(folder):
    fits, attempts, posteriors, traces = [], [], [], []
    for path in sorted((CHECKPOINTS / folder.removeprefix("m41-")).glob("*/*.json")):
        d = json.loads(path.read_text())
        method = d["configuration"]["method"]
        ident = {"dataset": path.stem, "method": method, "configuration": path.parent.name}
        s = d.get("summary", {})
        nested, init = d.get("reference", {}), d.get("initialization", {})
        hist = d.get("historical", {})
        weighted = s.get("weighted_evaluations")
        observed = s.get("observed_evaluations")
        flat = [(i + 1, j + 1, stage, a.get("coordinate_probe") if len(a["stages"]) == 1 else None)
                for i, a in enumerate(d["attempts"]) for j, stage in enumerate(a["stages"])]
        if hist:
            flat = [(i + 1, 1, a, None) for i, a in enumerate(hist["attempts"])]
            weighted = sum(o["evaluations"] for a in hist["attempts"] for o in a["optimizations"])
            observed = sum(len(a["history"]) for a in hist["attempts"])
        if method == "matched_uniform":
            observed = sum(o["evaluations"] for o in s.get("attempts", []))
        fit_truth = {}
        if "path" in d["dataset"]:
            original = json.loads((PILOT_INPUT / Path(d["dataset"]["path"]).name).read_text())
            rates = d["generation"]["rates"]
            for condition in ("speed", "accuracy"):
                fit_truth[f"realized_{condition}_rate"] = original["realized_rates"][condition]
                estimate = s.get("estimate", {}).get(f"pi_{condition}")
                if estimate is not None:
                    fit_truth[f"{condition}_rate_error_vs_nominal"] = estimate - rates[condition]
                    fit_truth[f"{condition}_rate_error_vs_realized"] = estimate - original["realized_rates"][condition]
            generated = original["generated_distribution"]
            fitted = s.get("distribution")
            if generated and fitted:
                fit_truth["fitted_quantile_errors_ms"] = [
                    1000 * (a - b) for a, b in zip(fitted["quantile_s"], generated["quantile_s"])]
                if d["generation"]["distribution"]["family"] == "lognormal":
                    mu, sigma = d["generation"]["distribution"]["parameters"]
                    fit_truth["mu_error"] = s["estimate"]["mu"] - mu
                    fit_truth["sigma_error"] = s["estimate"]["sigma"] - sigma
        fits.append({**ident, **fit_truth, **{k: v for k, v in s.items()
                               if k not in ("posterior", "estimate", "classification", "attempts")},
                     **s.get("estimate", {}), **s.get("classification", {}),
                     "complete": d["complete"], "state": s.get("state", "incomplete"),
                     "starts_finished": len(d["attempts"]) or len(hist.get("attempts", [])),
                     "load_start": d["load_start"], "load_finish": d.get("load_finish"),
                     "historical": bool(hist), "bounds": d["configuration"].get("bounds", {}),
                     "observed_evaluations": observed, "weighted_evaluations": weighted,
                     "nested_seconds": nested.get("seconds"), "nested_evaluations": nested.get("evaluations"),
                     "initialization_seconds": init.get("seconds"),
                     "trimmed_evaluations": (init.get("trimmed_mle") or {}).get("evaluations"),
                     "nested_likelihood": nested.get("log_likelihood"),
                     "nested_delta_t0_ms": nested.get("delta_t0_ms"), "nested_delta_a": nested.get("delta_a")})
        config_bounds = d["configuration"].get("bounds", {})
        box = [
            *config_bounds.get("ddm", [[-4, 4], [.25, 2.5], [.25, 2.5], [0, .8], [0, .8]]),
            *config_bounds.get("rates", [[0, .5], [0, .5]]),
            config_bounds.get("mu", [-2.995732273553991, -.2231435513142097]),
            config_bounds.get("sigma", [.08, 1.]),
        ]
        for i, j, stage, probe in flat:
            trace = stage.get("trace", [])
            history = stage["history"]
            score = history[-1] if history else None
            is_em = bool(trace) or bool(hist)
            estimate = stage["estimate"]
            values = [estimate["ddm"][name] for name in NAMES[:5]]
            values += [*estimate["rates"], *[estimate["guess"][name] for name in NAMES[-2:]]]
            hits = {name: side for name, v, pair in zip(NAMES, values, box)
                    for side, b in zip(("lower", "upper"), pair) if abs(v - b) <= 1e-5}
            attempts.append({**ident, "start": i, "stage": j, "bound_hits": hits,
                             **{k: stage.get(k) for k in ("initial", "estimate", "status", "success", "seconds")},
                             "log_likelihood": score, "gain_over_nested": (
                                 None if score is None or nested.get("log_likelihood") is None
                                 else score - nested["log_likelihood"]),
                             "observed_evaluations": stage.get("observed_evaluations", len(history)),
                             "weighted_evaluations": sum(o["evaluations"] for o in stage["optimizations"]) if is_em else 0,
                             "weighted_seconds": sum(x["weighted_seconds"] for x in trace) if trace else None,
                             "coordinate_probe": probe, "em_steps": max(0, len(history) - 1) if is_em else 0})
            for k, row in enumerate(trace):
                traces.append({**ident, "start": i, "stage": j, "iteration": k + 1, **row})
        for i, (trial, label, prob) in enumerate(zip(d["observations"], d["labels"], s.get("posterior", []))):
            posteriors.append({**ident, "row": i, **trial, "generating_guess": label, "posterior": prob})
    for suffix, rows in [("fits", fits), ("starts", attempts), ("posteriors", posteriors), ("em-traces", traces)]:
        write(f"{folder}-{suffix}.csv", rows)
    return fits, attempts, traces


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def row(values):
    return "| " + " | ".join(map(str, values)) + " |"


def sensitivity_name(bounds):
    if "sigma" in bounds:
        return f"scale ≥ {bounds['sigma'][0]:.2f}"
    if "mu" in bounds:
        return "median 80–400 ms"
    if "rates" in bounds:
        return "rates ≤ .15"
    return "scale ≥ .08"


def feasible(candidate, bounds):
    box = [
        *bounds.get("ddm", [(-4, 4), (.25, 2.5), (.25, 2.5), (0, .8), (0, .8)]),
        *bounds.get("rates", [(0, .5), (0, .5)]),
        bounds.get("mu", [math.log(.05), math.log(.8)]),
        bounds.get("sigma", [.08, 1.]),
    ]
    return all(low - 1e-12 <= candidate[name] <= high + 1e-12
               for name, (low, high) in zip(NAMES, box))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fits, attempts, traces = collect("m41-pilot")
    sensitivity, _, _ = collect("m41-sensitivity")
    tiny, _, _ = collect("m41-tiny")
    lookup = {(r["dataset"], r["method"]): r for r in fits}
    cells = [f"{case}-{shift}" for case in PILOT for shift in ("00", "40")]
    lines = ["# Milestone 4.1 results", "", "## Pilot status and observed log likelihood", "",
             row(["Dataset", "Nested MLE", "Legacy EM", "Legacy Powell", "Data-driven Powell", "EM then Powell", "Powell then EM", "Matched uniform"]),
             row(["---"] + ["---:"] * 7)]
    for case in cells:
        entries = [lookup.get((case, method), {}) for method in METHODS]
        ref = next((r["nested_likelihood"] for r in entries if r.get("nested_likelihood") is not None), None)
        scores = [num(r.get("log_likelihood")) + {"finite_incumbent": " †", "failed": " ×"}.get(r.get("state"), "") for r in entries]
        lines.append(row([case, num(ref), *scores]))
    lines += ["", "† finite incumbent. × failed. A dash indicates no completed result.",
              "", "## Computational cost", "",
              row(["Method", "Converged / finite / failed", "Median optimizer wall s", "Median observed evaluations", "Median weighted evaluations"]),
              row(["---"] + ["---:"] * 4)]
    for method in METHODS:
        subset = [r for r in fits if r["method"] == method and r["complete"]]
        def med(key):
            values = [r[key] for r in subset if r.get(key) is not None]
            return num(median(values), 1) if values else "—"
        counts = " / ".join(str(sum(r["state"] == s for r in subset)) for s in ("converged", "finite_incumbent", "failed"))
        lines.append(row([method, counts, med("seconds"), med("observed_evaluations"), med("weighted_evaluations")]))
    lines += ["", "## Paired optimizer comparisons", "",
              row(["New procedure", "Reference", "Pairs", "Higher / tied / lower likelihood", "Median wall ratio vs reference", "Median total objective-call ratio"]),
              row(["---", "---"] + ["---:"] * 4)]
    for method, baseline in [("legacy_direct", "legacy_em"), ("direct", "legacy_direct"),
                             ("em_direct", "direct"), ("direct_em", "direct")]:
        pairs = [(lookup.get((case, method), {}), lookup.get((case, baseline), {}))
                 for case in cells]
        pairs = [(a, b) for a, b in pairs if a.get("log_likelihood") is not None and b.get("log_likelihood") is not None]
        if not pairs:
            continue
        scores = [a["log_likelihood"] - b["log_likelihood"] for a, b in pairs]
        counts = [sum(delta > 1e-4 for delta in scores), sum(abs(delta) <= 1e-4 for delta in scores),
                  sum(delta < -1e-4 for delta in scores)]
        def calls(r):
            return (r.get("observed_evaluations") or 0) + (r.get("weighted_evaluations") or 0)
        lines.append(row([method, baseline, len(pairs), " / ".join(map(str, counts)),
                          num(median(a["seconds"] / b["seconds"] for a, b in pairs), 2),
                          num(median(calls(a) / calls(b) for a, b in pairs), 2)]))
    lines += ["", "The likelihood comparison uses a 0.0001 difference threshold. "
              "Total objective calls add observed and weighted evaluations and exclude responsibility calls. These calls have different costs.",
              "", "Optimizer time excludes initialization, scoring, checkpoint I/O, and diagnostic probes. "
              "Legacy EM timings include seven historical measurements. Historical per-start time and E-step counts were unrecorded. Historical observed counts are reconstructed from accepted histories.",
              "", "## Likelihood and generating-parameter recovery", "",
              row(["Dataset", "Highest adaptive likelihood method", "Gain over MLE", "Δt0 error ms", "Δa error", "MLE Δt0 error ms", "MLE Δa error"]),
              row(["---", "---"] + ["---:"] * 5)]
    paired_recovery = []
    for c in cells:
        completed = [r for r in fits if r["dataset"] == c and r["method"] != "matched_uniform" and r.get("log_likelihood") is not None]
        if completed:
            best = max(completed, key=lambda r: r["log_likelihood"])
            base_t, base_a = best["nested_delta_t0_ms"], best["nested_delta_a"]
            em = lookup.get((c, "legacy_em"), {})
            if em.get("log_likelihood") is not None and best["log_likelihood"] - em["log_likelihood"] > 1e-4:
                paired_recovery.append([c, num(best["log_likelihood"] - em["log_likelihood"]),
                                        num(abs(best["t0_error_ms"]) - abs(em["t0_error_ms"]), 2),
                                        num(abs(best["delta_a_error"]) - abs(em["delta_a_error"])),
                                        num(best.get("speed_rate_error_vs_nominal")),
                                        num(best.get("accuracy_rate_error_vs_nominal"))])
            lines.append(row([c, best["method"], num(best["gain_over_nested"]), num(best["t0_error_ms"], 2),
                              num(best["delta_a_error"]), num(None if base_t is None else base_t - int(c[-2:]), 2),
                              num(None if base_a is None else base_a - .45)]))
    if paired_recovery:
        lines += ["", "Among cells with a meaningful likelihood gain over legacy EM, negative changes in absolute recovery error indicate better recovery.",
                  "", row(["Dataset", "Likelihood gain over EM", "Change in absolute Δt0 error ms",
                           "Change in absolute Δa error", "Best speed rate error", "Best accuracy rate error"]),
                  row(["---"] + ["---:"] * 5)]
        lines.extend(row(values) for values in paired_recovery)
    lines += ["", "## Matched fixed-window comparator", "",
              row(["Dataset", "Historical fixed-window log likelihood", "Matched log likelihood", "Matched speed rate", "Matched accuracy rate"]),
              row(["---"] + ["---:"] * 4)]
    for c in cells:
        historical = json.loads((PILOT_INPUT / f"{c}.json").read_text())["fits"].get("fixed_common", {})
        matched = lookup.get((c, "matched_uniform"), {})
        lines.append(row([c, num(historical.get("log_likelihood")), num(matched.get("log_likelihood")),
                          num(matched.get("pi_speed")), num(matched.get("pi_accuracy"))]))
    lines += ["", "## Constraint sensitivity", "",
              row(["Dataset", "Constraint change", "Log likelihood", "Δt0 ms", "Δa", "Speed / accuracy guess rates", "Median ms", "Scale", "Ordinary FP", "Mean ordinary posterior"]),
              row(["---", "---"] + ["---:"] * 8)]
    envelopes = []
    for c in ["clean-40", "separated-00", "lognormal-00", "greater-00", "greater-40"]:
        group = [lookup.get((c, "direct"), {})] + [r for r in sensitivity if r["dataset"] == c]
        group = [r for r in group if r.get("log_likelihood") is not None]
        for r in group:
            if not r.get("complete"):
                continue
            b = r["bounds"]
            name = sensitivity_name(b)
            feasible_best = max((candidate for candidate in group if feasible(candidate, b)),
                                key=lambda candidate: candidate["log_likelihood"], default=r)
            gain = feasible_best["log_likelihood"] - r["log_likelihood"]
            if gain > 1e-4:
                envelopes.append([c, name, sensitivity_name(feasible_best["bounds"]), num(gain)])
            dist = r.get("distribution")
            lines.append(row([c, name, num(r.get("log_likelihood")), num(r.get("delta_t0_ms"), 2), num(r.get("delta_a")),
                              f"{num(r.get('pi_speed'))} / {num(r.get('pi_accuracy'))}",
                              num(1000 * dist["quantile_s"][2], 1) if dist else "—", num(r.get("sigma")),
                              r.get("fp", "—"), num(r.get("mean_posterior_ordinary"))]))
    lines += ["", "Ordinary FP counts ordinary rows with contaminant posterior ≥ 0.5. "
              "The posterior tables contain trial-level probabilities and the original labels."]
    if envelopes:
        lines += ["", "Every row below identifies a higher-scoring tested candidate feasible in the target box. "
                  "The gain measures residual search error relative to a known candidate because the objective is identical.",
                  "", row(["Dataset", "Target box", "Feasible candidate from", "Available gain"]), row(["---"] * 4)]
        lines.extend(row(values) for values in envelopes)
    lines += ["", "## EM diagnostics", ""]
    weighted = [a["weighted_seconds"] / a["seconds"] for a in attempts if a.get("weighted_seconds") and a["seconds"]]
    if weighted:
        lines.append(f"Median weighted-DDM share across instrumented EM stages was {median(weighted):.1%}.")
    if traces:
        lines.append(f"The smallest positive DDM responsibility recorded was {min(r['min_positive_ddm_weight'] for r in traces):.3g}.")
        trajectories = defaultdict(list)
        for event in traces:
            if "candidate" in event:
                trajectories[event["dataset"], event["method"], event["start"], event["stage"]].append(event)
        changes = []
        for identity, events in trajectories.items():
            if len(events) < 2:
                continue
            previous, end = events[-2:]
            changes.append({
                **dict(zip(("dataset", "method", "start", "stage"), identity)),
                "em_steps": len(events),
                "last_likelihood_gain": end["likelihood"] - previous["likelihood"],
                "last_max_probability_change": end["responsibility_max_change"],
                "last_max_t0_change_ms": 1000 * max(
                    abs(a - b) for a, b in zip(previous["candidate"][3:5], end["candidate"][3:5])),
                "last_max_rate_change": max(
                    abs(a - b) for a, b in zip(previous["candidate"][5:7], end["candidate"][5:7])),
                "last_mu_change": end["candidate"][7] - previous["candidate"][7],
                "last_sigma_change": end["candidate"][8] - previous["candidate"][8],
                "last_speed_t0_headroom_ms": 1000 * (end["weighted_t0_ceiling"][0] - end["candidate"][3]),
            })
        write("em-final-step-diagnostics.csv", changes)
    probes = [a for a in attempts if a["success"] and a.get("coordinate_probe")]
    improved = [a for a in probes if a["coordinate_probe"]["gain"] > 1e-4]
    lines.append(f"{len(improved)} of {len(probes)} successful, newly probed single-stage starts admitted a coordinate gain above 0.0001.")
    historical_path = ROOT / "results/optimization/analysis/historical-probes.json"
    if historical_path.exists():
        history = json.loads(historical_path.read_text())
        converged = [h for h in history if h["status"] == "converged"]
        gaps = [h for h in converged if h["probe"]["gain"] > 1e-4]
        lines.extend(["", f"{len(gaps)} of {len(converged)} historically converged starts admitted a coordinate gain above 0.0001.",
                      "", row(["Dataset", "Start", "EM stopping gain", "Probe gain", "Coordinate", "Speed t0 headroom (ms)"]),
                      row(["---"] + ["---:"] * 5)])
        for h in gaps:
            coordinate = NAMES[h["probe"]["changed_coordinates"][0]]
            lines.append(row([h["dataset"], h["start"], num(h["recorded_gain"], 8), num(h["probe"]["gain"], 6),
                              coordinate, num(1000 * h["t0_headroom_s"][0], 6)]))
    lines += ["", "## Tiny benchmark", ""]
    for r in tiny:
        total = sum(r.get(k) or 0 for k in ("seconds", "nested_seconds", "initialization_seconds"))
        lines.append(f"- {r['dataset']} produced {r['state']} with {num(r.get('seconds'), 2)} optimizer wall seconds and {total:.2f} seconds including initialization.")
    paired = [r for r in fits if r["method"] == "direct" and r["complete"]]
    if paired:
        cost = median(r["seconds"] for r in paired)
        lines += ["", "## Replication cost projection", "",
                  f"The available 100-trial-per-condition data-driven Powell runs have a median optimizer cost of {cost:.1f} wall seconds under pilot load.",
                  f"A 12-cell block with 40 replicates and two searches at that cost represents about {12 * 40 * 2 * cost / 3600:.1f} worker-hours before initialization and checkpoint overhead. The actual cost depends on the scenario and worker count."]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
