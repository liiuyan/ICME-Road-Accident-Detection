"""Compute each seed first, then average seed-level metrics, just as in the paper."""
from pathlib import Path
import csv
import statistics
from layout import csv_out, read
from evaluation.fixed_fp import fixed_fp
from cvpr_exp.evaluation_rules import metrics


def summarize(rows, method, seed, tau0):
    values = metrics([int(r["label"]) for r in rows], [r["prediction"] for r in rows])
    record = {"seed": seed, "option": method, **values}
    budget = None
    if method in ("ours", "row4"):
        inputs = [dict(label=r["label"], pred_OR=str(r["prediction"]), pred_M0=str(r["base"]),
                       tau0_hex=tau0, s0_hex=float(r["s0"]).hex(), q=str(r["q"])) for r in rows]
        budget = fixed_fp(inputs, seed)
        budget["joint_detected"] = sum(int(r["label"]) for r in rows) - budget["Ours_FN"]
        budget["detector_detected"] = budget["joint_detected"] - budget["gap"]
    return record, budget


def aggregate(dest, seeds, seed_outputs):
    records, budgets, resources = [], [], []
    for seed, path in zip(seeds, seed_outputs):
        result = read(path)
        records.extend(result["metrics"])
        if result["fixed_fp"] is not None:
            budgets.append(result["fixed_fp"])
        resources.extend(result["resources"])
    csv_out(dest / "per_seed.csv", records)
    csv_out(dest / "fixed_fp_per_seed.csv", budgets)
    if budgets:
        csv_out(dest / "fixed_fp_mean.csv", [{key: statistics.mean(b[key] for b in budgets)
                 for key in ("fp_limit", "detector_detected", "joint_detected", "gap")}])
    csv_out(dest / "resources_per_seed.csv", resources)
    means = []
    for option in dict.fromkeys(r["option"] for r in records):
        group = [r for r in records if r["option"] == option]
        row = {"option": option, "n_seeds": len(group)}
        for k in ("F1","Precision","Recall"):
            percentages = [r[k]*100 for r in group]
            row[k+"_mean_pct"] = statistics.mean(percentages)
            row[k+"_sd_pp"] = statistics.stdev(percentages) if len(group)>1 else ""
        means.append(row)
    csv_out(dest / "paper_metrics.csv", means)
    if resources:
        costs = []
        for head in dict.fromkeys(r["head"] for r in resources):
            group = [r for r in resources if r["head"]==head]
            costs.append(dict(head=head, total_parameters=group[0]["total"],
                              trainable_parameters=group[0]["trainable"],
                              mean_pure_training_min=statistics.mean(r["train_seconds"] for r in group)/60))
        csv_out(dest / "resources_mean.csv", costs)

