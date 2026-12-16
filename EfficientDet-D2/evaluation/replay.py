"""Match the per-image checks and decision views used by the EfficientDet-D2 experiment."""
import csv
import math
from layout import ROOT, csv_out, read, sha, write


def flag(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6)


def reference(seed, split, head, rows):
    path = ROOT / f"evaluation/reference/seed{seed}" / split / (head + ".csv")
    checksum = read(ROOT / "environment/files.sha256.json")[str(path.relative_to(ROOT))]
    if sha(path) != checksum:
        raise ValueError(f"Published reference checksum differs: {path}")
    return aligned(path, rows)


def aligned(path, rows):
    with path.open(newline="") as f:
        refs = list(csv.DictReader(f))
    if len(refs) != len(rows):
        raise ValueError(f"Prediction count differs: {path}")
    for actual, ref in zip(rows, refs):
        if (str(actual["image_id"]), actual["image_sha256"], actual["label"]) != (
                ref["image_id"], ref["image_sha256"], int(ref["label"])):
            raise ValueError(f"Image order or identity differs: {path}, {actual['image_id']}")
    return refs


def released_g3(seed, split, cfg, predictions, weight, dest):
    rows = predictions["ours"]
    refs = reference(seed, split, "ours", rows)
    errors = []
    for row, ref in zip(rows, refs):
        if (not row["eligible"] or ref["selected_sha256"] != weight or ref["detector_sha256"] != cfg["checkpoint_sha256"]
                or ref["tau0_hex"] != row["tau0_hex"] or ref["tau1_hex"] != row["tau1_hex"]
                or not near(row["s0"], ref["s0"]) or not near(row["score"], ref["s1"])
                or (row["q"], row["base"], row["branch"], row["prediction"]) !=
                   tuple(flag(ref[key]) for key in ("q", "pred_M0", "pred_M1", "pred_OR"))):
            errors.append(row["image_id"])
    write(dest / (split + "_replay.json"), dict(images=len(rows), mismatches=errors,
                                                status="FAIL" if errors else "PASS"))
    if errors:
        raise ValueError(f"EfficientDet-D2 detector/Ours archive comparison failed on {len(errors)} images")


def fit_validation(seed, job, options, predictions, weights, archived, dest):
    checked = []
    for name, option in options.items():
        head = option["head"]
        if archived and head == "ours":
            continue  # Checked above using the released dual-pooling reference.
        rows = predictions[name]
        if archived:
            refs = reference(seed, "val", head, rows)
        else:
            folder = job / f"runs/d{seed}" / head
            path = folder / "val.csv"
            if sha(path) != read(folder / "TRAIN_ACCEPTANCE.json")["outputs"]["val.csv"]:
                raise ValueError(f"Fit-time validation checksum differs: {path}")
            refs = aligned(path, rows)
        for row, ref in zip(rows, refs):
            if (weights[head] != ref["selected_sha256"] or row["tau1_hex"] != ref["threshold_hex"]
                    or (row["q"], row["eligible"], row["branch"], row["prediction"]) !=
                       tuple(flag(ref[k]) for k in ("q", "eligible", "branch",
                            "prediction" if option["decision"] == "joint" else "branch"))
                    or not near(row["score"], ref["score"])):
                raise ValueError(f"Online validation differs from {head} fit for image {row['image_id']}")
        checked.append(name)
    write(dest / "val_heads_replay.json", dict(status="PASS", options=checked))


def compare_to_paper(seed, predictions, options, dest):
    result = []
    for name, rows in predictions.items():
        head = "ours" if name == "baseline" else options[name]["head"]
        refs = reference(seed, "final_test", head, rows)
        if name == "baseline":
            key = "pred_M0"
        elif head == "ours":
            key = "pred_OR" if options[name]["decision"] == "joint" else "pred_M1"
        else:
            key = "prediction"
        expected = [flag(r[key]) for r in refs]
        live = [r["prediction"] for r in rows]
        def f1(values):
            tp = sum(r["label"] and positive for r, positive in zip(rows, values))
            return 200 * tp / (sum(r["label"] for r in rows) + sum(values))
        result.append(dict(option=name, seed=seed, images=len(rows), paper_F1_pct=f1(expected),
                           run_F1_pct=f1(live), delta_F1_pp=f1(live)-f1(expected),
                           changed_decisions=sum(a != b for a, b in zip(live, expected))))
    csv_out(dest / "paper_comparison.csv", result)

