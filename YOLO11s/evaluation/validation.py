"""Compare online validation with each selected head's own fit-time validation export."""
import csv
from layout import ROOT, read, sha, write
from paper_replay import flag


def compare_fit_validation(seed, job, options, predictions, weights, archived, dest):
    errors = []
    checked = []
    manifest = read(ROOT / "environment/files.sha256.json") if archived else {}
    for name, option in options.items():
        head = option["head"]
        if archived and head == "ours":  # The dual-pooling reference is checked separately on the released weights.
            continue
        if archived:
            path = ROOT / f"evaluation/reference/seed{seed}/validation/{head}.csv"
            digest = manifest[str(path.relative_to(ROOT))]
        else:
            folder = job / f"runs/d{seed}/{head}"
            path = folder / "val.csv"
            digest = read(folder / "TRAIN_ACCEPTANCE.json")["outputs"]["val.csv"]
        if sha(path) != digest:
            raise ValueError(f"Fit-time validation checksum differs: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            refs = list(csv.DictReader(stream))
        rows = predictions[name]
        if len(rows) != 636 or len(rows) != len(refs):
            raise ValueError(f"Incomplete validation for {name}")
        for row, ref in zip(rows, refs):
            fields = (str(row["image_id"]), row["image_sha256"], row["label"], row["q"],
                      row["candidate_count"], row["base"], row["eligible"], row["branch"],
                      row["prediction"], row["tau1_hex"], row["tau0_hex"], weights[head])
            expected = (ref["image_id"], ref["image_sha256"], int(ref["label"]), flag(ref["q"]),
                        int(ref["candidate_count"]), flag(ref["pred_M0"]), flag(ref["eligible"]),
                        flag(ref["branch"]), flag(ref["prediction"] if option["decision"] == "joint" else ref["branch"]), ref["threshold_hex"],
                        ref["tau0_hex"], ref["selected_sha256"])
            # The original YOLO comparison uses the fit-time value for the relative tolerance.
            close = all(abs(float(ref[k]) - row[k]) <= 1e-6 + 1e-5 * abs(float(ref[k])) for k in ("s0", "score"))
            if fields != expected or not close:
                errors.append(dict(option=name, image_id=row["image_id"],
                                   online_score=row["score"], fit_score=float(ref["score"])))
        checked.append(name)
    write(dest / "val_heads_replay.json", dict(status="FAIL" if errors else "PASS",
          seed=seed, options=checked, errors=errors))
    if errors:
        raise ValueError(f"{len(errors)} fit-time prediction mismatches; see {dest}/val_heads_replay.json")

