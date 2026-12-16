"""Compare live image predictions with the verified paper exports, by image identity."""
import csv
import math

from layout import csv_out, read, sha, write


def reference_rows(root, path, actual):
    manifest = read(root / "environment/files.sha256.json")
    if sha(path) != manifest[str(path.relative_to(root))]:
        raise ValueError(f"Reference checksum differs: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    by_id = {r["image_id"]: r for r in records}
    ids = [str(r["image_id"]) for r in actual]
    if len(set(ids)) != len(ids) or len(by_id) != len(records) or set(ids) != set(by_id):
        raise ValueError(f"Reference and inference have different image inventories: {path}")
    aligned = [by_id[i] for i in ids]
    for row, ref in zip(actual, aligned):
        if row["image_sha256"] != ref["image_sha256"] or row["label"] != int(ref["label"]):
            raise ValueError(f"Image identity differs: {row['image_id']}")
    return aligned


def flag(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def check_released(root, model, seed, split, detector, predictions, dest):
    """Validate released weights without replacing live scores or decisions."""
    rtdetr = model == "RT-DETR-R18"
    directory = root / "evaluation/reference" / f"seed{seed}"
    filename = f"historical_{split}.csv" if rtdetr or split == "val" else "g3.csv"
    path = directory / filename
    live = predictions["ours"]
    refs = reference_rows(root, path, live)
    head = read(root / f"checkpoints/heads/seed{seed}/ours.json")
    problems, boundaries = [], []
    largest0 = largest1 = 0.
    # Only native validation predictions survived for this detector. Never use a
    # different classifier run to fill the missing joint validation records.
    native_only = rtdetr and split == "val"
    for row, ref in zip(live, refs):
        if not row["eligible"]:
            raise ValueError(f"Missing whole-image classification at {row['image_id']}")
        if native_only:
            delta = abs(row["s0"] - float.fromhex(ref["s0_hex"]))
            largest0 = max(largest0, delta)
            if (ref["detector_sha256"] != detector["checkpoint_sha256"]
                    or ref["tau0_hex"] != row["tau0_hex"]
                    or not math.isfinite(delta) or delta > 1e-5
                    or (row["q"], row["base"]) != (flag(ref["q"]), flag(ref["pred_M0"]))):
                problems.append(dict(image_id=row["image_id"], s0=row["s0"], reference_s0=ref["s0"]))
            continue
        if (ref["detector_sha256"] != detector["checkpoint_sha256"]
                or ref["head_sha256"] != head["selected_sha256"]
                or row["tau0_hex"] != ref["tau0_hex"] or row["tau1_hex"] != ref["tau1_hex"]):
            raise ValueError(f"Released weight or threshold differs at {row['image_id']}")
        ref0, ref1 = float.fromhex(ref["s0_hex"]), float.fromhex(ref["s1_hex"])
        raw0, raw1 = row["s0"], row["score"]
        if not all(math.isfinite(v) for v in (raw0, raw1, ref0, ref1)):
            raise ValueError(f"Non-finite score at {row['image_id']}")
        d0, d1 = abs(raw0 - ref0), abs(raw1 - ref1)
        largest0, largest1 = max(largest0, d0), max(largest1, d1)
        base_changed = (row["q"], row["base"]) != (flag(ref["q"]), flag(ref["pred_M0"]))
        branch_changed = (row["branch"], row["prediction"]) != (flag(ref["pred_M1"]), flag(ref["pred_OR"]))
        detail = dict(image_id=row["image_id"], s0=raw0, reference_s0=ref0,
                      s1=raw1, reference_s1=ref1, live_branch=row["branch"],
                      reference_branch=flag(ref["pred_M1"]), live_joint=row["prediction"],
                      reference_joint=flag(ref["pred_OR"]))
        if rtdetr:
            # Original RT-DETR permits only a classifier decision at the 1e-5 threshold boundary.
            tau = float.fromhex(ref["tau1_hex"])
            if max(d0, d1) > 1e-5 or base_changed:
                problems.append(detail)
            elif branch_changed:
                if max(abs(raw1 - tau), abs(ref1 - tau)) > 1e-5:
                    problems.append(detail)
                else:
                    boundaries.append(detail)
        elif (base_changed or branch_changed or row["eligible"] != flag(ref["eligible"])
              or d0 > 1e-6 + 1e-5 * abs(ref0) or d1 > 1e-6 + 1e-5 * abs(ref1)):
            problems.append(detail)

    write(dest / f"{split}_replay.json", dict(status="FAIL" if problems else "PASS",
          model=model, seed=seed, split=split, images=len(refs), reference=filename,
          scope="M0 only (joint validation unavailable)" if native_only else "M0, M1 and Ours",
          max_abs_s0_delta=largest0, max_abs_s1_delta=None if native_only else largest1,
          errors=problems, threshold_boundaries=boundaries))
    if problems:
        raise ValueError(f"{len(problems)} images failed the paper reference check; see {dest}/{split}_replay.json")


def f1_percent(rows, values):
    tp = sum(r["label"] and p for r, p in zip(rows, values))
    positives = sum(r["label"] for r in rows)
    return 200 * tp / (positives + sum(values))


def compare_to_paper(root, model, seed, predictions, options, dest):
    """Report every requested result; never use paper thresholds to evaluate a newly trained head."""
    summaries = []
    rtdetr = model == "RT-DETR-R18"
    joint_name, module_name = ("G3", "G3_module") if rtdetr else ("g3", "module")
    for name, rows in predictions.items():
        if name == "baseline":
            reference = "M0" if rtdetr else "m0"
        elif options[name]["head"] == "ours":
            reference = joint_name if options[name]["decision"] == "joint" else module_name
        else:
            reference = options[name]["head"]
        refs = reference_rows(root, root / f"evaluation/reference/seed{seed}/{reference}.csv", rows)
        expected = [flag(r["prediction"]) for r in refs]
        measured = [r["prediction"] for r in rows]
        paper, actual = f1_percent(rows, expected), f1_percent(rows, measured)
        summaries.append(dict(seed=seed, option=name, images=len(rows),
                              changed_decisions=sum(a != b for a, b in zip(expected, measured)),
                              paper_F1_pct=paper, run_F1_pct=actual, delta_F1_pp=actual-paper,
                              run_tau0_hex=rows[0]["tau0_hex"], paper_tau0_hex=refs[0]["tau0_hex"],
                              run_tau1_hex=rows[0].get("tau1_hex", ""),
                              paper_tau1_hex=refs[0]["threshold_hex"] if name != "baseline" else ""))
    csv_out(dest / "paper_comparison.csv", summaries)

