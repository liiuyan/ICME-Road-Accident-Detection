"""Verify the release files and independently recompute the paper's YOLO11s column (CPU, stdlib only)."""
import csv
import json
import statistics
from layout import ROOT, SHARED_DATA, read, setup_paths, sha, verify_data

# These are the published values in the YOLO11s column, in percent.
PAPER = {"m0":77.74,"g3":92.45,"csra":83.53,"mldecoder":93.78,"wildcat":85.67,
         "dsmil":81.35,"bcnn":80.17,"aim":92.95,"swl_iou":83.35,"deepsets":86.68,
         "module":90.44,"avg":91.23,"max":92.21}


def verify_references():
    setup_paths(ROOT / "outputs")
    from cvpr_exp.evaluation_rules import metrics
    from evaluation.fixed_fp import flag, fixed_fp
    tests = {r["id"]:(int(r["label"]),r["sha256"]) for r in read(SHARED_DATA/"DATA_MANIFEST.json")["rows"]
             if r["split"]=="final_test"}
    root = ROOT/"evaluation/reference"
    with (root/"final_test_fixed_fp_posthoc.csv").open() as f:
        fixed = list(csv.DictReader(f))
    for method,expected in PAPER.items():
        values = []
        for seed in range(3):
            with (root/f"seed{seed}"/(method+".csv")).open() as f:
                rows = list(csv.DictReader(f))
            if len(rows)!=1567 or {r["image_id"]:(int(r["label"]),r["image_sha256"]) for r in rows}!=tests:
                raise ValueError(f"Wrong final test set: {method}, seed {seed}")
            detector = read(ROOT/f"checkpoints/detector/seed{seed}/selection.json")
            head_name = "ours" if method in {"m0","module","g3"} else method
            head = read(ROOT/f"checkpoints/heads/seed{seed}/{head_name}.json")
            if head["detector_sha256"] != detector["checkpoint_sha256"]:
                raise ValueError(f"Head is bound to a different detector: {head_name}, seed {seed}")
            for row in rows:
                if (row["tau0_hex"] != detector["threshold_hex"]
                    or row["threshold_hex"] != head["threshold_hex"]
                    or row.get("head_sha256",row.get("selected_sha256")) != head["selected_sha256"]
                    or row.get("detector_sha256",detector["checkpoint_sha256"]) != detector["checkpoint_sha256"]):
                    raise ValueError(f"Weight or threshold differs: {method}, seed {seed}")
                base = flag(row["q"]) and float(row["s0"]) >= float.fromhex(row["tau0_hex"])
                score = float.fromhex(row.get("s1_hex") or row["score_hex"])
                if method in {"g3", "module", "avg", "max"} and not flag(row["eligible"]):
                    raise ValueError(f"Missing classifier decision for {row['image_id']}")
                branch = flag(row["eligible"]) and score >= float.fromhex(row["threshold_hex"])
                if method == "m0":
                    decision = base
                elif method in {"g3","avg","max"}:
                    decision = base or branch
                else:
                    decision = branch
                if base != flag(row["pred_M0"]) or decision != flag(row["prediction"]):
                    raise ValueError(f"Decision differs: {method}, seed {seed}, {row['image_id']}")
            vals=metrics([int(r["label"]) for r in rows],[flag(r["prediction"]) for r in rows])
            values.append(vals["F1"]*100)
            if method=="g3":
                budget=fixed_fp(rows,seed)
                if any(str(v)!=fixed[seed][k] for k,v in budget.items()):
                    raise ValueError(f"Fixed-FP mismatch: seed {seed}")
        result=round(statistics.mean(values),2)
        if result!=expected:
            raise ValueError(f"{method}: {result} vs {expected}")
        label = {"g3": "Ours", "module": "M1"}.get(method, method)
        print(f"{label:12} {result:5.2f}%")
    # Figure 3 uses the independent classifier score on each seed-0 image.
    examples = {"final_test/Accident/accident/dataset1-accident(300).png": "0.394",
                "final_test/Non_accident/dataset1-nonaccident(661).png": "0.002"}
    with (root / "seed0/g3.csv").open(newline="") as stream:
        displayed = {r["image_id"]: format(float.fromhex(r["s1_hex"]), ".3f")
                     for r in csv.DictReader(stream) if r["image_id"] in examples}
    if displayed != examples:
        raise ValueError("Figure 3 image scores differ from the paper")
    # Table 2 reports the average across the same three per-seed operating points.
    fixed_means = {
        "FP": statistics.mean(int(row["fp_limit"]) for row in fixed),
        "detector TP": statistics.mean(600-int(row["min_fn"]) for row in fixed),
        "joint TP": statistics.mean(600-int(row["Ours_FN"]) for row in fixed),
        "gain": statistics.mean(int(row["gap"]) for row in fixed),
    }
    if tuple(round(value,2) for value in fixed_means.values()) != (28.33,432.67,540.33,107.67):
        raise ValueError("Fixed-FP means differ from the YOLO11s row in Table 2")
    print("row4 = Ours; fixed-FP:", ", ".join(f"{key}={value:.2f}" for key,value in fixed_means.items()))


if __name__=="__main__":
    files=read(ROOT/"environment/files.sha256.json")
    for name, checksum in files.items():
        if sha(ROOT/name)!=checksum:
            raise ValueError(f"SHA-256 mismatch: {name}")
    verify_data(SHARED_DATA)
    print(f"Verified {len(files)} package files, 5,812 images and 2,015 box-label files.")
    verify_references()

