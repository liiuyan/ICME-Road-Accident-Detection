"""Verify the EfficientDet-D2 package and recompute archived table entries without loading a model."""
import csv
from collections import Counter
from statistics import mean
from evaluation.fixed_fp import fixed_fp
from evaluation.replay import flag
from layout import ROOT, SHARED_DATA, options, read, sha, verify_data


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    inventory = read(ROOT / "environment/files.sha256.json")
    for name, expected in inventory.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    verify_data(SHARED_DATA)
    directory = ROOT / "evaluation/reference"
    # Row 4 and Ours share one classifier. Check each reported method by its paper name.
    published = {r["method"]: float(r["F1_mean"]) for file in ("final_test_methods.csv", "final_test_ablation.csv")
                 for r in table(directory / file)}
    names = {"avg": "GAP", "max": "GMP", "csra": "CSRA", "dsmil": "DSMIL", "bcnn": "B-CNN",
             "mldecoder": "ML-Decoder", "deepsets": "Deep Sets", "wildcat": "WILDCAT",
             "swl_iou": "SWL-IoU", "aim": "AIM", "ours": "Ours"}
    expected = Counter((r["sha256"], int(r["label"])) for r in read(SHARED_DATA / "DATA_MANIFEST.json")["rows"]
                       if r["split"] == "final_test")
    coverage = {(int(r["seed"]), r["split"]): r for r in table(directory / "candidate_coverage.csv")}
    budgets = table(directory / "final_test_fixed_fp_posthoc.csv")
    for name, option in {"baseline": {"head": "ours"}, **options("all", None)}.items():
        head = option["head"]
        key = "prediction"
        method = names[head]
        if name == "baseline":
            key, method = "pred_M0", "M0"
        elif head == "ours":
            key, method = ("pred_OR", "Ours") if option["decision"] == "joint" else ("pred_M1", "M1")
        scores = []
        for seed in range(3):
            rows = table(directory / f"seed{seed}/final_test/{head}.csv")
            detector = read(ROOT / f"checkpoints/detector/seed{seed}/selection.json")
            weight = ROOT / f"checkpoints/heads/seed{seed}/{head}.pt"
            meta = read(weight.with_suffix(".json"))
            if (meta["detector_sha256"] != detector["checkpoint_sha256"]
                    or sha(weight) != meta["selected_sha256"]
                    or Counter((r["image_sha256"], int(r["label"])) for r in rows) != expected
                    or len({r["image_id"] for r in rows}) != len(rows)):
                raise ValueError(f"Wrong detector, head or image inventory for {name}, seed {seed}")
            for row in rows:
                if (row["tau0_hex"] != detector["threshold_hex"]
                        or row["selected_sha256"] != meta["selected_sha256"]
                        or row["threshold_hex"] != meta["threshold_hex"]):
                    raise ValueError(f"Threshold or weight mismatch for {name}, seed {seed}")
                native = flag(row["q"]) and float(row["s0"]) >= float.fromhex(row["tau0_hex"])
                eligible = flag(row["eligible"])
                branch = eligible and float.fromhex(row["score_hex"]) >= float.fromhex(row["threshold_hex"])
                pooled = head in ("ours", "avg", "max")
                joint = native or branch if pooled else branch
                if (pooled and not eligible) or (native, branch, joint) != tuple(
                        flag(row[k]) for k in ("pred_M0", "branch", "prediction")):
                    raise ValueError(f"Decision mismatch for {name}, seed {seed}, {row['image_id']}")
                if head == "ours" and (flag(row["pred_M1"]), flag(row["pred_OR"])) != (branch, joint):
                    raise ValueError(f"Dual-pooling decision mismatch for seed {seed}")
            counts = coverage[seed, "final_test"]
            if sum(not flag(r["q"]) for r in rows) != int(counts["no_box_positive"]) + int(counts["no_box_negative"]):
                raise ValueError(f"Candidate coverage differs for {name}, seed {seed}")
            labels = [int(r["label"]) for r in rows]
            decisions = [flag(r[key]) for r in rows]
            if (len(rows), sum(labels)) != (1567, 600):
                raise ValueError("Incomplete final-test predictions")
            scores.append(200 * sum(y and p for y, p in zip(labels, decisions)) / (600 + sum(decisions)))
            if name == "ours":
                result = fixed_fp(rows, seed)
                if any(str(v) != budgets[seed][k] for k, v in result.items()):
                    raise ValueError(f"Fixed-FP comparison differs for seed {seed}")
        if abs(mean(scores) - published[method]) > 1e-10:
            raise ValueError(f"Archived F1 differs for {name}")
        print(f"{name:12} {mean(scores):.2f}%")
    print(f"Verified {len(inventory)} files plus the shared images and annotations.")


if __name__ == "__main__":
    main()

