import argparse
import json
from pathlib import Path
import torch
from common import ROOT, read, write, sha, rows, policy, save_pt, now
from native_adapter import NativeEngine, decode


def extract(run, splits, output):
    run, output = run.resolve(), output.resolve()
    policy()
    if output.exists():
        raise FileExistsError(output)
    frozen_path = run / "m0_selection/FROZEN_M0.json"
    frozen = read(frozen_path)
    assert frozen["status"] == "FROZEN"
    if any(s in ("test", "final_test") for s in splits):
        assert (run / "context/FROZEN_M1.json").exists()
        assert read(run / "verification/FULL_VAL_REPLAY.json")["status"] == "PASS"
    checkpoint = ROOT / frozen["checkpoint"]
    assert sha(checkpoint) == frozen["checkpoint_sha256"]
    engine = NativeEngine(checkpoint, hook=True)
    baseline = NativeEngine(checkpoint, hook=False) if "val" in splits else None
    val_selected = {r["image_id"]: r for r in read(ROOT / frozen["selected"]["val_predictions"])["rows"]}
    result = {"schema": "yolo11s_context_v1.2", "frozen_m0": frozen,
              "frozen_m0_sha256": sha(frozen_path), "feature_identity": engine.identity(), "splits": {}}
    try:
        for split in splits:
            selected = rows(split)
            parts, records = [], []
            for index, row in enumerate(selected):
                image = decode(ROOT / "data" / row["relative_path"])
                record, pooled = engine.predict(image, row["id"])
                if split == "val":
                    original, _ = baseline.predict(image, row["id"])
                    for key in ("decoded_rgb_sha256", "preprocessed_sha256", "native_hex", "native_m0_score_hex", "has_native_candidate", "geometry"):
                        assert original[key] == record[key], (row["id"], key)
                    reference = val_selected[row["id"]]
                    assert reference["score_hex"] == record["native_m0_score_hex"] and reference["gate"] == record["has_native_candidate"]
                parts.append(pooled)
                records.append(record)
                if index % 100 == 0:
                    print(f"EXTRACT {split} {index}/{len(selected)}", flush=True)
            result["splits"][split] = {"rows": selected, "records": records,
                **{key: torch.stack([p[key] for p in parts]) for key in ("context", "confidence", "mask")}}
        save_pt(output, result)
        write(output.with_suffix(".identity.json"), {"time": now(), "sha256": sha(output), "feature_identity": result["feature_identity"],
              "counts": {s: len(p["rows"]) for s,p in result["splits"].items()}, "frozen_m0_sha256": sha(frozen_path)})
        if baseline:
            write(run / "verification/NATIVE_HOOK_FULL_VAL.json", {"status": "PASS", "n": 636, "time": now(),
                  "checks": ["selected candidate score hex", "decoded arrays", "preprocess tensor", "all native boxes/classes/order", "score hex", "gate", "geometry"],
                  "cache_sha256": sha(output), "m0_sha256": sha(frozen_path)})
    finally:
        engine.close()
        if baseline:
            baseline.close()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=["train", "val", "test", "final_test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    extract(a.run, a.splits, a.output)
