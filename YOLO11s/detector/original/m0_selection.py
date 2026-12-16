import argparse
import math
import shutil
from fractions import Fraction
from pathlib import Path

from common import ROOT, ASSETS, read, write, sha, rows, policy, now, source_identity


def choose(labels, scores, gates):
    candidates = {0.001, math.nextafter(max([0.001] + list(scores)), math.inf)}
    candidates.update(score for score in scores if score > 0)
    best = None
    for threshold in sorted(candidates):
        predictions = [bool(g) and s >= threshold for s, g in zip(scores, gates)]
        tp = sum(y == 1 and p for y, p in zip(labels, predictions))
        fp = sum(y == 0 and p for y, p in zip(labels, predictions))
        fn = sum(labels) - tp
        tn = len(labels) - tp - fp - fn
        f1 = Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
        rank = (f1, -fp, threshold)
        if best is None or rank > best[0]:
            best = (rank, {"threshold": threshold, "threshold_hex": threshold.hex(),
                    "f1_fraction": [f1.numerator, f1.denominator], "f1": float(f1),
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return best


def select_run(run, expected=100):
    run = run.resolve()
    policy()
    from native_adapter import NativeEngine, decode
    candidates = read(run / "CANDIDATES.json")
    assert len(candidates) == expected and [r["epoch"] for r in candidates] == list(range(1, expected + 1))
    assert read(run / "TRAIN_COMPLETE.json")["status"] == "PASS"
    val = rows("val")
    output = run / "m0_selection"
    output.mkdir(exist_ok=True)
    results = []
    winner = None
    for item in candidates:
        checkpoint = ROOT / item["path"]
        assert sha(checkpoint) == item["sha256"]
        save_path = output / f"epoch{item['epoch']:03d}_val.json"
        if save_path.exists():
            previous = read(save_path)
            identity = previous["inference_identity"]
            if identity["source_sha256"] != source_identity() or identity["manifest_sha256"] != sha(ASSETS / "DATA_MANIFEST.json"):
                save_path.rename(save_path.with_suffix(".superseded." + sha(save_path)[:16] + ".json"))
        if save_path.exists():
            saved = read(save_path)
            assert saved["checkpoint_sha256"] == item["sha256"]
            predictions = saved["rows"]
        else:
            engine = NativeEngine(checkpoint, hook=False)
            try:
                predictions = []
                for row in val:
                    record, _ = engine.predict(decode(ROOT / "data" / row["relative_path"]), row["id"])
                    predictions.append({"image_id": row["id"], "label": row["label"], "score": record["native_m0_score"],
                                        "score_hex": record["native_m0_score_hex"], "gate": record["has_native_candidate"]})
                write(save_path, {"epoch": item["epoch"], "checkpoint_sha256": item["sha256"],
                                  "inference_identity": engine.identity(), "rows": predictions})
            finally:
                engine.close()
                del engine
        assert [r["image_id"] for r in predictions] == [r["id"] for r in val]
        assert all(float(r["score"]).hex() == r["score_hex"] for r in predictions)
        rank, summary = choose([r["label"] for r in predictions], [r["score"] for r in predictions], [r["gate"] for r in predictions])
        result = {**item, **summary, "val_predictions": str(save_path.relative_to(ROOT)), "val_sha256": sha(save_path)}
        results.append(result)
        if winner is None or rank[:2] > winner[0]:
            winner = rank[:2], result
        write(output / "selection_history.json", results)
        print(f"M0_CANDIDATE {item['epoch']}/{expected} F1={100*summary['f1']:.4f}%", flush=True)
    selected = winner[1]
    selected_path = output / "selected_m0.pt"
    if selected_path.exists():
        assert sha(selected_path) == selected["sha256"]
    else:
        shutil.copyfile(ROOT / selected["path"], selected_path)
    frozen = {"status": "FROZEN", "time": now(), "seed": read(run / "INVOCATION.json")["seed"],
              "selected_epoch": selected["epoch"], "checkpoint": str(selected_path.relative_to(ROOT)),
              "checkpoint_sha256": sha(selected_path), "threshold": selected["threshold"],
              "threshold_hex": selected["threshold_hex"], "candidate_count": len(results),
              "candidate_val_rows": len(results) * len(val), "selected": selected,
              "selection_history_sha256": sha(output / "selection_history.json")}
    write(output / "FROZEN_M0.json", frozen)
    return frozen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--expected", type=int, default=100)
    a = p.parse_args()
    select_run(a.run, a.expected)
