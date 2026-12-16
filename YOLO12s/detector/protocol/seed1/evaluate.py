"""Reload the selected EMA unfused, verify val, then evaluate frozen test decisions."""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO12_RUN_ROOT", str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "ultralytics_settings"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import init_seeds

from image_metrics import counts
from protocol_engine import IDENTITY, ImageValidator, atomic_json, sha256


def run_inference(checkpoint, selection, train_args, split, output):
    manifest = json.loads((ROOT / "data" / f"{split}_manifest.json").read_text())
    root = ROOT / "data" / ("final_test" if split == "final_test" else "difficult_v2")
    args = get_cfg(overrides=train_args)
    batch_size = json.loads((Path(selection["checkpoint"]).parents[1] / "setup.json").read_text())["val_batch"]
    args.batch, args.plots, args.save_json, args.save_txt = batch_size, False, False, False
    args.conf, args.iou, args.max_det, args.augment, args.workers = .001, .7, 300, False, 8
    data = check_det_dataset(str(ROOT / "data/difficult.yaml"))
    if split == "final_test":
        image_list = output / "final_test_images.txt"
        image_list.write_text("\n".join(str(root / row["output_image"]) for row in manifest) + "\n")
        images = str(image_list)
    else:
        images = data[split]
    # Identical native rectangular loader and unfused FP16 branch as epoch validation.
    dataset = build_yolo_dataset(args, images, batch_size, data, mode="val", rect=True, stride=32)
    assert len(dataset) == len(manifest)
    loader = build_dataloader(dataset, batch_size, args.workers * 2, False, -1)
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)["ema"].to("cuda:0")
    # Native loss helpers are plain objects, so module.to() does not move their tensors.
    # Rebuild only the evaluation loss helper on the model's device; weights stay exact.
    if hasattr(model, "criterion"):
        del model.criterion
    model.eval()
    validator = ImageValidator(loader, save_dir=output / split, args=args, manifest=manifest,
                               dataset_root=root, selection=False, image_only=split == "final_test")
    pseudo = SimpleNamespace(device=torch.device("cuda:0"), data=data, amp=selection["inference_precision"] == "float16",
                             ema=SimpleNamespace(ema=model), model=model, loss_items=torch.zeros(3, device="cuda:0"),
                             stopper=SimpleNamespace(possible_stop=False), epoch=selection["epoch_index"], epochs=100,
                             label_loss_items=lambda values, prefix: {f"{prefix}/{key}": float(value) for key, value in zip(("box_loss", "cls_loss", "dfl_loss"), values)})
    stats = validator(trainer=pseudo)
    # JSON records auxiliary validation loss overflow explicitly; detector metrics must be finite.
    for key, value in list(stats.items()):
        if not math.isfinite(float(value)):
            assert key.startswith("val/"), ("Non-finite detector metric", key, value)
            stats[key] = str(value)
    rows = validator.image_rows
    atomic_json(output / split / "raw_predictions.json", rows)
    del validator, model, pseudo, loader
    torch.cuda.empty_cache()
    return rows, stats


def export(rows, selection, split, output):
    from matplotlib import pyplot as plt
    import matplotlib
    matplotlib.rcParams.update({"svg.fonttype": "none", "font.size": 9, "axes.titlesize": 10})
    threshold = selection["threshold"]
    scores_all = np.asarray([r["score"] for r in rows], dtype=np.float64)
    assert np.isfinite(scores_all).all() and ((scores_all >= 0) & (scores_all <= 1)).all()
    atomic_json(output / split / "score_profile.json", {"n": len(rows), "missing_scores": 0,
                "zero_scores": int((scores_all == 0).sum()), "quantiles": dict(zip(["min", "q25", "median", "q75", "max"], np.quantile(scores_all, [0, .25, .5, .75, 1]).tolist()))})
    fields = ["dataset", "split", "output_image", "environment", "source", "group_id", "attributes", "y_true", "score", "threshold", "prediction", "confusion", "seed", "checkpoint_sha256", "source_commit", "manifest_sha256"]
    manifest_hash = sha256(ROOT / "data" / f"{split}_manifest.json")
    with (output / split / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            prediction = int(row["score"] >= threshold)
            writer.writerow({**{key: row.get(key, "unknown") for key in fields[:9]}, "score": repr(row["score"]), "threshold": repr(threshold),
                             "prediction": prediction, "confusion": ("T" if prediction == row["y_true"] else "F") + ("P" if prediction else "N"),
                             "seed": selection["seed"], "checkpoint_sha256": selection["checkpoint_sha256"], "source_commit": selection["source_commit"], "manifest_sha256": manifest_hash})
    results = []
    for group in (["overall"] if split == "final_test" else ["overall", "normal", "complex"]):
        subset = rows if group == "overall" else [r for r in rows if r["environment"] == group]
        y, scores = [r["y_true"] for r in subset], [r["score"] for r in subset]
        metrics = counts(subset, threshold)
        metrics.update(dataset="final_test" if split == "final_test" else "difficult_v2", split=split, group=group,
                       threshold=threshold, image_AP=float(average_precision_score(y, scores, pos_label=1)), sklearn_version=sklearn.__version__)
        precision, recall, thresholds = precision_recall_curve(y, scores, pos_label=1)
        with (output / split / f"pr_{group}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Recall", "Precision", "threshold"])
            for index in range(len(precision)):
                writer.writerow([repr(float(recall[index])), repr(float(precision[index])), repr(float(thresholds[index])) if index < len(thresholds) else ""])
        fig, ax = plt.subplots(figsize=(4.8, 4.2), layout="constrained")
        ax.step(recall, precision, where="post", color="#0072B2", linewidth=1.8, label=f"AP = {metrics['image_AP']:.4f}")
        ax.scatter([metrics["Recall"]], [metrics["Precision"]], s=40, color="#D55E00", label="Frozen val threshold", zorder=3)
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title=f"YOLO12s V1.0 — {split} / {group}")
        # Keep probability ticks in range; the automatic locator also creates 1.2 off-canvas.
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.legend(loc="lower left", frameon=False)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        outside = []
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                box = text.get_window_extent(renderer)
                if box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.width + 1 or box.y1 > fig.bbox.height + 1:
                    outside.append(text.get_text())
        atomic_json(output / split / f"pr_{group}_layout.json", {"outside_canvas": outside, "inches": [4.8, 4.2], "png_dpi": 300, "svg_text": "editable"})
        assert not outside, "Figure text outside final canvas"
        fig.savefig(output / split / f"pr_{group}.png", dpi=300)
        fig.savefig(output / split / f"pr_{group}.svg")
        plt.close(fig)
        results.append(metrics)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "formal"], required=True)
    parser.add_argument("--val-only", action="store_true")
    arguments = parser.parse_args()
    assert arguments.mode == "formal" or arguments.val_only, "Smoke must not evaluate test sets"
    run = ROOT / "runs" / arguments.mode
    selection = json.loads((run / "image_selection/best.json").read_text())
    checkpoint = Path(selection["checkpoint"])
    assert sha256(checkpoint) == selection["checkpoint_sha256"]
    output = run / "evaluation"
    output.mkdir(exist_ok=True)
    frozen = {**selection, "evaluation_rule": "Full-val weight and threshold frozen before both tests; no threshold search during evaluation"}
    atomic_json(output / "frozen_selection.json", frozen)
    train_args = torch.load(checkpoint, map_location="cpu", weights_only=False)["train_args"]
    assert selection["seed"] == train_args["seed"] == IDENTITY["seed"]
    init_seeds(IDENTITY["seed"], deterministic=True)
    val, box_metrics = run_inference(checkpoint, selection, train_args, "val", output)
    reference = {r["output_image"]: r for r in json.loads((run / "image_selection/best_val_predictions.json").read_text())}
    differences = [abs(r["score"] - reference[r["output_image"]]["score"]) for r in val]
    decisions_changed = sum((r["score"] >= selection["threshold"]) != (reference[r["output_image"]]["score"] >= selection["threshold"]) for r in val)
    review = {"n": len(val), "max_absolute_score_difference": max(differences), "decisions_changed": decisions_changed,
              "counts": counts(val, selection["threshold"]), "box_metrics": box_metrics, "checkpoint_sha256": sha256(checkpoint)}
    atomic_json(output / "val_reload_verification.json", review)
    assert decisions_changed == 0 and max(differences) <= 1e-6, "Reload predictions differ from chosen EMA snapshot"
    assert all(review["counts"][k] == selection[k] for k in ("TP", "TN", "FP", "FN"))
    results = export(val, selection, "val", output)
    if not arguments.val_only:
        for split, expected in [("test", 636), ("final_test", 1567)]:
            rows, stats = run_inference(checkpoint, selection, train_args, split, output)
            assert len(rows) == expected
            atomic_json(output / split / "box_metrics.json", stats if split == "test" else {"not_applicable": "final_test is image-only evaluation"})
            results += export(rows, selection, split, output)
    atomic_json(output / "summary.json", results)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps({"evaluation_complete": not arguments.val_only, "results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
