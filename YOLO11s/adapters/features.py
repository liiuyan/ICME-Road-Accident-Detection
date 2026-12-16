"""One native detector forward supplies boxes, the baseline score, and model.4 features."""
import hashlib
import os
from pathlib import Path

import torch
from g3 import dual_pool
import native_adapter
from common import policy
from cvpr_exp.models import swl_targets
from cvpr_exp.training import save, load
from adapters.candidates import candidate_rows
from layout import SHARED_DATA, read, write, sha


def stream(seed, cfg, data, split, device, only=None):
    policy(seed)
    # Keep native diagnostics with this job while using the archived CUDA predictor unchanged.
    native_adapter.ROOT = Path(os.environ["YOLO_CONFIG_DIR"]).parent
    samples = read(SHARED_DATA / "DATA_MANIFEST.json")["rows"]
    engine = native_adapter.NativeEngine(cfg["path"], hook=True)
    try:
        processed = 0
        for item in samples:
            if item["split"] != split or (only is not None and item["id"] not in only):
                continue
            image = native_adapter.decode(data / item["relative_path"])
            record, _ = engine.predict(image, item["id"])
            grid = engine.feature.clone()
            boxes, geometry = record["native"], record["geometry"]
            candidates, order = candidate_rows(record)
            score = record["native_m0_score"]
            gate = record["has_native_candidate"]
            assert gate == bool(candidates) and score == (candidates[0][0] if candidates else 0.)
            row = dict(image_id=item["id"], image_key=item["relative_path"], image_sha256=item["sha256"],
                       label=item["label"], q=gate, s0=score, m0_prediction=gate and score >= cfg["threshold"],
                       pooled=dual_pool(grid), candidates=torch.tensor(candidates, dtype=torch.float32).reshape(-1, 6))
            if split == "train":
                # Match unrounded native boxes to GT in original pixel coordinates (FP64).
                h, w = geometry["original_hw"]
                path = data / item["dataset"] / "labels/train" / (Path(item["relative_path"]).stem + ".txt")
                gt = []
                if item["label"]:
                    for line in path.read_text().splitlines():
                        cls, cx, cy, bw, bh = map(float, line.split())
                        assert cls == 0
                        gt.append([(cx-bw/2)*w, (cy-bh/2)*h, bw*w, bh*h])
                elif path.exists():
                    raise ValueError(f"Unexpected annotation for {item['id']}")
                xywh = [[boxes[i][0], boxes[i][1], boxes[i][2]-boxes[i][0],
                         boxes[i][3]-boxes[i][1]] for i in order]
                row["swl_targets"] = swl_targets(xywh, gt)
            processed += 1
            if processed % 250 == 0:
                print(f"[seed {seed}] {split}: {processed} images", flush=True)
            yield row, grid, boxes, geometry
    finally:
        engine.close()


def prepare(seed, cfg, data, job, device, need_grids):
    # Pooled and candidate heads can train without storing ~15.5 GiB of dense feature maps.
    # The compact index is immutable; adding a grid-based method later only fills missing grids.
    for split in ("train", "val"):
        folder = job / "index" / f"d{seed}"
        index = folder / (split + ".pt")
        record = index.with_suffix(".json")
        grid_receipt = index.with_suffix(".grids.json")
        grid_hashes = read(grid_receipt) if grid_receipt.is_file() else {}
        cached = {}
        if record.exists() and index.exists():
            receipt = read(record)
            if sha(index) != receipt["sha256"] or receipt["detector"] != cfg["checkpoint_sha256"]:
                raise ValueError("Cached feature index does not match this run")
            if not need_grids:
                continue
            cached = {r["image_id"]:r for r in load(index)}
            missing = {key for key,r in cached.items()
                       if not Path(r["F_path"]).is_file() or sha(r["F_path"]) != grid_hashes.get(key)}
            if not missing:
                continue
        else:
            missing = None
        rows = []
        for n, (row, grid, _, _) in enumerate(stream(seed, cfg, data, split, device, only=missing)):
            grid_hash = hashlib.sha256(grid.numpy().tobytes()).hexdigest()
            if cached:
                old = cached[row["image_id"]]
                if grid_hash != old["grid_sha256"] or row["s0"] != old["s0"] or not torch.equal(row["pooled"],old["pooled"]):
                    raise ValueError("Detector output changed while rebuilding spatial features")
                path = Path(old["F_path"])
            else:
                path = job / "features" / split / f"{n:05}.pt"
                row["F_path"] = str(path)
                row["grid_sha256"] = grid_hash
                rows.append(row)
            if need_grids:
                save(path, grid)
                grid_hashes[row["image_id"]] = sha(path)
        if need_grids:
            write(grid_receipt, grid_hashes)
        if not cached:
            save(index, rows)
            write(record, {"detector":cfg["checkpoint_sha256"], "sha256":sha(index), "images":len(rows)})
