"""Rebuild training and evaluation inputs from the frozen DEIM detector."""
import hashlib
from pathlib import Path
import torch
from deim_native import Engine, batches, decoded, features, parse_candidates
from detector.route import ANNOTATIONS
from adapters.released_inputs import check_input, release_reference
from cvpr_exp.models import swl_targets
from cvpr_exp.training import load, save
from layout import COUNTS, read, write, sha


def source(row, native, grid, tau):
    q,s0,raw=native
    candidates,xywh,_=parse_candidates(raw,row["width"],row["height"])
    pooled=features(grid.detach().cpu())
    assert torch.isfinite(pooled).all() and torch.isfinite(raw).all()
    return dict(image_id=row["image_id"],image_key=row["id"],image_sha256=row["sha256"],
                label=row["label"],q=q,s0=s0,m0_prediction=q and s0>=tau,
                candidates=candidates,pooled=pooled),xywh


def stream(seed, cfg, data, split, device, only=None):
    reference = release_reference(seed, split, cfg)
    engine = Engine(seed, cfg, data, split)
    gt = {}
    if split == "train":
        for box in read(ANNOTATIONS / "instances_train.json")["annotations"]:
            assert box["category_id"] == 0 and not box.get("iscrowd", 0)
            gt.setdefault(box["image_id"], []).append(box["bbox"])
    try:
        for i, batch in batches(engine.rows):
            if only is not None and all(row["image_id"] not in only for row in batch):
                continue
            pixels, sizes = engine.preprocess(i, batch, decoded(batch))
            native, grids = engine.forward(pixels, sizes, True, True)
            for entry, detections, grid in zip(batch, native, grids):
                if only is not None and entry["image_id"] not in only:
                    continue
                row, xywh = source(entry, detections, grid, cfg["threshold"])
                check_input(reference, row, detections[2])
                if split == "train":
                    row["swl_targets"] = swl_targets(xywh, gt.get(entry["image_id"], []))
                yield row, grid
    finally:
        engine.close()


def prepare(seed, cfg, data, job, device, need_grids):
    # Pooled and candidate heads can train without storing ~22 GiB of dense feature maps.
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
                       if not Path(r["F_path"]).is_file() or sha(r["F_path"]) != grid_hashes.get(str(key))}
            if not missing:
                continue
        else:
            missing = None
        rows = []
        for n, (row, grid) in enumerate(stream(seed, cfg, data, split, device, only=missing)):
            grid = grid.detach().cpu().contiguous()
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
                save(path, grid.clone())
                grid_hashes[str(row["image_id"])] = sha(path)
        if need_grids:
            write(grid_receipt, grid_hashes)
        if not cached:
            assert (len(rows), sum(r["label"] for r in rows)) == COUNTS[split]
            save(index, rows)
            write(record, {"detector":cfg["checkpoint_sha256"], "sha256":sha(index), "images":len(rows)})
