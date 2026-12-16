"""Native 640×640 detector forward, CPU pooling and frozen-head training inputs."""
import hashlib
from pathlib import Path

import torch
from backend import backend, detector_domain
from candidates import candidates, normalized_candidates
from cvpr_exp.models import swl_targets
from cvpr_exp.training import load, save
from g3 import dual_pool
from layout import COUNTS, SHARED_DATA, read, sha, write

ANN = SHARED_DATA / "dfine"


def state_identity(model):
    """Hash all parameters/buffers and tensor attributes (including unregistered pos encodings)."""
    result = {}
    tensors = dict(model.state_dict())
    for name, module in model.named_modules():
        for key, value in vars(module).items():
            if torch.is_tensor(value):
                tensors[f'attribute:{name}.{key}'] = value
    for name, value in tensors.items():
        array = value.detach().cpu().contiguous()
        result[name] = dict(shape=list(array.shape), dtype=str(array.dtype),
            sha256=hashlib.sha256(array.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


@torch.no_grad()
def stream(seed, cfg, data, split, device, only=None):
    from src.core import YAMLConfig
    from src.misc import dist_utils

    dist_utils.setup_distributed(seed=seed)
    policy = detector_domain(seed)
    native = YAMLConfig(cfg["config"])
    state = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    for field in ("threshold_hex", "validation_sequence", "outer_epoch", "TP", "TN", "FP", "FN"):
        if state["selection"][field] != cfg[field]:
            raise ValueError(f"Checkpoint selection mismatch: {field}")
    model = native.model.to(device)
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False).eval()
    del state
    frozen = state_identity(model)
    final = split == "final_test"
    manifest = read(ANN / ("final_manifest.json" if final else "difficult_manifest.json"))
    manifest = sorted((r for r in manifest if r["split"] == split), key=lambda r: r["image_id"])
    native.yaml_cfg["val_dataloader"]["dataset"].update(
        img_folder=str(data / ("final_test" if final else "difficult_v2")), ann_file=str(ANN / (split + ".json")))
    loader = native.val_dataloader
    assert loader.batch_size == 16 and not loader.drop_last
    post = native.postprocessor.to(device).eval()
    gt = {}
    if split == "train":
        for ann in read(ANN / "train.json")["annotations"]:
            assert ann["category_id"] == 0
            gt.setdefault(ann["image_id"], []).append(ann["bbox"])
    captured = []

    def capture(module, args, outputs):
        feature = outputs[0]
        assert feature.dtype == torch.float32 and feature.shape[1:] == (256, 80, 80)
        assert torch.isfinite(feature).all()
        captured.append(feature.detach().cpu().clone())

    handle = model.encoder.register_forward_hook(capture)
    cursor = 0
    try:
        for samples, targets in loader:
            ids = [int(t["image_id"]) for t in targets]
            batch = manifest[cursor:cursor + len(ids)]
            cursor += len(ids)
            assert ids == [r["image_id"] for r in batch]
            if only is not None and only.isdisjoint(ids):
                continue
            assert samples.dtype == torch.float32 and samples.shape[1:] == (3, 640, 640)
            sizes = torch.stack([t["orig_size"] for t in targets])
            assert sizes.tolist() == [[r["width"], r["height"]] for r in batch]
            results = post(model(samples.to(device)), sizes.to(device))
            assert len(captured) == 1 and len(results) == len(batch)
            grids = captured.pop()
            for r, result, grid in zip(batch, results, grids):
                iid, w, h = r["image_id"], r["width"], r["height"]
                if only is not None and iid not in only:
                    continue
                item = candidates(result, w, h)
                six, _, indices = normalized_candidates(item, w, h)
                q, s0 = item["gate"], float(item["m0"])
                row = dict(image_id=iid, image_key=f"{r['dataset']}:{split}:{iid}", split=split,
                           image_sha256=r["sha256"], label=int(r["y_true"]), q=q, s0=s0,
                           pooled=dual_pool(grid), candidates=six, candidate_original_indices=indices,
                           m0_prediction=q and s0 >= float.fromhex(cfg["threshold_hex"]))
                if split == "train":
                    # Preserve FP64 subtraction for archived SWL matching geometry.
                    boxes = item["raw"]["boxes"][indices].double()
                    xywh = torch.cat((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]), dim=1)
                    row["swl_targets"] = swl_targets(xywh.numpy(), gt.get(iid, []))
                yield row, grid
        assert cursor == len(manifest) == COUNTS[split][0]
        if frozen != state_identity(model) or backend() != policy:
            raise ValueError("Frozen D-FINE detector state or numerical settings changed during inference")
    finally:
        handle.remove()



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
                save(path, {"F": grid.clone()})
                grid_hashes[str(row["image_id"])] = sha(path)
        if need_grids:
            write(grid_receipt, grid_hashes)
        if not cached:
            assert (len(rows), sum(r["label"] for r in rows)) == COUNTS[split]
            save(index, rows)
            write(record, {"detector":cfg["checkpoint_sha256"], "sha256":sha(index), "images":len(rows)})
