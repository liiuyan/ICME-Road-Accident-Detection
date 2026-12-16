"""Frozen RT-DETR encoder and native top-300 accident candidates, in the original batches."""
import copy
import hashlib
from pathlib import Path
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from cvpr_exp.models import swl_targets
from cvpr_exp.training import load, save
from detector.route import ANNOTATIONS
from evaluation_backend import evaluation_backend
from layout import COUNTS, read, sha, write


def snapshot(model):
    """Include parameters, persistent/nonpersistent buffers and constructed tensors."""
    result = {}
    for name, module in model.named_modules():
        for key, value in vars(module).items():
            if isinstance(value, torch.Tensor):
                result[f'attribute:{name}.{key}'] = value.detach().cpu().clone()
    for name, value in model.named_parameters():
        result['parameter:'+name] = value.detach().cpu().clone()
        result['requires_grad:'+name] = value.requires_grad
        assert value.grad is None
    for name, value in model.named_buffers():
        result['buffer:'+name] = value.detach().cpu().clone()
    result['training_flags'] = {n:m.training for n,m in model.named_modules()}
    return result


def equal_state(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert (torch.equal(left[key], right[key]) if isinstance(left[key], torch.Tensor)
                else left[key] == right[key]), key


class FinalDataset(Dataset):
    def __init__(self, rows, transforms):
        self.rows, self.transforms = rows, transforms

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as im:
            image = self.transforms(im.convert("RGB"))
        return image, {"image_id":torch.tensor([row["image_id"]]),
                       "orig_size":torch.tensor([row["width"],row["height"]])}


def detector_loader(seed, cfg, data, split, device):
    from src.core import YAMLConfig
    from src.misc import dist
    from src.data.coco.coco_dataset import CocoDetection
    dist.set_seed(seed)
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("The native detector requires its own CUDA backend settings")
    native = YAMLConfig(cfg["config"], use_amp=False)
    model = native.model.to(device)
    state = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
    for k in ("seed","validation_sequence","threshold_hex","TP","TN","FP","FN"):
        if state["metadata"][k] != cfg[k]:
            raise ValueError(f"Selected EMA metadata differs: {k}")
    model.load_state_dict(state["model"],strict=True)
    model.requires_grad_(False).eval()
    raw = read(ANNOTATIONS / ("final_test_manifest.json" if split=="final_test" else "difficult_manifest.json"))
    items = [dict(r, path=str(data/r["dataset"]/r["output_image"])) for r in raw if r["split"]==split]
    val = native.val_dataloader
    assert val.batch_size == 8 and not val.drop_last
    if split == "val":
        loader = val
    else:
        transforms = copy.deepcopy(val.dataset._transforms)
        dataset = FinalDataset(items, transforms) if split=="final_test" else CocoDetection(
            img_folder=str(data/"difficult_v2"), ann_file=str(ANNOTATIONS/f"{split}.coco.json"),
            transforms=transforms, return_masks=False, remap_mscoco_category=False)
        loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4,
                            pin_memory=val.pin_memory, drop_last=False, collate_fn=val.collate_fn)
    return model, native.postprocessor, items, loader


@torch.no_grad()
def batches(seed, cfg, data, split, device, only=None):
    model, post, items, loader = detector_loader(seed,cfg,data,split,device)
    frozen = snapshot(model) if split in ("val", "final_test") else None
    truth = {}
    if split == "train":
        for a in read(ANNOTATIONS/"train.coco.json")["annotations"]:
            truth.setdefault(a["image_id"],[]).append(a["bbox"])
    captured = []
    def capture(module, args, outputs):
        feature = outputs[0]
        assert not captured and feature.dtype == torch.float32 and feature.shape[1:] == (256,80,80)
        captured.append(feature.detach())
    handle = model.encoder.register_forward_hook(capture)
    cursor = 0
    try:
        # The original detector checks both its incoming and in-evaluation numerical policy.
        with evaluation_backend() as flags:
            expected = dict(flash=True, math=True, efficient=True, autocast=False,
                            cudnn_deterministic=False, cudnn_benchmark=False,
                            cudnn_allow_tf32=True, matmul_allow_tf32=False)
            if flags["before"] != expected or flags["during"] != dict(expected, flash=False, efficient=False):
                raise RuntimeError(f"Native RT-DETR CUDA backend differs: {flags}")
            for images,targets in loader:
                ids = [int(t["image_id"]) for t in targets]
                part = items[cursor:cursor+len(ids)]
                cursor += len(ids)
                assert ids == [r["image_id"] for r in part]
                if only is not None and only.isdisjoint(ids):
                    continue
                sizes = torch.stack([t["orig_size"] for t in targets])
                assert sizes.tolist() == [[r["width"],r["height"]] for r in part]
                preds = post(model(images.to(device)),sizes.to(device))
                grids = captured.pop().cpu()
                rows = []
                for r,p,grid in zip(part,preds,grids):
                    iid = r["image_id"]
                    if only is not None and iid not in only:
                        continue
                    scores, labels = p["scores"].cpu(), p["labels"].cpu()
                    assert scores.shape == (300,) and torch.isfinite(scores).all()
                    keep = torch.where((labels==0) & (scores>=.001))[0]
                    q = bool(len(keep))
                    s0 = float(scores[keep].max()) if q else 0.
                    keep = keep[torch.argsort(scores[keep],descending=True,stable=True)]
                    boxes = p["boxes"].cpu()[keep]
                    xywh = boxes.clone()
                    xywh[:,2:] -= xywh[:,:2]
                    w,h = r["width"],r["height"]
                    six = torch.cat([scores[keep,None],torch.ones(len(keep),1),
                                     xywh/torch.tensor([w,h,w,h])],dim=1)
                    pooled = torch.cat([F.adaptive_avg_pool2d(grid,1).flatten(),
                                        F.adaptive_max_pool2d(grid,1).flatten()])
                    row = dict(image_id=iid,image_key=f"{r['dataset']}:{iid}",image_sha256=r["sha256"],
                               label=r["y_true"],q=q,s0=s0,pooled=pooled,candidates=six,candidate_count=len(keep),
                               m0_prediction=q and s0>=cfg["threshold"], F=grid)
                    if split == "train":
                        # SWL supervision converts native XYXY to FP64 before subtracting boundaries.
                        xywh64 = boxes.double()
                        xywh64[:,2:] -= xywh64[:,:2]
                        row["swl_targets"] = swl_targets(xywh64.numpy(),truth.get(iid,[]))
                    rows.append(row)
                yield rows
        assert cursor == len(items) == COUNTS[split][0]
        if frozen is not None:
            equal_state(frozen, snapshot(model))
    finally:
        handle.remove()


def stream(seed, cfg, data, split, device, only=None):
    for batch in batches(seed,cfg,data,split,device,only):
        for row in batch:
            grid = row.pop("F")
            yield row, grid


def validate_grid(path):
    grid = load(path)
    assert grid.shape == (256,80,80) and grid.dtype == torch.float32
    return grid


def verified_index(job,cfg,seed,split):
    path = job/"index"/f"d{seed}"/(split+".pt")
    receipt = read(path.with_suffix(".json"))
    assert sha(path)==receipt["sha256"] and receipt["detector"]==cfg["checkpoint_sha256"]
    return path,load(path),receipt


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
                save(path, grid.clone())
                grid_hashes[str(row["image_id"])] = sha(path)
        if need_grids:
            write(grid_receipt, grid_hashes)
        if not cached:
            assert (len(rows), sum(r["label"] for r in rows)) == COUNTS[split]
            save(index, rows)
            write(record, {"detector":cfg["checkpoint_sha256"], "sha256":sha(index), "images":len(rows)})
