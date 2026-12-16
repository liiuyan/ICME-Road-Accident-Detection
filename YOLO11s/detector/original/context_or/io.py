import importlib
import json
from pathlib import Path

import numpy as np
import torch


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_symbol(name):
    module, sep, symbol = name.partition(":")
    if not sep:
        raise ValueError("Use module.path:factory_name")
    return getattr(importlib.import_module(module), symbol)


def load_manifest(path):
    path = Path(path).resolve()
    obj = read_json(path)
    root = (path.parent / obj.get("root", ".")).resolve()
    rows = obj["samples"]
    if not rows:
        raise ValueError("Empty manifest")
    ids, paths, groups = set(), set(), {}
    result = []
    for row in rows:
        r = dict(row)
        if not isinstance(r.get("id"), str) or not r["id"] or r["id"] in ids:
            raise ValueError("Every sample needs a globally unique nonempty ID")
        if r.get("split") not in ("train", "val", "test", "finaltest", "predict"):
            raise ValueError("Unknown split")
        if r["split"] != "predict" and (type(r.get("label")) is not int or r["label"] not in (0, 1)):
            raise ValueError("Image-level label must be integer 0 or 1")
        r["path"] = str((root / r["image"]).resolve())
        if r["path"] in paths:
            raise ValueError("Repeated image path across manifest rows")
        group = r.get("event_id")
        if group is not None:
            if not isinstance(group, str) or not group:
                raise ValueError("event_id must be a nonempty string when supplied")
            if group in groups and groups[group] != r["split"]:
                raise ValueError("Event leakage across splits")
            groups[group] = r["split"]
        ids.add(r["id"])
        paths.add(r["path"])
        result.append(r)
    return result


def configure(seed=0, device="cpu"):
    import os
    import random
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device).isdigit():
        device = f"cuda:{device}"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def save_pt(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(value, stream)


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_disjoint(rows, others):
    for key in ("id", "path", "event_id"):
        left = {r[key] for r in rows if r.get(key) is not None}
        right = {r[key] for r in others if r.get(key) is not None}
        if left & right:
            raise ValueError(f"Cross-split overlap by {key}: {sorted(left & right)[:3]}")

