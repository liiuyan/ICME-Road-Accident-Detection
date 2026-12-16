"""Original expanded-box average pooling generalized to separate X/Y resize gains."""
import math

import torch
from torch.nn import functional as F


def feature_bounds(frame, box, expansion):
    oh, ow = frame.original_hw
    ih, iw = frame.input_hw
    _, fh, fw = frame.feature.shape
    sx, sy = frame.scale_xy
    px, py = frame.pad_xy
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max(0.5, (x2 - x1) * expansion / 2), max(0.5, (y2 - y1) * expansion / 2)
    x1, y1, x2, y2 = max(0, cx - hw), max(0, cy - hh), min(ow, cx + hw), min(oh, cy + hh)
    a = min(fw - 1, max(0, math.floor((x1 * sx + px) * fw / iw)))
    b = min(fh - 1, max(0, math.floor((y1 * sy + py) * fh / ih)))
    c = min(fw, max(a + 1, math.ceil((x2 * sx + px) * fw / iw)))
    d = min(fh, max(b + 1, math.ceil((y2 * sy + py) * fh / ih)))
    return a, b, c, d


def pool_context(frame, topk=12, scales=(1.5, 2.0), storage_dtype="float16"):
    scales = tuple(scales)
    if not isinstance(topk, int) or topk < 1 or not scales or list(scales) != sorted(set(scales)):
        raise ValueError("Positive topk and unique sorted scales required")
    if any(not math.isfinite(s) or s <= 1 for s in scales):
        raise ValueError("Context expansion scales must exceed one")
    if storage_dtype not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32")
    feature = frame.feature.detach().float().cpu()
    channels = feature.shape[0]
    tokens = torch.zeros(topk, channels * len(scales))
    confidence = torch.zeros(topk)
    mask = torch.zeros(topk, dtype=torch.bool)
    order = frame.scores.detach().cpu().argsort(descending=True)[:topk]
    for index, candidate in enumerate(order.tolist()):
        parts = []
        for scale in scales:
            x1, y1, x2, y2 = feature_bounds(frame, frame.boxes[candidate], scale)
            parts.append(F.adaptive_avg_pool2d(feature[:, y1:y2, x1:x2], 1).flatten())
        tokens[index] = torch.cat(parts)
        confidence[index] = frame.scores[candidate].detach().cpu()
        mask[index] = True
    dtype = getattr(torch, storage_dtype)
    tokens, confidence = tokens.to(dtype), confidence.to(dtype)
    if not torch.isfinite(tokens).all():
        raise ValueError("Feature overflow in storage dtype; use float32 and retrain")
    return {"context": tokens, "confidence": confidence, "mask": mask}

