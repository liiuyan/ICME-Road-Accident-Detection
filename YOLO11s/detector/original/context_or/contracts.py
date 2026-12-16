"""Detector-neutral spatial interface; coordinates always refer to original pixels."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch


@dataclass
class DetectionFrame:
    boxes: torch.Tensor             # [N,4], original-image XYXY, already class-filtered
    scores: torch.Tensor            # [N], target-event confidences in [0,1]
    feature: torch.Tensor           # [C,Hf,Wf], spatial map from the same forward pass
    original_hw: tuple
    input_hw: tuple                 # full padded canvas represented by feature map
    scale_xy: tuple                 # original -> input: x*sx+left, y*sy+top
    pad_xy: tuple                   # actual left,top; never infer fractional padding

    def validate(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Adapter input must be RGB uint8 [H,W,3]")
        if tuple(image.shape[:2]) != tuple(self.original_hw):
            raise ValueError("Frame belongs to a different image")
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4:
            raise ValueError("boxes must have shape [N,4]")
        if self.scores.shape != (len(self.boxes),):
            raise ValueError("scores must align with boxes")
        if self.feature.ndim != 3 or min(self.feature.shape) < 1:
            raise ValueError("A nonempty spatial [C,H,W] feature map is required")
        for tensor in (self.boxes, self.scores, self.feature):
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite adapter output")
        if ((self.scores < 0) | (self.scores > 1)).any():
            raise ValueError("Convert raw logits to declared target-event probabilities first")
        if len(self.boxes):
            h, w = self.original_hw
            if (self.boxes[:, 2:] <= self.boxes[:, :2]).any():
                raise ValueError("Degenerate boxes")
            if (self.boxes < 0).any() or (self.boxes[:, [0, 2]] > w + 1e-3).any() or (self.boxes[:, [1, 3]] > h + 1e-3).any():
                raise ValueError("Return clipped original-pixel XYXY, not normalized/input boxes")
        values = [*self.input_hw, *self.scale_xy, *self.pad_xy]
        if not np.isfinite(values).all() or min(*self.input_hw, *self.scale_xy) <= 0 or min(self.pad_xy) < 0:
            raise ValueError("Invalid recorded spatial transform")
        oh, ow = self.original_hw
        ih, iw = self.input_hw
        sx, sy = self.scale_xy
        px, py = self.pad_xy
        if ow * sx + px > iw + 1.01 or oh * sy + py > ih + 1.01:
            raise ValueError("Transform maps beyond the feature canvas")
        return self


class DetectorAdapter(Protocol):
    def identity(self) -> dict:
        """Stable JSON metadata: architecture, checkpoint ID, preprocess, layer, class policy."""
        ...

    def predict(self, image: np.ndarray) -> DetectionFrame:
        """Input: one RGB uint8 image. Must freeze weights and return detached features."""
        ...

    def close(self):
        """Remove hooks/resources."""
        ...

