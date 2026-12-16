"""Torchvision GeneralizedRCNN adapter (e.g. Faster R-CNN), not tied to YOLO."""
from pathlib import Path

import numpy as np
import torch

from context_or.contracts import DetectionFrame
from context_or.io import load_symbol


class TorchvisionRCNNAdapter:
    def __init__(self, checkpoint, detector_id, target_classes, model_factory,
                 model_kwargs, feature_key="0", conf=0.001, device="cpu"):
        import torchvision
        path = Path(checkpoint)
        if not path.is_file():
            raise ValueError("A locally trained detector state_dict is required")
        if not detector_id or not target_classes or any(type(c) is not int or c < 1 for c in target_classes):
            raise ValueError("Specify detector_id and foreground classes (torchvision background=0)")
        if not 0 <= conf <= 1:
            raise ValueError("Invalid confidence cutoff")
        # The supplied factory must set weights=None and weights_backbone=None.
        self.model = load_symbol(model_factory)(**model_kwargs).to(device)
        checkpoint_data = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint_data.get("model", checkpoint_data.get("state_dict", checkpoint_data))
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        if not all(hasattr(self.model, key) for key in ("transform", "backbone", "roi_heads")):
            raise TypeError("Requires a torchvision GeneralizedRCNN-style model")
        # Native score filtering must not silently remove desired weak candidates.
        self.model.roi_heads.score_thresh = conf
        self.values = {}
        self.feature_key, self.conf, self.classes = feature_key, conf, tuple(target_classes)
        self.device = torch.device(device)
        self.handles = [
            self.model.transform.register_forward_hook(self._transform),
            self.model.backbone.register_forward_hook(self._feature),
        ]
        self.meta = dict(adapter="torchvision_rcnn_v1", version=torchvision.__version__,
                         torch=str(torch.__version__), device_type=self.device.type,
                         detector_id=detector_id, checkpoint_bytes=path.stat().st_size,
                         model_factory=model_factory, model_kwargs=model_kwargs,
                         feature_key=feature_key, target_classes=list(target_classes), conf=conf)

    def _transform(self, module, args, output):
        images = output[0]
        if len(images.image_sizes) != 1:
            raise ValueError("Adapter requires one image per call")
        self.values["resized"] = tuple(images.image_sizes[0])
        self.values["canvas"] = tuple(images.tensors.shape[-2:])

    def _feature(self, module, args, output):
        feature = output[self.feature_key] if isinstance(output, dict) else output
        if feature.ndim != 4 or feature.shape[0] != 1:
            raise ValueError("Selected feature must be spatial BCHW")
        self.values["feature"] = feature[0].detach().clone()

    def identity(self):
        return dict(self.meta)

    @torch.inference_mode()
    def predict(self, image):
        self.values.clear()
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([tensor])[0]
        if set(self.values) != {"resized", "canvas", "feature"}:
            raise RuntimeError("Missing feature or transform hook")
        oh, ow = image.shape[:2]
        rh, rw = self.values["resized"]
        boxes, scores, labels = [out[k].detach().cpu() for k in ("boxes", "scores", "labels")]
        keep = (scores >= self.conf) & torch.tensor([int(c) in self.classes for c in labels], dtype=torch.bool)
        keep &= (boxes[:, 2:] > boxes[:, :2]).all(1)
        frame = DetectionFrame(boxes[keep], scores[keep], self.values["feature"].cpu(),
                               (oh, ow), self.values["canvas"], (rw / ow, rh / oh), (0, 0))
        return frame.validate(image)

    def close(self):
        for handle in self.handles:
            handle.remove()
