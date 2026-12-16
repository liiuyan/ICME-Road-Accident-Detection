"""Pinned PyTorch Ultralytics detection adapter. No implicit downloads."""
from pathlib import Path

import numpy as np
import torch

from context_or.contracts import DetectionFrame


class UltralyticsAdapter:
    def __init__(self, checkpoint, detector_id, target_classes, feature_layer="model.4",
                 imgsz=640, conf=0.001, iou=0.7, max_det=300, rect=True,
                 half=False, device="cpu"):
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.engine.results import Results
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        from ultralytics.utils import ops
        if ultralytics.__version__ != "8.4.22":
            raise RuntimeError("This adapter is verified against ultralytics==8.4.22; use that version or explicitly port/test the adapter")
        path = Path(checkpoint)
        if not path.is_file() or path.suffix.lower() != ".pt":
            raise ValueError("Provide an existing local PyTorch .pt detector checkpoint")
        if not detector_id or not target_classes or any(type(c) is not int or c < 0 for c in target_classes):
            raise ValueError("Specify detector_id and target-event class IDs")
        if not 0 <= conf <= 1 or not 0 <= iou <= 1 or max_det < 1:
            raise ValueError("Invalid candidate filtering")
        if half and str(device) == "cpu":
            raise ValueError("half=True requires a compatible accelerator")
        self.model = YOLO(str(path), task="detect")
        if self.model.task != "detect":
            raise ValueError("Only axis-aligned object detection is supported by this adapter")
        if not set(target_classes).issubset(set(self.model.names)):
            raise ValueError("target_classes contains an unknown detector class ID")
        self.model.model.eval().requires_grad_(False)
        self.values = {}
        module = self.model.model.get_submodule(feature_layer)
        self.handles = [module.register_forward_hook(self._feature)]
        self.config = dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                           rect=rect, half=half, classes=list(target_classes), device=str(device))
        self.meta = dict(adapter="ultralytics_detection_v1", version=ultralytics.__version__,
                         torch=str(torch.__version__), device_type=torch.device(str(device)).type,
                         detector_id=detector_id, checkpoint_bytes=path.stat().st_size,
                         feature_layer=feature_layer,
                         settings={k: v for k, v in self.config.items() if k != "device"})

        class RecordedPredictor(DetectionPredictor):
            def pre_transform(predictor, images):
                if len(images) != 1:
                    raise ValueError("Use one image per forward pass")
                transformed = super().pre_transform(images)
                oh, ow = images[0].shape[:2]
                ih, iw = transformed[0].shape[:2]
                gain = min(iw / ow, ih / oh)
                left = round((iw - round(ow * gain)) / 2 - 0.1)
                top = round((ih - round(oh * gain)) / 2 - 0.1)
                predictor.mapping = ((oh, ow), (ih, iw), (gain, gain), (left, top))
                return transformed

            def construct_result(predictor, pred, img, orig_img, img_path):
                original, canvas, scale, pad = predictor.mapping
                if tuple(img.shape[-2:]) != canvas or tuple(orig_img.shape[:2]) != original:
                    raise RuntimeError("Stale letterbox mapping")
                pred = pred.clone()
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape,
                                              ratio_pad=(scale, pad))
                return Results(orig_img, path=img_path, names=predictor.model.names, boxes=pred[:, :6])

        self.predictor_type = RecordedPredictor

    def _feature(self, module, args, output):
        if not torch.is_tensor(output) or output.ndim != 4 or output.shape[0] != 1:
            raise ValueError("Select a feature_layer that returns spatial [1,C,H,W]")
        self.values["feature"] = output[0].detach().clone()

    def identity(self):
        return dict(self.meta)

    @torch.inference_mode()
    def predict(self, image):
        self.values.clear()
        # Ultralytics numpy source is BGR; public adapter contract is RGB.
        result = self.model.predict(source=np.ascontiguousarray(image[:, :, ::-1]),
                                    predictor=self.predictor_type, batch=1,
                                    verbose=False, save=False, augment=False, **self.config)[0]
        if "feature" not in self.values:
            raise RuntimeError("Feature hook did not fire for this image")
        original, canvas, scale, pad = self.model.predictor.mapping
        boxes, scores = result.boxes.xyxy.detach().cpu(), result.boxes.conf.detach().cpu()
        valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
        frame = DetectionFrame(boxes[valid], scores[valid], self.values["feature"].cpu(),
                               original, canvas, scale, pad)
        return frame.validate(image)

    def close(self):
        for handle in self.handles:
            handle.remove()

