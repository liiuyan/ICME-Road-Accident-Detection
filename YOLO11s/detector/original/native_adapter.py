"""Native YOLO boxes preserved; feature mapping records actual integer LetterBox padding."""
import hashlib
import os
from pathlib import Path

from common import ROOT, ASSETS, sha, state_sha, source_identity, write

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "environment/ultralytics_settings"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
os.environ["YOLO_AUTOINSTALL"] = "false"

import numpy as np
from PIL import Image
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from context_or.contracts import DetectionFrame
from context_or.features import pool_context, feature_bounds


def decode(path):
    with Image.open(path) as image:
        return np.ascontiguousarray(np.array(image.convert("RGB")), dtype=np.uint8)


def array_sha(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def mapping(original, canvas, target=(640, 640)):
    oh, ow = original
    ih, iw = canvas
    gain = min(target[0] / oh, target[1] / ow)
    resized = (round(oh * gain), round(ow * gain))
    dh, dw = ih - resized[0], iw - resized[1]
    left, top = round(dw / 2 - 0.1), round(dh / 2 - 0.1)
    right, bottom = round(dw / 2 + 0.1), round(dh / 2 + 0.1)
    assert left + right + resized[1] == iw and top + bottom + resized[0] == ih
    return {"original_hw": list(original), "input_hw": list(canvas), "target_hw": list(target),
            "resize_hw": list(resized), "scale_xy": [gain, gain], "pad_xy": [left, top],
            "padding_ltrb": [left, top, right, bottom], "scale_semantics": "nominal_letterbox_gain"}


class RecordedPredictor(DetectionPredictor):
    def pre_transform(self, images):
        assert len(images) == 1
        transformed = super().pre_transform(images)
        self.geometry = mapping(images[0].shape[:2], transformed[0].shape[:2], tuple(self.imgsz))
        self.geometry["letterbox_bgr_sha256"] = array_sha(transformed[0])
        return transformed

    def preprocess(self, images):
        value = super().preprocess(images)
        self.preprocessed_sha256 = array_sha(value.detach().cpu().numpy())
        assert value.dtype == torch.float32
        return value

    # construct_result is intentionally inherited unchanged from DetectionPredictor.


class NativeEngine:
    def __init__(self, checkpoint, hook=True):
        assert ultralytics.__version__ == "8.4.22"
        self.path = Path(checkpoint)
        self.byte_sha = sha(self.path)
        self.model = YOLO(str(self.path), task="detect")
        self.model.model.eval().requires_grad_(False)
        self.hook_enabled = hook
        self.feature = None
        self.handle = self.model.model.get_submodule("model.4").register_forward_hook(self.capture) if hook else None
        self.settings = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, rect=True, half=False,
                             classes=[0], device="cuda:0", batch=1, augment=False, verbose=False, save=False)
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), predictor=RecordedPredictor, **self.settings)
        self.model.model.eval().requires_grad_(False)
        self.feature = None
        self.initial_state = state_sha(self.model.model.state_dict())

    def capture(self, module, args, output):
        assert output.ndim == 4 and output.shape[0] == 1 and output.shape[1] == 256
        assert output.dtype == torch.float32
        self.feature = output[0].detach().clone().cpu()

    def identity(self):
        return {"checkpoint_sha256": self.byte_sha, "ultralytics": ultralytics.__version__,
                "torch": str(torch.__version__), "settings": self.settings, "feature_layer": "model.4",
                "channels": 256, "context_dim": 512, "topk": 12, "scales": [1.5, 2.0],
                "storage_dtype": "float32", "pooling_device": "cpu", "sort_device": "cpu",
                "geometry_policy": "native_boxes_nominal_gain_actual_integer_padding_v1",
                "decoder_sha256": sha(Path(__file__)), "source_sha256": source_identity(),
                "manifest_sha256": sha(ASSETS / "DATA_MANIFEST.json"), "fused_tensor_sha256": self.initial_state,
                "backend": {"autocast": False, "TF32": False, "deterministic": True,
                            "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                            "gpu": torch.cuda.get_device_name(), "cublas": os.environ["CUBLAS_WORKSPACE_CONFIG"]}}

    @torch.inference_mode()
    def predict(self, image, image_id):
        self.feature = None
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        with torch.autocast(device_type="cuda", enabled=False):
            result = self.model.predict(bgr, predictor=RecordedPredictor, **self.settings)[0]
        native = result.boxes.data.detach().cpu().clone()
        assert native.ndim == 2 and native.shape[1] == 6 and torch.isfinite(native).all()
        assert (native[:, 5] == 0).all()
        geometry = dict(self.model.predictor.geometry)
        record = {"image_id": image_id, "decoded_rgb_sha256": array_sha(image),
                  "preprocessed_sha256": self.model.predictor.preprocessed_sha256,
                  "geometry": geometry, "native": native.tolist(), "native_hex": [[float(x).hex() for x in r] for r in native],
                  "native_m0_score": float(native[:, 4].max()) if len(native) else 0.0,
                  "has_native_candidate": bool(len(native)), "checkpoint_sha256": self.byte_sha}
        record["native_m0_score_hex"] = record["native_m0_score"].hex()
        if not self.hook_enabled:
            return record, None
        assert self.feature is not None and tuple(self.feature.shape[-2:]) == (
            geometry["input_hw"][0] // 8, geometry["input_hw"][1] // 8)
        if len(native) and (native[:, 2:4] <= native[:, 0:2]).any():
            write(ROOT / "verification/DEGENERATE_NATIVE_CANDIDATE.json", record)
            raise ValueError("Degenerate native candidate; approved policy is stop, never silently filter")
        frame = DetectionFrame(native[:, :4], native[:, 4], self.feature,
                               tuple(geometry["original_hw"]), tuple(geometry["input_hw"]),
                               tuple(geometry["scale_xy"]), tuple(geometry["pad_xy"])).validate(image)
        pooled = pool_context(frame, topk=12, scales=(1.5, 2.0), storage_dtype="float32")
        selected = native[:, 4].argsort(descending=True)[:12].tolist()
        record.update(top12_indices=selected, feature_shape=list(self.feature.shape),
                      feature_sha256=array_sha(self.feature.numpy()),
                      roi_bounds=[[list(feature_bounds(frame, native[i, :4], scale)) for scale in (1.5, 2.0)] for i in selected],
                      context_sha256=array_sha(pooled["context"].numpy()), confidence_sha256=array_sha(pooled["confidence"].numpy()))
        base = float((pooled["confidence"] * pooled["mask"]).max())
        assert base.hex() == record["native_m0_score_hex"]
        return record, pooled

    def close(self):
        assert sha(self.path) == self.byte_sha
        assert state_sha(self.model.model.state_dict()) == self.initial_state
        if self.handle:
            self.handle.remove()
        self.feature = None
