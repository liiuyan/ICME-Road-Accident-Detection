"""Synthetic interface fixture ONLY. Not a trained detector or scientific baseline."""
import torch
from torch.nn import functional as F

from context_or.contracts import DetectionFrame


class DemoAdapter:
    def __init__(self, device="cpu", detector_id="synthetic-fixture-v1"):
        self.detector_id = detector_id

    def identity(self):
        return dict(adapter="synthetic_fixture_v1", detector_id=self.detector_id,
                    feature_channels=3, semantics="synthetic_smoke_only")

    def predict(self, image):
        h, w = image.shape[:2]
        feature = F.adaptive_avg_pool2d(
            torch.from_numpy(image.copy()).permute(2, 0, 1).float().div(255), (8, 8))
        marker = int(image[0, 0, 2])
        if marker % 7 == 0:
            boxes, scores = torch.empty(0, 4), torch.empty(0)
        else:
            boxes = torch.tensor([[w * .25, h * .25, w * .65, h * .65]])
            scores = torch.tensor([0.15 + (marker % 6) * .12])
        return DetectionFrame(boxes, scores, feature, (h, w), (h, w), (1., 1.), (0., 0.)).validate(image)

    def close(self):
        pass

