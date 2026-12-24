"""Pretrained permissive traffic-light detector wrapper.

Uses torchvision's SSDLite320 MobileNetV3-Large trained on COCO (BSD-3-Clause
code and weights). COCO category 10 is `traffic light`. The detector only
localises heads; colour, shape and direction are handled separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mylight.perception.taxonomy import BoundingBox

COCO_TRAFFIC_LIGHT = 10


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    score: float


class SSDLiteTrafficLightDetector:
    name = "ssdlite320_mobilenet_v3_large_coco"

    def __init__(self, score_threshold: float = 0.2, threads: int | None = None) -> None:
        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
        self.weights_url = weights.url
        self.score_threshold = score_threshold

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        torch = self._torch
        rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            out = self.model([tensor])[0]
        boxes = out["boxes"].numpy()
        labels = out["labels"].numpy()
        scores = out["scores"].numpy()
        dets = []
        for box, label, score in zip(boxes, labels, scores, strict=True):
            if int(label) != COCO_TRAFFIC_LIGHT or float(score) < self.score_threshold:
                continue
            dets.append(
                Detection(
                    BoundingBox(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    float(score),
                )
            )
        return dets
