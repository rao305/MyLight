"""Experimental offline evidence from road-marking crops.

A visible marking is evidence, not a driving instruction. Association is
deliberately conservative and requires observed bounds on both sides of a
lane across the marking. It never returns permission to proceed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

ARROW_CLASSES = (
    "left_arrow",
    "right_arrow",
    "straight_arrow",
    "straight_left_arrow",
    "straight_right_arrow",
    "other",
)


def crop_marking(image_rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite(box).all() or x2 - x1 < 5 or y2 - y1 < 5:
        raise ValueError("Invalid marking box")
    dx, dy = (x2 - x1) * 0.12, (y2 - y1) * 0.12
    bounds = (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Marking box is outside frame")
    crop = Image.fromarray(image_rgb).crop(bounds)
    return np.asarray(crop.resize((160, 160), Image.Resampling.BILINEAR))


def hog_features(images: list[np.ndarray]) -> np.ndarray:
    from skimage.feature import hog

    return np.stack(
        [
            hog(
                cv2.cvtColor(cv2.resize(x, (96, 96)), cv2.COLOR_RGB2GRAY),
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
            )
            for x in images
        ]
    )


class LinearMarkingClassifier:
    """Portable linear head with scaler folded into weights, no pickle."""

    def __init__(self, weights, bias, classes):
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.classes_ = np.asarray(classes)
        if self.weights.ndim != 2 or self.weights.shape[0] != len(ARROW_CLASSES):
            raise ValueError("Invalid marking weights")
        if self.bias.shape != (len(ARROW_CLASSES),) or list(self.classes_) != list(
            range(len(ARROW_CLASSES))
        ):
            raise ValueError("Invalid marking bias/class order")
        if not np.isfinite(self.weights).all() or not np.isfinite(self.bias).all():
            raise ValueError("Non-finite marking weights")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"], data["bias"], data["classes"])

    def decision_function(self, x):
        return np.asarray(x, dtype=np.float32) @ self.weights.T + self.bias


@dataclass(frozen=True)
class MarkingEvidence:
    box: tuple[float, float, float, float]
    label: str
    detection_score: float
    classification_margin: float


def classify_crops(model, image_rgb: np.ndarray, boxes: np.ndarray, scores: np.ndarray):
    if len(boxes) != len(scores):
        raise ValueError("Inconsistent detections")
    crops = []
    valid = []
    for i, box in enumerate(boxes):
        try:
            crops.append(crop_marking(image_rgb, box))
            valid.append(i)
        except ValueError:
            continue
    if not crops:
        return []
    x = hog_features(crops)
    margins = np.asarray(model.decision_function(x))
    # Standard multiclass decision scores are not probabilities.
    if margins.ndim != 2 or margins.shape[1] != len(ARROW_CLASSES):
        raise ValueError("Expected one score per known marking class")
    classes = np.asarray(model.classes_)
    if list(classes) != list(range(len(ARROW_CLASSES))):
        raise ValueError("Unexpected marking class mapping")
    order = np.argsort(margins, axis=1)
    return [
        MarkingEvidence(
            tuple(map(float, boxes[i])),
            ARROW_CLASSES[order[n, -1]],
            float(scores[i]),
            float(margins[n, order[n, -1]] - margins[n, order[n, -2]]),
        )
        for n, i in enumerate(valid)
    ]


def _bounds_at_y(points, ys):
    if len(points) < 3:
        return None
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        return None
    a = a[np.argsort(a[:, 1])]
    if np.any(np.diff(a[:, 1]) <= 0) or ys[0] < a[0, 1] or ys[-1] > a[-1, 1]:
        return None
    # Do not extrapolate beyond observed boundaries, or bridge a large gap.
    indices = np.searchsorted(a[:, 1], ys, side="right").clip(1, len(a) - 1)
    if np.any(a[indices, 1] - a[indices - 1, 1] > 0.12):
        return None
    return np.interp(ys, a[:, 1], a[:, 0])


def classify_ownership(box, frame_size, lane_bounds, *, margin_fraction=0.08) -> str:
    """Evaluate a marking against already supplied normalised lane bounds.

    Both sides must bracket the entire marking over its measured vertical
    extent; overlapping, unobserved or inconsistent geometry is UNKNOWN.
    Offline spatial evidence only, not a guarantee of actual lane ownership.
    """
    if not lane_bounds or not lane_bounds.get("normalised"):
        return "UNKNOWN"
    w, h = frame_size
    if w <= 0 or h <= 0:
        return "UNKNOWN"
    x1, y1, x2, y2 = np.asarray(box, float) / np.array([w, h, w, h])
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return "UNKNOWN"
    ys = np.linspace(y1, y2, 5)
    left = _bounds_at_y(lane_bounds.get("left", []), ys)
    right = _bounds_at_y(lane_bounds.get("right", []), ys)
    if left is None or right is None:
        return "UNKNOWN"
    width = right - left
    if np.any(width <= 0.025) or np.any(width > 0.9):
        return "UNKNOWN"
    if np.all(x2 < left) or np.all(x1 > right):
        return "ADJACENT"
    margin = width * margin_fraction
    if np.all(x1 >= left + margin) and np.all(x2 <= right - margin):
        return "OWNED_EVIDENCE"
    return "UNKNOWN"


def resolve_evidence(markings, frame_size, lane_bounds, *, det_threshold, margin_threshold):
    accepted = []
    uncertain = False
    for marking in markings:
        ownership = classify_ownership(marking.box, frame_size, lane_bounds)
        if ownership == "ADJACENT":
            continue
        if (
            marking.detection_score < det_threshold
            or marking.classification_margin < margin_threshold
        ):
            uncertain = True
            continue
        if marking.label == "other":
            continue
        if ownership != "OWNED_EVIDENCE":
            uncertain = True
            continue
        accepted.append(marking.label)
    options = set(accepted)
    # Multiple or conflicting directions, unknown ownership, and poor evidence
    # remain abstentions. This is descriptive marking evidence, never intent.
    if (
        uncertain
        or len(options) != 1
        or not options.issubset({"left_arrow", "right_arrow", "straight_arrow"})
    ):
        return {"observed_marking": "UNKNOWN", "go": False}
    return {"observed_marking": next(iter(options)), "go": False}
