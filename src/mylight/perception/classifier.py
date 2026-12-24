"""Multi-head signal-head classifier: colour, shape and arrow direction.

Model: torchvision ``mobilenet_v3_small`` (BSD-3-Clause, ImageNet weights)
with a shared 256-d embedding and three independent linear heads:

* colour: RED, YELLOW, GREEN, OFF, UNKNOWN
* shape: CIRCLE, ARROW, OTHER
* direction: LEFT, RIGHT, STRAIGHT, U_TURN, OTHER, UNKNOWN

Crops are cut from the original-resolution frame with 15% context padding and
letterboxed (aspect preserved, zero padded) to 96x96.

The prediction keeps the full probability vector of every head, and a
secondary colour when a second lamp colour is also likely, so a head that
shows two lit lamps is not collapsed into one label. Heads abstain to UNKNOWN
with an explicit reason when the crop is too narrow to read a shape
(``< 15 px`` wide) or when the top probability is below a threshold
calibrated on the validation splits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from mylight.perception.labels import COLORS, DIRECTIONS, SHAPES
from mylight.perception.taxonomy import ArrowDirection, BoundingBox, SignalColor, SignalShape

INPUT_SIZE = 96
CONTEXT_PAD = 0.15
MIN_READABLE_WIDTH = 15.0
SECONDARY_COLOR_MIN_PROB = 0.2

_LEFT = DIRECTIONS.index(ArrowDirection.LEFT)
_RIGHT = DIRECTIONS.index(ArrowDirection.RIGHT)


def flip_direction(direction: ArrowDirection) -> ArrowDirection:
    """Direction label after a horizontal flip: LEFT and RIGHT swap."""
    if direction is ArrowDirection.LEFT:
        return ArrowDirection.RIGHT
    if direction is ArrowDirection.RIGHT:
        return ArrowDirection.LEFT
    return direction


def flip_direction_index(index: int) -> int:
    """Index-level version of :func:`flip_direction` (IGNORE passes through)."""
    if index == _LEFT:
        return _RIGHT
    if index == _RIGHT:
        return _LEFT
    return index


def hflip_with_label(image: np.ndarray, direction: int) -> tuple[np.ndarray, int]:
    """Horizontally flip an HWC crop and update its direction label index."""
    return np.ascontiguousarray(image[:, ::-1]), flip_direction_index(direction)


def crop_with_context(image: np.ndarray, box: BoundingBox, pad: float = CONTEXT_PAD) -> np.ndarray:
    h, w = image.shape[:2]
    px, py = box.width * pad, box.height * pad
    x1 = int(max(0, np.floor(box.x_min - px)))
    y1 = int(max(0, np.floor(box.y_min - py)))
    x2 = int(min(w, np.ceil(box.x_max + px)))
    y2 = int(min(h, np.ceil(box.y_max + py)))
    x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
    return image[y1:y2, x1:x2]


def letterbox(crop_bgr: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Resize keeping aspect ratio into a size x size uint8 BGR canvas."""
    h, w = crop_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def to_input(canvas_bgr: np.ndarray) -> np.ndarray:
    """HWC uint8 BGR -> CHW float32 RGB in [0, 1]."""
    return np.ascontiguousarray(canvas_bgr[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Thresholds:
    """Minimum top-class probability per head before the head answers."""

    color: float = 0.5
    shape: float = 0.5
    direction: float = 0.5


@dataclass
class CropPrediction:
    color: SignalColor
    shape: SignalShape
    direction: ArrowDirection
    color_probs: dict[str, float]
    shape_probs: dict[str, float]
    direction_probs: dict[str, float]
    secondary_color: SignalColor | None = None
    abstain_reasons: dict[str, str] = field(default_factory=dict)

    @property
    def abstained(self) -> bool:
        return bool(self.abstain_reasons)


def interpret(
    color_p: np.ndarray,
    shape_p: np.ndarray,
    direction_p: np.ndarray,
    crop_width: float,
    thresholds: Thresholds = Thresholds(),
) -> CropPrediction:
    """Turn per-head probabilities for one crop into a prediction with abstention."""
    reasons: dict[str, str] = {}
    ci, si, di = int(color_p.argmax()), int(shape_p.argmax()), int(direction_p.argmax())
    color, shape, direction = COLORS[ci], SHAPES[si], DIRECTIONS[di]
    if color_p[ci] < thresholds.color:
        color, reasons["color"] = SignalColor.UNKNOWN, "low_confidence"
    if crop_width < MIN_READABLE_WIDTH:
        shape, reasons["shape"] = SignalShape.UNKNOWN, "too_small"
        direction, reasons["direction"] = ArrowDirection.UNKNOWN, "too_small"
    else:
        if shape_p[si] < thresholds.shape:
            shape, reasons["shape"] = SignalShape.UNKNOWN, "low_confidence"
        if shape is not SignalShape.ARROW:
            direction = ArrowDirection.UNKNOWN
            if shape is SignalShape.UNKNOWN:
                reasons["direction"] = "shape_unknown"
        elif direction_p[di] < thresholds.direction:
            direction, reasons["direction"] = ArrowDirection.UNKNOWN, "low_confidence"
    secondary = None
    order = np.argsort(-color_p)
    lit = (SignalColor.RED, SignalColor.YELLOW, SignalColor.GREEN)
    second = COLORS[int(order[1])]
    if (
        second in lit
        and COLORS[int(order[0])] in lit
        and color_p[order[1]] >= SECONDARY_COLOR_MIN_PROB
    ):
        secondary = second
    return CropPrediction(
        color=color,
        shape=shape,
        direction=direction,
        color_probs={c.value: float(p) for c, p in zip(COLORS, color_p, strict=True)},
        shape_probs={s.value: float(p) for s, p in zip(SHAPES, shape_p, strict=True)},
        direction_probs={d.value: float(p) for d, p in zip(DIRECTIONS, direction_p, strict=True)},
        secondary_color=secondary,
        abstain_reasons=reasons,
    )


# Backend: float32 [N,3,96,96] -> (color logits [N,5], shape logits [N,3], direction logits [N,6])
ClassifierBackend = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


class SignalHeadClassifier:
    def __init__(self, backend: ClassifierBackend, thresholds: Thresholds = Thresholds()) -> None:
        self.backend = backend
        self.thresholds = thresholds

    def probabilities(self, image_bgr: np.ndarray, boxes: list[BoundingBox]):
        if not boxes:
            empty = np.zeros((0,), np.float32)
            return empty, empty, empty
        batch = np.stack([to_input(letterbox(crop_with_context(image_bgr, b))) for b in boxes])
        c, s, d = self.backend(batch)
        return softmax(c), softmax(s), softmax(d)

    def classify(self, image_bgr: np.ndarray, boxes: list[BoundingBox]) -> list[CropPrediction]:
        if not boxes:
            return []
        cp, sp, dp = self.probabilities(image_bgr, boxes)
        return [
            interpret(cp[k], sp[k], dp[k], boxes[k].width, self.thresholds)
            for k in range(len(boxes))
        ]


def onnx_classifier_backend(path: str, threads: int | None = None) -> ClassifierBackend:
    """ONNX Runtime backend; pads/chunks to the graph's static batch size."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    static_batch = inp.shape[0] if isinstance(inp.shape[0], int) else None

    def run(batch: np.ndarray):
        if static_batch is None:
            c, s, d = sess.run(None, {inp.name: batch})
            return c, s, d
        outs: list[list[np.ndarray]] = [[], [], []]
        for start in range(0, batch.shape[0], static_batch):
            chunk = batch[start : start + static_batch]
            n = chunk.shape[0]
            if n < static_batch:
                chunk = np.concatenate(
                    [chunk, np.zeros((static_batch - n, *chunk.shape[1:]), chunk.dtype)]
                )
            for k, o in enumerate(sess.run(None, {inp.name: chunk})):
                outs[k].append(o[:n])
        c, s, d = (np.concatenate(o) for o in outs)
        return c, s, d

    return run
