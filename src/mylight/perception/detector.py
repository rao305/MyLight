"""Signal-head detector inference: full-frame and tiled upper-frame modes.

The network (see :mod:`mylight.perception.detector_model`) predicts a centre
heatmap, log box size and sub-cell offset on a stride-4 grid. Everything in
this module is NumPy only, so the same code runs with an ONNX Runtime session
on a desktop CPU or a Raspberry Pi, or with the PyTorch model during
evaluation.

Two inference modes:

* ``full_frame``: the whole frame is resized to a fixed input (default
  800x1024 for a 1550x2048 portrait frame, so about 0.5x) and run once.
* ``tiled_upper``: overlapping native-resolution tiles cover the upper part
  of the frame (default 65% of the height, where signal heads appear). Tiles
  are run as one static batch, boxes are shifted back to frame coordinates,
  boxes cut by an interior tile edge are down-weighted, and the union is merged
  with class-agnostic NMS.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from mylight.perception.taxonomy import BoundingBox

OUTPUT_STRIDE = 4

# Backend: float32 NCHW RGB batch in [0, 1] -> (peaks [N,1,h,w], reg [N,4,h,w]).
Backend = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    score: float


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    width: int
    height: int


def _starts(length: int, tile: int, min_overlap: int) -> list[int]:
    if tile >= length:
        return [0]
    n = math.ceil((length - min_overlap) / (tile - min_overlap))
    n = max(n, 2)
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def upper_tiles(
    frame_w: int,
    frame_h: int,
    tile_w: int = 832,
    tile_h: int = 736,
    upper_fraction: float = 0.65,
    min_overlap: int = 96,
) -> list[Tile]:
    """Overlapping tiles covering the top ``upper_fraction`` of the frame."""
    region_h = min(frame_h, round(frame_h * upper_fraction))
    xs = _starts(frame_w, tile_w, min_overlap)
    ys = _starts(region_h, tile_h, min_overlap)
    return [Tile(x, y, tile_w, tile_h) for y in ys for x in xs]


def nms(
    boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5, ios_thr: float = 0.8
) -> list[int]:
    """Greedy class-agnostic NMS.

    A box is also suppressed when its intersection over the smaller box area
    exceeds ``ios_thr``, which removes partial boxes nested in a full box.
    """
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        ix = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        iy = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = ix * iy
        union = area[i] + area[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        smaller = np.minimum(area[i], area[rest])
        ios = np.where(smaller > 0, inter / np.maximum(smaller, 1e-9), 0.0)
        order = rest[(iou < iou_thr) & (ios < ios_thr)]
    return keep


def decode(
    peaks: np.ndarray,
    reg: np.ndarray,
    score_threshold: float,
    max_detections: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode one image's outputs into (boxes [K,4] xyxy in input pixels, scores [K])."""
    heat = peaks.reshape(-1)
    idx = np.flatnonzero(heat >= score_threshold)
    if idx.size > max_detections:
        idx = idx[np.argpartition(-heat[idx], max_detections - 1)[:max_detections]]
    h, w = peaks.shape[-2:]
    ys, xs = np.divmod(idx, w)
    reg = reg.reshape(4, h * w)
    bw = np.exp(np.clip(reg[0, idx], -2.0, 7.0))
    bh = np.exp(np.clip(reg[1, idx], -2.0, 7.0))
    cx = (xs + reg[2, idx]) * OUTPUT_STRIDE
    cy = (ys + reg[3, idx]) * OUTPUT_STRIDE
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    return boxes.astype(np.float32), heat[idx].astype(np.float32)


def to_input(image_bgr: np.ndarray) -> np.ndarray:
    """HWC uint8 BGR -> CHW float32 RGB in [0, 1]."""
    rgb = image_bgr[..., ::-1].astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def merge_tile_detections(
    per_tile: list[tuple[np.ndarray, np.ndarray]],
    tiles: list[Tile],
    frame_w: int,
    frame_h: int,
    iou_thr: float = 0.5,
    edge_margin: float = 2.0,
    edge_penalty: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift tile boxes to frame coordinates, down-weight edge-cut boxes, then NMS."""
    all_boxes, all_scores = [], []
    for (boxes, scores), t in zip(per_tile, tiles, strict=True):
        if len(boxes) == 0:
            continue
        b = boxes.copy()
        s = scores.copy()
        cut = np.zeros(len(b), dtype=bool)
        if t.x0 > 0:
            cut |= b[:, 0] <= edge_margin
        if t.y0 > 0:
            cut |= b[:, 1] <= edge_margin
        if t.x0 + t.width < frame_w:
            cut |= b[:, 2] >= t.width - edge_margin
        if t.y0 + t.height < frame_h:
            cut |= b[:, 3] >= t.height - edge_margin
        s[cut] *= edge_penalty
        b[:, [0, 2]] += t.x0
        b[:, [1, 3]] += t.y0
        all_boxes.append(b)
        all_scores.append(s)
    if not all_boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, frame_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, frame_h)
    keep = nms(boxes, scores, iou_thr)
    return boxes[keep], scores[keep]


def extract_tiles(image_bgr: np.ndarray, tiles: list[Tile]) -> np.ndarray:
    """Stack tiles into a float32 NCHW batch, zero-padding past the frame edge."""
    h, w = image_bgr.shape[:2]
    out = np.zeros((len(tiles), 3, tiles[0].height, tiles[0].width), np.float32)
    for k, t in enumerate(tiles):
        x1, y1 = min(w, t.x0 + t.width), min(h, t.y0 + t.height)
        patch = image_bgr[t.y0 : y1, t.x0 : x1]
        out[k, :, : patch.shape[0], : patch.shape[1]] = to_input(patch)
    return out


class SignalHeadDetector:
    """Runs a detector backend in ``full_frame`` or ``tiled_upper`` mode."""

    MODES = ("full_frame", "tiled_upper")

    def __init__(
        self,
        backend: Backend,
        mode: str = "tiled_upper",
        score_threshold: float = 0.3,
        full_frame_size: tuple[int, int] = (800, 1024),
        tile_size: tuple[int, int] = (832, 736),
        upper_fraction: float = 0.65,
        nms_iou: float = 0.5,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.backend = backend
        self.mode = mode
        self.score_threshold = score_threshold
        self.full_frame_size = full_frame_size
        self.tile_size = tile_size
        self.upper_fraction = upper_fraction
        self.nms_iou = nms_iou

    def tiles_for(self, frame_w: int, frame_h: int) -> list[Tile]:
        return upper_tiles(frame_w, frame_h, *self.tile_size, upper_fraction=self.upper_fraction)

    def detect_arrays(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = image_bgr.shape[:2]
        if self.mode == "full_frame":
            in_w, in_h = self.full_frame_size
            scale = min(in_w / w, in_h / h)
            rw, rh = round(w * scale), round(h * scale)
            resized = cv2.resize(image_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
            batch = np.zeros((1, 3, in_h, in_w), np.float32)
            batch[0, :, :rh, :rw] = to_input(resized)
            peaks, reg = self.backend(batch)
            boxes, scores = decode(peaks[0], reg[0], self.score_threshold)
            boxes /= scale
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
            keep = nms(boxes, scores, self.nms_iou)
            return boxes[keep], scores[keep]
        tiles = self.tiles_for(w, h)
        peaks, reg = self.backend(extract_tiles(image_bgr, tiles))
        per_tile = [decode(peaks[k], reg[k], self.score_threshold) for k in range(len(tiles))]
        return merge_tile_detections(per_tile, tiles, w, h, self.nms_iou)

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        boxes, scores = self.detect_arrays(image_bgr)
        return [
            Detection(BoundingBox(*map(float, b)), float(s))
            for b, s in zip(boxes, scores, strict=True)
        ]


def onnx_backend(path: str, threads: int | None = None) -> Backend:
    """ONNX Runtime CPU backend for an exported static-shape detector.

    Batches larger or smaller than the graph's static batch are split into
    chunks and zero-padded.
    """
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    static_batch = inp.shape[0] if isinstance(inp.shape[0], int) else None

    def run(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if static_batch is None or batch.shape[0] == static_batch:
            peaks, reg = sess.run(None, {inp.name: batch})
            return peaks, reg
        outs_p, outs_r = [], []
        for start in range(0, batch.shape[0], static_batch):
            chunk = batch[start : start + static_batch]
            n = chunk.shape[0]
            if n < static_batch:
                pad = np.zeros((static_batch - n, *chunk.shape[1:]), chunk.dtype)
                chunk = np.concatenate([chunk, pad])
            p, r = sess.run(None, {inp.name: chunk})
            outs_p.append(p[:n])
            outs_r.append(r[:n])
        return np.concatenate(outs_p), np.concatenate(outs_r)

    return run
