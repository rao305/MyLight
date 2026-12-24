"""Online multi-object tracker for traffic-signal heads.

Each frame's detections are matched to existing tracks with a cost that mixes
IoU against a constant-velocity prediction, centre distance (relative to the
track's box size), box-size ratio and, when given, an appearance vector (for
example the classifier's colour probabilities). Matching is a Hungarian
assignment with gating. Tracks survive ``max_age`` frames without a match so
that brief occlusions and dropped frames keep the same ``track_id``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from mylight.perception.taxonomy import BoundingBox


@dataclass
class Track:
    track_id: int
    box: BoundingBox
    last_timestamp: float
    hits: int = 1
    missed: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per second (centre)
    appearance: np.ndarray | None = None
    history: list[tuple[float, BoundingBox]] = field(default_factory=list)

    def predict(self, timestamp: float) -> BoundingBox:
        dt = max(0.0, timestamp - self.last_timestamp)
        dx, dy = self.velocity[0] * dt, self.velocity[1] * dt
        b = self.box
        return BoundingBox(b.x_min + dx, b.y_min + dy, b.x_max + dx, b.y_max + dy)


class SignalTracker:
    def __init__(
        self,
        max_age: int = 5,
        min_hits: int = 2,
        max_cost: float = 0.8,
        max_center_dist: float = 3.0,
        max_size_ratio: float = 2.0,
        velocity_smoothing: float = 0.5,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_cost = max_cost
        self.max_center_dist = max_center_dist  # in units of the track's box diagonal
        self.max_size_ratio = max_size_ratio
        self.velocity_smoothing = velocity_smoothing
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1

    def _cost(self, trk: Track, pred: BoundingBox, det: BoundingBox, app) -> float:
        diag = max(np.hypot(trk.box.width, trk.box.height), 4.0)
        dist = np.hypot(pred.center_x - det.center_x, pred.center_y - det.center_y) / diag
        ratio = max(det.width, 1.0) / max(trk.box.width, 1.0)
        if dist > self.max_center_dist or not (
            1 / self.max_size_ratio <= ratio <= self.max_size_ratio
        ):
            return np.inf
        iou = pred.iou(det)
        size_term = min(1.0, abs(np.log(ratio)) / np.log(self.max_size_ratio))
        dist_term = min(1.0, dist / self.max_center_dist)
        cost = 1.0 - (0.45 * iou + 0.35 * (1 - dist_term) + 0.2 * (1 - size_term))
        if app is not None and trk.appearance is not None:
            a, b = np.asarray(app, float), np.asarray(trk.appearance, float)
            sim = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            cost = 0.85 * cost + 0.15 * (1.0 - sim)
        return cost

    def update(
        self,
        boxes: list[BoundingBox],
        timestamp: float,
        appearance: list | None = None,
    ) -> list[int]:
        """Assign a track id to every box in this frame."""
        app = appearance if appearance is not None else [None] * len(boxes)
        ids = [-1] * len(boxes)
        if self.tracks and boxes:
            preds = [t.predict(timestamp) for t in self.tracks]
            cost = np.full((len(self.tracks), len(boxes)), 1e6)
            for i, (trk, pred) in enumerate(zip(self.tracks, preds, strict=True)):
                for j, det in enumerate(boxes):
                    c = self._cost(trk, pred, det, app[j])
                    if np.isfinite(c):
                        cost[i, j] = c
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] <= self.max_cost:
                    self._apply(self.tracks[i], boxes[j], timestamp, app[j])
                    ids[j] = self.tracks[i].track_id
        matched = set(ids)
        for trk in self.tracks:
            if trk.track_id not in matched:
                trk.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        for j, det in enumerate(boxes):
            if ids[j] == -1:
                trk = Track(self._next_id, det, timestamp, appearance=app[j])
                trk.history.append((timestamp, det))
                self._next_id += 1
                self.tracks.append(trk)
                ids[j] = trk.track_id
        return ids

    def _apply(self, trk: Track, det: BoundingBox, timestamp: float, app) -> None:
        dt = timestamp - trk.last_timestamp
        if dt > 0:
            vx = (det.center_x - trk.box.center_x) / dt
            vy = (det.center_y - trk.box.center_y) / dt
            a = self.velocity_smoothing
            trk.velocity = (a * vx + (1 - a) * trk.velocity[0], a * vy + (1 - a) * trk.velocity[1])
        trk.box = det
        trk.last_timestamp = timestamp
        trk.hits += 1
        trk.missed = 0
        if app is not None:
            trk.appearance = np.asarray(app, float)
        trk.history.append((timestamp, det))
        if len(trk.history) > 300:
            trk.history = trk.history[-300:]

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks if t.hits >= self.min_hits and t.missed == 0]
