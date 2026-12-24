"""Pair features for learned lane-to-signal association.

A query is an ego lane plus an intended movement. Each candidate is one detected
(or ground-truth) signal head in the frame. For every (query, candidate) pair we
build a fixed-length feature vector from information that is available at run
time: image geometry, the candidate's position relative to the other signals in
the frame, the classifier's colour/shape/arrow outputs, the intended movement,
and, when map or lane geometry is available, where the ego lane and the
intended connector project into the image. When lane geometry is missing the
lane features are zero and ``has_lane`` is 0, and the scorer is trained on both
cases so it degrades gracefully.

The lane-to-signal topology used as the training label is never a feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mylight.perception.taxonomy import (
    ActiveLamp,
    ArrowDirection,
    BoundingBox,
    SignalColor,
    SignalObservation,
    SignalShape,
)

MOVEMENTS = ("STRAIGHT", "LEFT", "RIGHT", "U_TURN", "UNKNOWN")
COLOR_KEYS = ("RED", "YELLOW", "GREEN", "OFF", "UNKNOWN")
LIT_COLORS = ("RED", "YELLOW", "GREEN")
DIRECTION_KEYS = ("LEFT", "RIGHT", "STRAIGHT", "U_TURN")
CLUSTER_GAP = 0.06  # fraction of image width separating signal clusters


@dataclass
class Candidate:
    """One signal head with its perception outputs."""

    box: BoundingBox
    color: str = "UNKNOWN"
    color_conf: float = 0.0
    shape: str = "UNKNOWN"
    direction: str = "UNKNOWN"
    arrow_prob: float = 0.0
    dir_probs: dict[str, float] = field(default_factory=dict)
    score: float = 1.0
    track_id: int | None = None

    @classmethod
    def from_prediction(cls, box: BoundingBox, pred, score: float = 1.0) -> Candidate:
        color = str(pred.color)
        conf = float(pred.color_probs.get(color, max(pred.color_probs.values())))
        return cls(
            box=box,
            color=color,
            color_conf=conf,
            shape=str(pred.shape),
            direction=str(pred.direction),
            arrow_prob=float(pred.shape_probs.get("ARROW", 0.0)),
            dir_probs={k: float(pred.direction_probs.get(k, 0.0)) for k in DIRECTION_KEYS},
            score=float(score),
        )

    @property
    def readable(self) -> bool:
        return self.color in LIT_COLORS

    def to_observation(self) -> SignalObservation:
        shape = SignalShape(self.shape) if self.shape in SignalShape.__members__ else None
        shape = shape or SignalShape.UNKNOWN
        direction = ArrowDirection.UNKNOWN
        if shape is SignalShape.ARROW and self.direction in ArrowDirection.__members__:
            direction = ArrowDirection(self.direction)
        conf = min(1.0, max(0.0, self.color_conf))
        lamps = [ActiveLamp(SignalColor(self.color), shape, direction, conf)]
        return SignalObservation(box=self.box, lamps=lamps, score=self.score)


@dataclass
class LaneContext:
    """Image x coordinates (pixels) of projected lane geometry, if known."""

    lane_u: float | None = None  # ego lane extended across the intersection
    stop_u: float | None = None  # ego lane end at the stop line
    move_u: float | None = None  # far end of the connector for the intended movement

    @property
    def has_lane(self) -> bool:
        return self.lane_u is not None


def project_to_image(points_ego: np.ndarray, extrinsic: dict, intrinsic: dict) -> np.ndarray:
    """Pinhole projection of ego-frame points; rows behind the camera become NaN."""
    rot = np.asarray(extrinsic["rotation"], dtype=float)
    trans = np.asarray(extrinsic["translation"], dtype=float)
    k = np.asarray(intrinsic["K"], dtype=float)
    cam = (np.atleast_2d(points_ego) - trans) @ rot  # camera-to-ego rotation, inverted
    uv = np.full((len(cam), 2), np.nan)
    front = cam[:, 2] > 0.5
    pix = cam[front] @ k.T
    uv[front] = pix[:, :2] / pix[:, 2:3]
    return uv


def lane_context_from_query(
    query, sensor: dict, movement: str, extension_m: float = 25.0
) -> LaneContext:
    """Project the ego lane and the intended connector into the front camera."""
    if query.stop_point is None or query.lane_direction is None:
        return LaneContext()
    stop = np.asarray(query.stop_point, dtype=float)
    direction = np.asarray(query.lane_direction + [0.0], dtype=float)
    pts = [stop, stop + extension_m * direction]
    end = query.connector_ends.get(movement)
    if end is not None:
        pts.append(np.asarray(end, dtype=float))
    uv = project_to_image(np.stack(pts), sensor["extrinsic"], sensor["intrinsic"])

    def u(row: int) -> float | None:
        return None if row >= len(uv) or np.isnan(uv[row, 0]) else float(uv[row, 0])

    lane_u = u(1)
    return LaneContext(lane_u=lane_u, stop_u=u(0), move_u=u(2) if end is not None else None)


FEATURE_NAMES = (
    "cx",
    "cy",
    "w",
    "h",
    "aspect",
    "log_area",
    "n_signals",
    "x_rank_norm",
    "dx_leftmost",
    "dx_rightmost",
    "dx_center",
    "dx_median",
    "y_rank_norm",
    "w_rel_max",
    "has_lane",
    "dx_lane",
    "abs_dx_lane",
    "lane_rank_norm",
    "nearest_to_lane",
    "has_move",
    "dx_move",
    "abs_dx_move",
    "move_rank_norm",
    "dx_stop",
    *(f"movement_{m}" for m in MOVEMENTS),
    *(f"color_{c}" for c in COLOR_KEYS),
    "color_conf",
    "arrow_prob",
    *(f"dir_{d}" for d in DIRECTION_KEYS),
    "arrow_matches_movement",
    "arrow_conflicts_movement",
    "det_score",
    "same_color_frac",
    "cluster_size",
    "cluster_rank_norm",
    "frame_matching_arrows",
)
N_FEATURES = len(FEATURE_NAMES)


def _rank_norm(values: np.ndarray) -> np.ndarray:
    n = len(values)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order / (n - 1)


def _clusters(cx_norm: np.ndarray) -> np.ndarray:
    order = np.argsort(cx_norm, kind="stable")
    labels = np.zeros(len(cx_norm), dtype=int)
    cur = 0
    for a, b in zip(order[:-1], order[1:], strict=False):
        labels[a] = cur
        if cx_norm[b] - cx_norm[a] > CLUSTER_GAP:
            cur += 1
    if len(order):
        labels[order[-1]] = cur
    return labels


def frame_features(
    cands: list[Candidate],
    movement: str,
    lane: LaneContext | None,
    width: float,
    height: float,
) -> np.ndarray:
    """Feature matrix [n_candidates, N_FEATURES] for one query."""
    n = len(cands)
    out = np.zeros((n, N_FEATURES), dtype=np.float32)
    if n == 0:
        return out
    lane = lane or LaneContext()
    movement = movement if movement in MOVEMENTS else "UNKNOWN"
    cx = np.array([c.box.center_x for c in cands]) / width
    cy = np.array([c.box.center_y for c in cands]) / height
    bw = np.array([max(c.box.width, 1.0) for c in cands])
    bh = np.array([max(c.box.height, 1.0) for c in cands])
    x_rank = _rank_norm(cx)
    y_rank = _rank_norm(cy)
    clusters = _clusters(cx)
    n_clusters = clusters.max() + 1
    colors = [c.color if c.color in COLOR_KEYS else "UNKNOWN" for c in cands]
    wanted_dir = movement if movement in DIRECTION_KEYS else None
    matching = [
        c.shape == "ARROW" and wanted_dir is not None and c.direction == wanted_dir for c in cands
    ]
    lane_dx = None if lane.lane_u is None else cx - lane.lane_u / width
    move_dx = None if lane.move_u is None else cx - lane.move_u / width
    cols = {name: i for i, name in enumerate(FEATURE_NAMES)}
    for i, c in enumerate(cands):
        f = out[i]
        f[cols["cx"]] = cx[i]
        f[cols["cy"]] = cy[i]
        f[cols["w"]] = bw[i] / width * 100
        f[cols["h"]] = bh[i] / height * 100
        f[cols["aspect"]] = bh[i] / bw[i]
        f[cols["log_area"]] = np.log1p(bw[i] * bh[i])
        f[cols["n_signals"]] = n
        f[cols["x_rank_norm"]] = x_rank[i]
        f[cols["dx_leftmost"]] = cx[i] - cx.min()
        f[cols["dx_rightmost"]] = cx.max() - cx[i]
        f[cols["dx_center"]] = cx[i] - 0.5
        f[cols["dx_median"]] = cx[i] - float(np.median(cx))
        f[cols["y_rank_norm"]] = y_rank[i]
        f[cols["w_rel_max"]] = bw[i] / bw.max()
        if lane_dx is not None:
            d = np.clip(lane_dx, -2.0, 2.0)
            f[cols["has_lane"]] = 1.0
            f[cols["dx_lane"]] = d[i]
            f[cols["abs_dx_lane"]] = abs(d[i])
            f[cols["lane_rank_norm"]] = _rank_norm(np.abs(d))[i]
            f[cols["nearest_to_lane"]] = float(np.argmin(np.abs(d)) == i)
            if lane.stop_u is not None:
                f[cols["dx_stop"]] = np.clip(cx[i] - lane.stop_u / width, -2.0, 2.0)
        if move_dx is not None:
            d = np.clip(move_dx, -2.0, 2.0)
            f[cols["has_move"]] = 1.0
            f[cols["dx_move"]] = d[i]
            f[cols["abs_dx_move"]] = abs(d[i])
            f[cols["move_rank_norm"]] = _rank_norm(np.abs(d))[i]
        f[cols[f"movement_{movement}"]] = 1.0
        f[cols[f"color_{colors[i]}"]] = 1.0
        f[cols["color_conf"]] = c.color_conf
        f[cols["arrow_prob"]] = c.arrow_prob
        for d_key in DIRECTION_KEYS:
            f[cols[f"dir_{d_key}"]] = c.dir_probs.get(d_key, 0.0)
        f[cols["arrow_matches_movement"]] = float(matching[i])
        f[cols["arrow_conflicts_movement"]] = float(
            c.shape == "ARROW"
            and c.direction in DIRECTION_KEYS
            and wanted_dir is not None
            and c.direction != wanted_dir
        )
        f[cols["det_score"]] = c.score
        if n > 1:
            same = sum(1 for j in range(n) if j != i and colors[j] == colors[i])
            f[cols["same_color_frac"]] = same / (n - 1)
        f[cols["cluster_size"]] = int((clusters == clusters[i]).sum())
        f[cols["cluster_rank_norm"]] = clusters[i] / (n_clusters - 1) if n_clusters > 1 else 0.5
        f[cols["frame_matching_arrows"]] = sum(matching)
    return out


def drop_lane(lane: LaneContext | None) -> LaneContext:
    """Lane context with every projected coordinate removed (fallback case)."""
    return LaneContext()
