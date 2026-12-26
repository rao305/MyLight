"""Ego-lane queries from OpenLane-V2 lane topology.

For each annotated frame this module finds the lane the ego vehicle is in,
collects the traffic lights linked to that lane (and to its continuation along
the same lane before the intersection) through topology_lste, and infers the
lane's permitted movements from the heading change of its intersection
connectors in topology_lsls.

The result is a query: which signal governs the ego lane, and what colour does
it show. It is only scored when the governing lights have one consistent known
colour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ATTRIBUTE_COLOR = {0: "UNKNOWN", 1: "RED", 2: "GREEN", 3: "YELLOW"}


@dataclass
class EgoQuery:
    ego_lane_id: str
    governing_ids: list[str]
    governing_colors: list[str]
    gt_color: str | None
    movements: list[str]
    movement: str
    other_group_colors: list[str] = field(default_factory=list)
    # Map geometry in the ego frame (metres): the end of the ego lane at the stop line,
    # the lane's unit direction there, and the far end of each intersection connector.
    stop_point: list[float] | None = None
    lane_direction: list[float] | None = None
    connector_ends: dict[str, list[float]] = field(default_factory=dict)


def _point_polyline_distance(p: np.ndarray, cl: np.ndarray) -> float:
    best = float("inf")
    for a, b in zip(cl[:-1], cl[1:], strict=False):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    if len(cl) == 1:
        best = float(np.linalg.norm(p - cl[0]))
    return best


def _heading(cl: np.ndarray) -> float:
    v = cl[-1] - cl[0]
    return float(np.arctan2(v[1], v[0]))


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def build_ego_query(
    annotation: dict,
    max_lane_distance: float = 3.0,
    *,
    legacy_missing_connector_straight: bool = False,
) -> EgoQuery | None:
    """Build a research query; missing connectors do not establish straight-only intent.

    The legacy flag is solely for reproducing historic benchmark manifests.
    """
    tes = annotation["traffic_element"]
    lanes = annotation["lane_segment"]
    topo = np.asarray(annotation["topology_lste"], dtype=float)
    succ = np.asarray(annotation["topology_lsls"], dtype=float)
    tl = [i for i, t in enumerate(tes) if t["category"] == 1]
    if not tl or topo.size == 0:
        return None
    cols = topo[:, tl]

    origin = np.zeros(2)
    best = None
    for i, lane in enumerate(lanes):
        if lane["is_intersection_or_connector"]:
            continue
        cl = np.asarray(lane["centerline"], dtype=float)[:, :2]
        d = _point_polyline_distance(origin, cl)
        if d <= max_lane_distance and (best is None or d < best[0]):
            best = (d, i)
    if best is None:
        return None
    ego = best[1]

    chain = [ego]
    frontier = [ego]
    while frontier:
        k = frontier.pop()
        for q in np.where(succ[k] > 0)[0]:
            if q in chain or lanes[q]["is_intersection_or_connector"]:
                continue
            if cols[q].sum() > 0:
                chain.append(int(q))
                frontier.append(int(q))
    frontier = [ego]
    while frontier:
        k = frontier.pop()
        for p in np.where(succ[:, k] > 0)[0]:
            if p in chain or lanes[p]["is_intersection_or_connector"]:
                continue
            if cols[p].sum() > 0:
                chain.append(int(p))
                frontier.append(int(p))

    linked = sorted({int(j) for k in chain for j in np.where(cols[k] > 0)[0]})
    if not linked:
        return None
    gov_ids = [tes[tl[j]]["id"] for j in linked]
    gov_colors = [ATTRIBUTE_COLOR.get(tes[tl[j]]["attribute"], "UNKNOWN") for j in linked]
    known = {c for c in gov_colors if c != "UNKNOWN"}
    gt = known.pop() if len(known) == 1 else None

    movements: set[str] = set()
    stop_point: list[float] | None = None
    lane_direction: list[float] | None = None
    connector_ends: dict[str, list[float]] = {}
    for k in chain:
        cl_k = np.asarray(lanes[k]["centerline"], dtype=float)
        base = _heading(cl_k[:, :2])
        for q in np.where(succ[k] > 0)[0]:
            if not lanes[q]["is_intersection_or_connector"]:
                continue
            cl_q = np.asarray(lanes[q]["centerline"], dtype=float)
            h = _heading(cl_q[:, :2])
            deg = np.degrees(_wrap(h - base))
            if deg > 30:
                label = "LEFT"
            elif deg < -30:
                label = "RIGHT"
            else:
                label = "STRAIGHT"
            movements.add(label)
            connector_ends.setdefault(label, [float(v) for v in cl_q[-1]])
            if stop_point is None:
                stop_point = [float(v) for v in cl_k[-1]]
                seg = cl_k[-1, :2] - cl_k[max(0, len(cl_k) - 3), :2]
                norm = float(np.linalg.norm(seg))
                if norm > 1e-6:
                    lane_direction = [float(seg[0] / norm), float(seg[1] / norm)]
    ordered = [m for m in ("LEFT", "STRAIGHT", "RIGHT") if m in movements]
    if len(ordered) == 1:
        movement = ordered[0]
    elif not ordered and legacy_missing_connector_straight:
        movement = "STRAIGHT"
    else:
        movement = "UNKNOWN"

    gov_set = set(linked)
    others = set()
    for k in range(len(lanes)):
        s = {int(j) for j in np.where(cols[k] > 0)[0]}
        if s and not s & gov_set:
            for j in s:
                c = ATTRIBUTE_COLOR.get(tes[tl[j]]["attribute"], "UNKNOWN")
                if c != "UNKNOWN":
                    others.add(c)

    return EgoQuery(
        ego_lane_id=str(lanes[ego]["id"]),
        governing_ids=gov_ids,
        governing_colors=gov_colors,
        gt_color=gt,
        movements=ordered,
        movement=movement,
        other_group_colors=sorted(others),
        stop_point=stop_point,
        lane_direction=lane_direction,
        connector_ends=connector_ends,
    )
