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


def build_ego_query(annotation: dict, max_lane_distance: float = 3.0) -> EgoQuery | None:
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
    for k in chain:
        base = _heading(np.asarray(lanes[k]["centerline"], dtype=float)[:, :2])
        for q in np.where(succ[k] > 0)[0]:
            if not lanes[q]["is_intersection_or_connector"]:
                continue
            h = _heading(np.asarray(lanes[q]["centerline"], dtype=float)[:, :2])
            deg = np.degrees(_wrap(h - base))
            if deg > 30:
                movements.add("LEFT")
            elif deg < -30:
                movements.add("RIGHT")
            else:
                movements.add("STRAIGHT")
    ordered = [m for m in ("LEFT", "STRAIGHT", "RIGHT") if m in movements]
    if len(ordered) == 1:
        movement = ordered[0]
    elif not ordered:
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
    )
