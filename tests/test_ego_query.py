import numpy as np

from mylight.association.ego_query import build_ego_query


def lane(lid, start, end, connector=False):
    pts = np.linspace(np.array(start, float), np.array(end, float), 5)
    return {
        "id": lid,
        "centerline": [[p[0], p[1], 0.0] for p in pts],
        "is_intersection_or_connector": connector,
    }


def light(tid, attr, x):
    return {"id": tid, "category": 1, "attribute": attr, "points": [[x, 100.0], [x + 20, 150.0]]}


def annotation(lanes, lights, links, succ):
    n, k = len(lanes), len(lights)
    topo = np.zeros((n, k))
    for i, j in links:
        topo[i, j] = 1
    topo_ll = np.zeros((n, n))
    for i, j in succ:
        topo_ll[i, j] = 1
    return {
        "lane_segment": lanes,
        "traffic_element": lights,
        "topology_lste": topo.tolist(),
        "topology_lsls": topo_ll.tolist(),
    }


def test_left_turn_lane_with_red_arrow_and_green_through_lanes():
    lanes = [
        lane("ego", (-20, 0), (5, 0)),
        lane("left_conn", (5, 0), (30, 20), connector=True),
        lane("through", (-20, -4), (5, -4)),
    ]
    lights = [light("arrow", 1, 300), light("through_a", 2, 500), light("through_b", 2, 560)]
    ann = annotation(lanes, lights, links=[(0, 0), (2, 1), (2, 2)], succ=[(0, 1)])
    q = build_ego_query(ann)
    assert q is not None
    assert q.governing_ids == ["arrow"]
    assert q.gt_color == "RED"
    assert q.movement == "LEFT"
    assert q.other_group_colors == ["GREEN"]


def test_shared_lane_reports_unknown_movement():
    lanes = [
        lane("ego", (-20, 0), (5, 0)),
        lane("straight_conn", (5, 0), (30, 0), connector=True),
        lane("left_conn", (5, 0), (30, 20), connector=True),
    ]
    ann = annotation(lanes, [light("a", 2, 500)], links=[(0, 0)], succ=[(0, 1), (0, 2)])
    q = build_ego_query(ann)
    assert q.movement == "UNKNOWN"
    assert q.movements == ["LEFT", "STRAIGHT"]


def test_no_query_without_linked_ego_lane():
    lanes = [lane("ego", (-20, 0), (5, 0))]
    ann = annotation(lanes, [light("a", 2, 500)], links=[], succ=[])
    assert build_ego_query(ann) is None


def test_conflicting_governing_colours_are_not_scored():
    lanes = [lane("ego", (-20, 0), (5, 0))]
    lights = [light("a", 1, 400), light("b", 2, 500)]
    ann = annotation(lanes, lights, links=[(0, 0), (0, 1)], succ=[])
    q = build_ego_query(ann)
    assert q.gt_color is None


def test_missing_connector_is_not_evidence_of_straight_only():
    lanes = [lane("ego", (-20, 0), (5, 0))]
    ann = annotation(lanes, [light("a", 2, 500)], links=[(0, 0)], succ=[])
    q = build_ego_query(ann)
    assert q is not None and q.movement == "UNKNOWN"
    legacy = build_ego_query(ann, legacy_missing_connector_straight=True)
    assert legacy is not None and legacy.movement == "STRAIGHT"
