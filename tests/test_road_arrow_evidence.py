from mylight.perception.road_arrow import MarkingEvidence, classify_ownership, resolve_evidence

BOUNDS = {
    "normalised": True,
    "left": [[0.3, 0.6], [0.3, 0.7], [0.3, 0.8], [0.3, 0.9]],
    "right": [[0.7, 0.6], [0.7, 0.7], [0.7, 0.8], [0.7, 0.9]],
}


def test_requires_both_boundaries_and_visible_span():
    box = (400, 650, 600, 800)
    assert classify_ownership(box, (1000, 1000), BOUNDS) == "OWNED_EVIDENCE"
    assert (
        classify_ownership(box, (1000, 1000), {"normalised": True, "left": BOUNDS["left"]})
        == "UNKNOWN"
    )
    assert classify_ownership((400, 500, 600, 800), (1000, 1000), BOUNDS) == "UNKNOWN"


def test_adjacent_and_boundary_overlap_never_owned():
    assert classify_ownership((50, 650, 200, 770), (1000, 1000), BOUNDS) == "ADJACENT"
    assert classify_ownership((250, 650, 400, 770), (1000, 1000), BOUNDS) == "UNKNOWN"


def test_conflicts_combined_and_weak_evidence_abstain():
    a = MarkingEvidence((400, 650, 600, 800), "left_arrow", 0.9, 0.4)
    b = MarkingEvidence((400, 650, 600, 800), "right_arrow", 0.9, 0.4)
    c = MarkingEvidence((400, 650, 600, 800), "straight_left_arrow", 0.9, 0.4)
    kw = {"det_threshold": 0.5, "margin_threshold": 0.2}
    assert resolve_evidence([a], (1000, 1000), BOUNDS, **kw) == {
        "observed_marking": "left_arrow",
        "go": False,
    }
    assert resolve_evidence([a, b], (1000, 1000), BOUNDS, **kw)["observed_marking"] == "UNKNOWN"
    assert resolve_evidence([c], (1000, 1000), BOUNDS, **kw)["observed_marking"] == "UNKNOWN"
    assert resolve_evidence([a], (1000, 1000), None, **kw)["observed_marking"] == "UNKNOWN"
