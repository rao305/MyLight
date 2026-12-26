import pytest
from training.audit_intersection_pilot import audit


def row(i, movement=None, split=None, cluster=None):
    return {
        "id": str(i),
        "image_sha256": f"hash{i}",
        "status": "NEEDS_REVIEW",
        "verified_movement": movement,
        "split": split,
        "location_cluster": cluster,
        "evidence": "Visible lane-use sign" if movement else None,
        "reviewer_verified": bool(movement),
    }


def test_unverified_rows_do_not_count():
    result = audit([row(1), row(2)])
    assert result["verified_labels"] == 0
    assert not result["training_ready"]


def test_no_split_for_unverified():
    with pytest.raises(ValueError, match="Unverified"):
        audit([row(1, split="train")])


def test_location_leakage():
    with pytest.raises(ValueError, match="leaks"):
        audit([row(1, "LEFT", "train", "a"), row(2, "RIGHT", "heldout", "a")])


def test_counts_distinct_locations():
    result = audit([row(1, "LEFT", "train", "a"), row(2, "LEFT", "train", "a")])
    assert result["eligible_by_split_movement"]["train/LEFT"] == {
        "frames": 2,
        "locations": 1,
    }
    assert not result["training_ready"]


def test_duplicate_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        audit([row(1), row(1)])


def test_selector_does_not_claim_movement():
    from training.select_bdd_intersections import select

    detections = {
        "detections": [
            {
                "label": "traffic light",
                "trafficLightColor": c,
                "bounding_box": [0.1, 0.1, 0.02, 0.05],
            }
            for c in ("R", "G")
        ]
    }
    samples = [
        {
            "filepath": "data/x.jpg",
            "scene": {"label": "city street"},
            "timeofday": {"label": "daytime"},
            "detections": detections,
        }
    ]
    selected = select(samples)
    assert selected["eligible"] == 1
    assert selected["selected"][0]["status"] == "unreviewed"
    assert "verified_movement" not in selected["selected"][0]
