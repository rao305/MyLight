import cv2
import numpy as np
import pytest
from training.prepare_ego_lane_cnn import write_pack_image

from mylight.association.ego_lane_data import audit_rows, validate_folds


def row(segment, timestamp, movement, cluster):
    return {
        "file": f"{segment}_{timestamp}.jpg",
        "segment_id": segment,
        "timestamp": timestamp,
        "movement": movement,
        "cluster": cluster,
    }


def test_audit_counts_location_support_not_just_frames():
    rows = [
        row("a", 1, "LEFT", "one"),
        row("a", 2, "LEFT", "one"),
        row("b", 1, "LEFT", "one"),
        row("c", 1, "RIGHT", "two"),
    ]
    result = audit_rows(rows)
    assert result["LEFT"] == {"frames": 3, "segments": 2, "location_clusters": 1}
    assert result["RIGHT"]["location_clusters"] == 1
    assert result["STRAIGHT"]["frames"] == 0


def test_duplicate_or_inconsistent_location_is_rejected():
    r = row("a", 1, "LEFT", "one")
    with pytest.raises(ValueError, match="duplicate"):
        audit_rows([r, dict(r)])
    with pytest.raises(ValueError, match="multiple location"):
        audit_rows([r, row("a", 2, "LEFT", "two")])


def test_folds_require_distinct_locations_and_training_class_support():
    classes = ("LEFT", "RIGHT", "STRAIGHT", "UNKNOWN")
    rows = [row(f"s{g}{i}", 1, c, str(g)) for g in range(2) for i, c in enumerate(classes)]
    validate_folds(rows, [0] * 4 + [1] * 4, 2)
    with pytest.raises(ValueError, match="invalid location"):
        validate_folds(rows, [0, 1, 0, 0] + [1] * 4, 2)
    with pytest.raises(ValueError, match="missing classes"):
        validate_folds(rows[:-1], [0] * 4 + [1] * 3, 2)


def test_rebuild_overwrites_old_pixels_and_resolution(tmp_path):
    source = tmp_path / "source.png"
    output = tmp_path / "00000.jpg"
    cv2.imwrite(str(source), np.full((20, 20, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(output), np.zeros((8, 8, 3), dtype=np.uint8))
    assert write_pack_image({"image": str(source)}, str(output), (16, 12)) == str(output)
    fresh = cv2.imread(str(output))
    assert fresh.shape == (12, 16, 3)
    assert fresh.mean() > 190


def test_pack_rebuild_fails_when_original_image_missing(tmp_path):
    with pytest.raises(ValueError, match="unreadable source image"):
        write_pack_image(
            {"image": str(tmp_path / "missing.png")}, str(tmp_path / "out.jpg"), (16, 12)
        )
