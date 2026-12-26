import json
from pathlib import Path

import pytest

MANIFEST = (
    Path(__file__).resolve().parents[1] / "data/manifests/openlane_v2_subset_a_val_split.json"
)
SPLITS = ("train", "val", "heldout")


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text())


def ids(manifest, split, key):
    return {s[key] for s in manifest["segments"] if s["split"] == split}


def test_every_segment_has_one_valid_split(manifest):
    assert manifest["segments"]
    for seg in manifest["segments"]:
        assert seg["split"] in SPLITS
        assert seg["frames"] == len(seg["timestamps"])


@pytest.mark.parametrize("key", ["segment_id", "av2_log_id", "location_cluster"])
def test_no_overlap_between_splits(manifest, key):
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not ids(manifest, a, key) & ids(manifest, b, key), (key, a, b)


def test_segments_are_unique(manifest):
    segs = [s["segment_id"] for s in manifest["segments"]]
    logs = [s["av2_log_id"] for s in manifest["segments"]]
    assert len(segs) == len(set(segs))
    assert len(logs) == len(set(logs))


def test_all_splits_non_empty(manifest):
    for split in SPLITS:
        assert ids(manifest, split, "segment_id")
