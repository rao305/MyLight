from training.prepare_bdd_detection import pick


def record(ident, split="train", duplicate=False):
    return {
        "image_id": ident,
        "split": split,
        "width": 1280,
        "height": 720,
        "scene": "city street",
        "timeofday": "daytime",
        "ann_categories": ["traffic light", "car"],
        "ann_bboxes": [[10, 10, 20, 30], [50, 50, 100, 100]],
        "is_duplicate": duplicate,
    }


def test_pick_excludes_previously_inspected_and_duplicates():
    rows = [record("old-a"), record("new-a"), record("duplicate-a", duplicate=True)]
    result = pick(rows, {"old-a"}, 305, {"train": 100, "dev": 100, "heldout": 100})
    assert [r["image_id"] for r in result] == ["new-a"]
    assert result[0]["boxes"] == [[10.0, 10.0, 20.0, 30.0]]


def test_validation_prefix_stays_in_one_partition():
    rows = [record("same-a", "val"), record("same-b", "val")]
    result = pick(rows, set(), 305, {"train": 100, "dev": 100, "heldout": 100})
    assert len(result) == 2
    assert len({r["group"] for r in result}) == 1
    assert result[0]["group"] != "train"
