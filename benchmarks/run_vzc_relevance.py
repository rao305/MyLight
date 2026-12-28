"""Offline oracle-box relevance benchmark, using authorized VZC COCO annotations.

No image inference, movement classification, or road-use claim. Original test
split is reserved; candidate selection uses a deterministic development split of
official train only. User must acquire the gated dataset under its terms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from mylight.association.evaluate import record_features, run_baseline, run_learned, score_records
from mylight.association.learned import DecisionThresholds, HGBPairScorer

COLORS = ("UNKNOWN", "GREEN", "YELLOW", "RED")


def load_records(path):
    data = json.loads(Path(path).read_text())
    images = {entry["id"]: entry for entry in data["images"]}
    assert len(images) == len(data["images"]), "Duplicate image ID"
    grouped = defaultdict(list)
    seen = set()
    for ann in data["annotations"]:
        assert ann["id"] not in seen, "Duplicate annotation ID"
        seen.add(ann["id"])
        assert ann["image_id"] in images, "Unknown image ID"
        category = int(ann["category_id"])
        assert 0 <= category <= 7, "Unexpected relevance/color class"
        x, y, w, h = map(float, ann["bbox"])
        assert w > 0 and h > 0, "Invalid box"
        grouped[ann["image_id"]].append({
            "id": str(ann["id"]), "box": [x, y, x + w, y + h],
            "label": int(category >= 4), "gt_color": COLORS[category % 4],
        })
    rows = []
    for i, meta in images.items():
        gt = grouped[i]
        relevant = {g["gt_color"] for g in gt if g["label"]}
        known = relevant & set(COLORS[1:])
        # Do not guess when relevant signals disagree or are wholly unknown.
        gt_color = next(iter(known)) if len(known) == 1 else "UNKNOWN"
        rows.append({
            "segment_id": str(meta["file_name"]), "image_id": i,
            "group": str(meta.get("intersection_id", meta.get("location_id", meta["file_name"]))),
            "width": meta["width"], "height": meta["height"],
            "movement": "UNKNOWN", "lane": {"UNKNOWN": {}}, "gt": gt,
            "gt_color": gt_color,
            "other_group_colors": sorted({g["gt_color"] for g in gt if not g["label"]}),
        })
    return rows


def split_train(rows):
    # If no intersection ID is distributed, the split is image-disjoint, not
    # independently verified location-disjoint. Report this limitation.
    def fold(row):
        key = hashlib.sha256(row["group"].encode()).hexdigest()
        return int(key[:8], 16) % 5 == 0
    return [r for r in rows if not fold(r)], [r for r in rows if fold(r)]


def fit(rows):
    xs, ys, weights = [], [], []
    for r in rows:
        _, x, y = record_features(r, "oracle_gt", False)
        if len(y):
            xs.append(x)
            ys.append(y)
            known = {g["gt_color"] for g in r["gt"]} - {"UNKNOWN"}
            weights.append(np.full(len(y), 2.0 if len(known) > 1 else 1.0))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=.05, max_leaf_nodes=15,
        l2_regularization=2., random_state=0, early_stopping=False,
    ).fit(x, y, sample_weight=w)
    return HGBPairScorer(model)


def evaluate(rows, model, th):
    return run_learned(score_records(rows, "oracle_gt", model, use_lane=False), th)


def summary(rows):
    return {"images": len(rows), "groups_reported": len({r["group"] for r in rows}),
            "signals": sum(len(r["gt"]) for r in rows),
            "relevant": sum(g["label"] for r in rows for g in r["gt"]),
            "scoreable_color_counts": dict(Counter(r["gt_color"] for r in rows))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    all_train = load_records(args.train)
    train, val = split_train(all_train)
    test = load_records(args.test)
    assert not ({r["segment_id"] for r in all_train} & {r["segment_id"] for r in test})
    assert not ({r["group"] for r in train} & {r["group"] for r in val})
    cfg = json.loads((args.artifacts / "association_config.json").read_text())
    th = DecisionThresholds(**cfg["thresholds_by_scorer"]["hgb"])
    baseline = HGBPairScorer.load(str(args.artifacts / "hgb.pkl"))
    candidate = fit(train)
    old_val = evaluate(val, baseline, th)
    new_val = evaluate(val, candidate, th)
    # Pair AP is the primary metric; retain original query thresholds. No test
    # score is used for selection. Wrong-green counts and coverage are reported.
    eligible = (new_val["pair"]["average_precision"] > old_val["pair"]["average_precision"]
                and new_val["query"]["wrong_lane_green_events"]
                    <= old_val["query"]["wrong_lane_green_events"])
    result = {
        "scope": "offline oracle boxes/colors; no lane geometry or movement input",
        "sources": "VZC-TLD CC BY-NC 4.0; DOI 10.1109/TITS.2025.3626165",
        "split": {"train": summary(train), "development": summary(val), "test": summary(test)},
        "development": {"original": old_val, "candidate": new_val},
        "development_gate_passed": eligible,
        "test": {"any_green": run_baseline(test, "oracle_gt", "A"),
                 "original": evaluate(test, baseline, th)},
    }
    if eligible:
        result["test"]["candidate"] = evaluate(test, candidate, th)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Training/dev/test:", result["split"], "development gate:", eligible)


if __name__ == "__main__":
    main()
