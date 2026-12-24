"""Train the ego-lane movement classifier for `--movement auto`.

Features come from `mylight.association.ego_lane.extract_features` on the
front-camera frame plus the signal heads detected by the Phase 2/3 models
(cached by training/build_association_data.py). Labels are the movement the
ego lane permits, taken from OpenLane-V2 lane topology; UNKNOWN means the lane
permits several movements or none is annotated.

The classifier is fitted on the frozen `train` split only. The abstention
confidence threshold is chosen on the frozen `val` split only. The held-out
split is not touched here.

Usage:
    python training/train_ego_lane.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from mylight.association.ego_lane import CLASSES, DEFAULT_ARTIFACT, extract_features

RECORDS = "/workspace/mylight-data/p4/association_records.pkl"


def _one(rec: dict) -> np.ndarray:
    cv2.setNumThreads(1)
    img = cv2.imread(rec["image"])
    signals = [
        {"box": d["box"], "shape": d["pred"]["shape"], "direction": d["pred"]["direction"]}
        for d in rec["det"]
    ]
    feats, _ = extract_features(img, signals)
    return feats


def build_features(records: list[dict], cache: str | None, workers: int) -> np.ndarray:
    if cache and os.path.exists(cache):
        data = np.load(cache)
        if len(data["X"]) == len(records):
            return data["X"]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        x = np.stack(list(ex.map(_one, records, chunksize=16)))
    print(f"features {x.shape} in {time.time() - t0:.1f}s", flush=True)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, X=x)
    return x


def apply_threshold(probs: np.ndarray, classes: np.ndarray, thr: float) -> np.ndarray:
    raw = classes[probs.argmax(1)]
    conf = probs.max(1)
    out = raw.astype(object)
    out[(raw != "UNKNOWN") & (conf < thr)] = "UNKNOWN"
    return out


def tune_threshold(probs: np.ndarray, classes: np.ndarray, y: np.ndarray) -> tuple[float, list]:
    """Pick the threshold on val. Objective: share of val queries whose answered
    movement is correct, minus wrong answers (an abstention counts as neither).
    Ties go to the lower threshold (higher coverage)."""
    table = []
    best = (None, -1e9)
    for thr in np.round(np.arange(0.0, 0.96, 0.05), 2):
        pred = apply_threshold(probs, classes, thr)
        answered = pred != "UNKNOWN"
        correct = int(((pred == y) & answered).sum())
        wrong = int(((pred != y) & answered).sum())
        score = (correct - wrong) / len(y)
        table.append(
            {
                "threshold": float(thr),
                "coverage": round(float(answered.mean()), 4),
                "accuracy_at_coverage": round(correct / max(1, int(answered.sum())), 4),
                "objective": round(score, 4),
            }
        )
        if score > best[1] + 1e-12:
            best = (float(thr), score)
    return best[0], table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--out", default=DEFAULT_ARTIFACT)
    ap.add_argument("--cache", default="/workspace/mylight-data/ego_lane/features.npz")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(args.records, "rb") as f:
        records = pickle.load(f)
    x = build_features(records, args.cache, args.workers)
    y = np.array([r["movement"] for r in records])
    split = np.array([r["split"] for r in records])
    tr, va = split == "train", split == "val"

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=0,
    )
    with threadpool_limits(2):
        model.fit(x[tr], y[tr])
        probs = model.predict_proba(x[va])
    thr, table = tune_threshold(probs, model.classes_, y[va])
    pred = apply_threshold(probs, model.classes_, thr)
    answered = pred != "UNKNOWN"
    known = y[va] != "UNKNOWN"
    summary = {
        "model": "HistGradientBoostingClassifier",
        "params": model.get_params(),
        "features": int(x.shape[1]),
        "uses_detected_signals": True,
        "train_queries": int(tr.sum()),
        "val_queries": int(va.sum()),
        "train_labels": dict(Counter(y[tr].tolist())),
        "val_labels": dict(Counter(y[va].tolist())),
        "min_confidence": thr,
        "val_raw_accuracy": round(float((model.classes_[probs.argmax(1)] == y[va]).mean()), 4),
        "val_coverage": round(float(answered.mean()), 4),
        "val_accuracy_at_coverage": round(
            float(((pred == y[va]) & answered).sum() / max(1, answered.sum())), 4
        ),
        "val_known_abstention_rate": round(float((~answered & known).sum() / known.sum()), 4),
        "threshold_table": table,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "classes": [str(c) for c in model.classes_],
                "min_confidence": thr,
                "feature_dim": int(x.shape[1]),
                "classes_order": list(CLASSES),
            },
            f,
        )
    with open(os.path.join(os.path.dirname(args.out), "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "threshold_table"}, indent=2))
    for row in table:
        print(row)


if __name__ == "__main__":
    main()
