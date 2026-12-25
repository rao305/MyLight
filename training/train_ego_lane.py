"""Train the ego-lane movement classifier for `--movement auto`.

Features come from `mylight.association.ego_lane.extract_features` on the
front-camera frame plus the signal heads detected by the Phase 2/3 models
(cached by training/build_association_data.py). Labels are the movement the
ego lane permits, taken from OpenLane-V2 lane topology; UNKNOWN means the lane
permits several movements or none is annotated.

The classifier is fitted on the frozen `train` split only, with balanced sample
weights. Per-class confidence thresholds are chosen from location-clustered
GroupKFold predictions on that same train split. The clusters are the 150 m
location clusters in the frozen split manifest. The val split is reported only
as a sanity check and is not used to fit or tune. The held-out split is not
touched here.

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
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from mylight.association.ego_lane import CLASSES, DEFAULT_ARTIFACT, extract_features

RECORDS = "/workspace/mylight-data/p4/association_records.pkl"
SPLIT = "data/manifests/openlane_v2_subset_a_val_split.json"
MOVEMENTS = ("LEFT", "STRAIGHT", "RIGHT")


def _one(rec: dict) -> np.ndarray:
    cv2.setNumThreads(1)
    img = cv2.imread(rec["image"])
    signals = [
        {
            "box": d["box"],
            "shape": d["pred"]["shape"],
            "direction": d["pred"]["direction"],
            "color": d["pred"]["color"],
        }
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


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=0,
    )


def decide_batch(
    probs: np.ndarray,
    classes: list[str],
    thresholds: dict[str, float],
    left_override: np.ndarray | None = None,
) -> np.ndarray:
    """Per-class thresholds. A movement is eligible when its probability reaches
    its threshold. Among eligible movements the largest probability / threshold
    wins. If the raw argmax is UNKNOWN, the lane is treated as shared and the
    output stays UNKNOWN unless the left-pocket override fires.
    """
    col = {c: i for i, c in enumerate(classes)}
    raw = np.array(classes)[probs.argmax(1)]
    out = np.array(["UNKNOWN"] * len(probs), dtype=object)
    for i in range(len(probs)):
        if left_override is not None and left_override[i]:
            out[i] = "LEFT"
            continue
        if raw[i] == "UNKNOWN":
            continue
        best, best_score = None, -1.0
        for c in MOVEMENTS:
            if c not in col:
                continue
            p = float(probs[i, col[c]])
            t = float(thresholds.get(c, 0.5))
            if p >= t:
                score = p / max(t, 1e-6)
                if score > best_score:
                    best, best_score = c, score
        if best is not None:
            out[i] = best
    return out


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    scores = []
    for c in ("LEFT", "STRAIGHT", "UNKNOWN"):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(scores))


def class_stats(y: np.ndarray, pred: np.ndarray, c: str) -> dict:
    tp = int(((pred == c) & (y == c)).sum())
    fp = int(((pred == c) & (y != c)).sum())
    fn = int(((pred != c) & (y == c)).sum())
    return {
        "support": int((y == c).sum()),
        "predicted": int((pred == c).sum()),
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else None,
    }


def tune_thresholds(
    probs: np.ndarray, classes: list[str], y: np.ndarray
) -> tuple[dict[str, float], dict]:
    """Choose per-class thresholds on train GroupKFold predictions.

    Objective: macro-F1 over LEFT, STRAIGHT and UNKNOWN. Among settings within
    0.01 of the best macro-F1, prefer the one with higher LEFT recall, then
    higher LEFT precision.
    """
    grid = [round(float(t), 2) for t in np.arange(0.15, 0.86, 0.05)]
    rows = []
    for tl in grid:
        for ts in grid:
            thr = {"LEFT": tl, "STRAIGHT": ts, "RIGHT": 0.5}
            pred = decide_batch(probs, classes, thr)
            left = class_stats(y, pred, "LEFT")
            rows.append(
                {
                    "thresholds": thr,
                    "macro_f1": macro_f1(y, pred),
                    "left_recall": left["recall"] or 0.0,
                    "left_precision": left["precision"] or 0.0,
                }
            )
    best_f1 = max(r["macro_f1"] for r in rows)
    close = [r for r in rows if r["macro_f1"] >= best_f1 - 0.01]
    close.sort(key=lambda r: (r["left_recall"], r["left_precision"], r["macro_f1"]), reverse=True)
    chosen = close[0]
    return chosen["thresholds"], {
        "best_macro_f1": round(best_f1, 4),
        "chosen_macro_f1": round(chosen["macro_f1"], 4),
        "chosen_left_recall": round(chosen["left_recall"], 4),
        "chosen_left_precision": round(chosen["left_precision"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--split", default=SPLIT)
    ap.add_argument("--out", default=DEFAULT_ARTIFACT)
    ap.add_argument("--cache", default="/workspace/mylight-data/ego_lane/features_v2.npz")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    with open(args.records, "rb") as f:
        records = pickle.load(f)
    x = build_features(records, args.cache, args.workers)
    y = np.array([r["movement"] for r in records])
    split = np.array([r["split"] for r in records])
    manifest = json.load(open(args.split))
    seg2c = {str(s["segment_id"]): s["location_cluster"] for s in manifest["segments"]}
    groups = np.array([seg2c[r["segment_id"]] for r in records])

    tr, va = split == "train", split == "val"
    xt, yt, gt = x[tr], y[tr], groups[tr]

    classes = sorted(set(yt.tolist()))
    oof = np.zeros((len(yt), len(classes)), dtype=np.float64)
    for a, b in GroupKFold(5).split(xt, yt, gt):
        model = make_model()
        with threadpool_limits(2):
            model.fit(xt[a], yt[a], sample_weight=compute_sample_weight("balanced", yt[a]))
            p = model.predict_proba(xt[b])
        for j, c in enumerate(model.classes_):
            oof[b, classes.index(str(c))] = p[:, j]
    thresholds, tune_info = tune_thresholds(oof, classes, yt)
    oof_pred = decide_batch(oof, classes, thresholds)

    model = make_model()
    with threadpool_limits(2):
        model.fit(xt, yt, sample_weight=compute_sample_weight("balanced", yt))
        val_probs_raw = model.predict_proba(x[va])
    val_classes = [str(c) for c in model.classes_]
    val_pred = decide_batch(val_probs_raw, val_classes, thresholds)

    cm_labels = list(CLASSES)
    cv_cm = [
        [int(((yt == a) & (oof_pred == b)).sum()) for b in cm_labels] for a in cm_labels
    ]
    summary = {
        "model": "HistGradientBoostingClassifier",
        "class_weight": "balanced sample weights",
        "features": int(x.shape[1]),
        "uses_detected_signals": True,
        "train_queries": int(tr.sum()),
        "val_queries": int(va.sum()),
        "train_labels": dict(Counter(yt.tolist())),
        "val_labels": dict(Counter(y[va].tolist())),
        "train_location_clusters": int(len(set(gt.tolist()))),
        "cv": "GroupKFold(5) grouped by 150 m location cluster, train split only",
        "class_thresholds": thresholds,
        "threshold_selection": tune_info,
        "cv_macro_f1": round(macro_f1(yt, oof_pred), 4),
        "cv_accuracy": round(float((oof_pred == yt).mean()), 4),
        "cv_per_class": {c: class_stats(yt, oof_pred, c) for c in cm_labels},
        "cv_confusion_matrix": {
            "labels_rows_true_cols_pred": cm_labels,
            "matrix": cv_cm,
        },
        "val_note": "val has no LEFT-only ego lanes; reported as a sanity check only",
        "val_accuracy": round(float((val_pred == y[va]).mean()), 4),
        "val_per_class": {c: class_stats(y[va], val_pred, c) for c in cm_labels},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "classes": [str(c) for c in model.classes_],
                "min_confidence": float(thresholds["STRAIGHT"]),
                "class_thresholds": thresholds,
                "feature_dim": int(x.shape[1]),
                "classes_order": list(CLASSES),
            },
            f,
        )
    with open(os.path.join(os.path.dirname(args.out), "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
