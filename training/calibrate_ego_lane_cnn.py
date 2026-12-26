"""Pick the ego-lane CNN configuration and calibrate it on location-clustered CV.

Inputs are the out-of-fold logits written by training/train_ego_lane_cnn.py
(--mode cv). Nothing here touches the frozen held-out split or the expanded
evaluation slice. For each configuration:

1. fit one temperature on all out-of-fold logits (NLL),
2. try causal smoothing windows (1, 3, 5 frames at the 2 Hz OpenLane-V2 rate),
3. grid-search per-class thresholds for LEFT, STRAIGHT and RIGHT maximising the
   mean F1 over LEFT, STRAIGHT, RIGHT and UNKNOWN (abstention counts as UNKNOWN).

The configuration with the best objective wins.

Usage:
    python training/calibrate_ego_lane_cnn.py runs/a runs/b --out summary.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

from mylight.association.ego_lane_model import (
    CNN_CLASSES,
    causal_smooth,
    decide_movement,
    expected_calibration_error,
    fit_temperature,
    softmax,
)

MOVES = ("LEFT", "STRAIGHT", "RIGHT")


def class_stats(y, pred, conf=None) -> dict:
    out = {}
    for c in CNN_CLASSES:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        row = {
            "support": int((y == c).sum()),
            "tp": tp,
            "predicted": int((pred == c).sum()),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else None,
        }
        if conf is not None:
            m = (pred == c) & (y == c)
            row["mean_conf_true_pred"] = round(float(conf[m].mean()), 4) if m.any() else None
            row["median_conf_true_pred"] = round(float(np.median(conf[m])), 4) if m.any() else None
        out[c] = row
    return out


def objective(y, pred) -> float:
    s = class_stats(y, pred)
    return float(np.mean([s[c]["f1"] or 0.0 for c in CNN_CLASSES]))


def tune(probs, y):
    grid = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]
    best = (-1.0, None)
    for tl, ts, tr in itertools.product(grid, grid, grid):
        thr = {"LEFT": tl, "STRAIGHT": ts, "RIGHT": tr}
        score = objective(y, decide_movement(probs, thr))
        # ties: prefer higher thresholds (more confident answers)
        key = (round(score, 4), tl + tr + ts)
        if key > (round(best[0], 4), sum(best[1].values()) if best[1] else -1):
            best = (score, thr)
    return best[1], best[0]


def analyse(run: str) -> dict:
    d = np.load(os.path.join(run, "oof.npz"))
    logits, yi, seg = d["logits"], d["y"], d["segment"]
    y = np.array([CNN_CLASSES[i] for i in yi])
    raw = softmax(logits, 1.0)
    t = fit_temperature(logits, yi)
    res = {
        "run": os.path.basename(run.rstrip("/")),
        "frames": len(y),
        "temperature": round(t, 4),
        "ece_uncalibrated": round(expected_calibration_error(raw, yi), 4),
        "argmax_accuracy": round(float((raw.argmax(1) == yi).mean()), 4),
        "windows": {},
    }
    best = None
    for w in (1, 3, 5):
        probs = causal_smooth(softmax(logits, t), seg, w)
        thr, score = tune(probs, y)
        pred = decide_movement(probs, thr)
        conf = probs.max(1)
        r = {
            "objective_mean_f1": round(score, 4),
            "ece_calibrated": round(expected_calibration_error(probs, yi), 4),
            "class_thresholds": thr,
            "per_class": class_stats(y, pred, conf),
            "confusion": [
                [int(((y == a) & (pred == b)).sum()) for b in CNN_CLASSES] for a in CNN_CLASSES
            ],
        }
        res["windows"][str(w)] = r
        if best is None or score > best[1]:
            best = (w, score)
    res["best_window"] = best[0]
    res["best_objective"] = round(best[1], 4)
    res["single_frame_objective"] = res["windows"]["1"]["objective_mean_f1"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="training/artifacts/ego_lane/cnn_cv_summary.json")
    args = ap.parse_args()
    results = [analyse(r) for r in args.runs]
    for r in results:
        w1 = r["windows"]["1"]["per_class"]
        wb = r["windows"][str(r["best_window"])]["per_class"]
        print(
            r["run"],
            "T",
            r["temperature"],
            "obj1",
            r["single_frame_objective"],
            "best w",
            r["best_window"],
            r["best_objective"],
            "| w1 L/R/S rec",
            [w1[c]["recall"] for c in MOVES],
            "prec",
            [w1[c]["precision"] for c in MOVES],
            "| best L/R/S rec",
            [wb[c]["recall"] for c in MOVES],
            "prec",
            [wb[c]["precision"] for c in MOVES],
        )
    chosen = max(results, key=lambda r: r["single_frame_objective"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"chosen": chosen["run"], "configs": results}, open(args.out, "w"), indent=2)
    print("chosen", chosen["run"])


if __name__ == "__main__":
    main()
