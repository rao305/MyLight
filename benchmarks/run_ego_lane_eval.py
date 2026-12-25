r"""Held-out evaluation of automatic ego-lane and movement inference.

Runs the ego-lane estimator once on the frozen 30-log held-out split of
OpenLane-V2 subset A and reports:

* ego-lane movement accuracy at coverage, coverage and abstention (known vs
  ambiguous/shared queries), per-class precision/recall/F1, confusion matrix,
  and single-frame CPU latency,
* end-to-end association (Phase 2 detections + Phase 3 classifier, cached in
  the Phase 4 records) with the inferred movement (\`--movement auto\`) against
  the explicit movement from lane topology, Baseline A and Baseline B.

Usage:
    python benchmarks/run_ego_lane_eval.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import Counter

import cv2
import numpy as np

from mylight.association.ego_lane import CLASSES, EgoLaneEstimator
from mylight.association.evaluate import run_baseline, run_learned, score_records
from mylight.association.learned import load_association

SCORED = ("RED", "YELLOW", "GREEN")


def ratio(n: int, d: int) -> dict:
    return {"num": int(n), "den": int(d), "value": round(n / d, 4) if d else None}


def compact(res: dict) -> dict:
    q = res["query"]
    return {
        "coverage": q["coverage"],
        "accuracy_at_coverage": q["accuracy_at_coverage"],
        "correct_over_all_queries": q["correct_over_all_queries"],
        "wrong_lane_green_events": q["wrong_lane_green_events"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/workspace/mylight-data/p4/association_records.pkl")
    ap.add_argument("--artifacts", default="training/artifacts/association")
    ap.add_argument("--out", default="benchmarks/results/ego_lane_eval.json")
    ap.add_argument("--extra-records", default="/workspace/mylight-data/ego_lane/extra_records.pkl")
    args = ap.parse_args()

    with open(args.records, "rb") as f:
        records = pickle.load(f)
    held = [r for r in records if r["split"] == "heldout"]
    est = EgoLaneEstimator.load(smooth_window=1)

    estimates, lat = [], []
    for r in held:
        img = cv2.imread(r["image"])
        signals = [
            {
                "box": d["box"],
                "shape": d["pred"]["shape"],
                "direction": d["pred"]["direction"],
                "color": d["pred"]["color"],
            }
            for d in r["det"]
        ]
        t0 = time.perf_counter()
        e = est.estimate(img, signals, smooth=False)
        lat.append((time.perf_counter() - t0) * 1e3)
        estimates.append(e)

    scored_idx = [i for i, r in enumerate(held) if r["gt_color"] in SCORED]
    y = np.array([held[i]["movement"] for i in scored_idx])
    pred = np.array([estimates[i].predicted_movement for i in scored_idx])
    raw = np.array([estimates[i].raw_movement for i in scored_idx])
    reasons = Counter(
        estimates[i].abstention_reason for i in scored_idx if estimates[i].abstention_reason
    )
    answered = pred != "UNKNOWN"
    known = y != "UNKNOWN"
    ambiguous = ~known

    per_class = {}
    for c in CLASSES:
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = (
            2 * p * rc / (p + rc)
            if p and rc
            else (0.0 if p is not None and rc is not None else None)
        )
        per_class[c] = {
            "support": int((y == c).sum()),
            "predicted": int((pred == c).sum()),
            "precision": None if p is None else round(p, 4),
            "recall": None if rc is None else round(rc, 4),
            "f1": None if f1 is None else round(f1, 4),
        }
    labels = list(CLASSES)
    cm = [[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels]
    cm_raw = [[int(((y == a) & (raw == b)).sum()) for b in labels] for a in labels]

    ego = {
        "scored_queries": len(scored_idx),
        "heldout_records": len(held),
        "heldout_logs": len({r["log_id"] for r in held}),
        "labels": dict(Counter(y.tolist())),
        "source": estimates[0].source if estimates else None,
        "min_confidence": est.min_confidence,
        "class_thresholds": est.class_thresholds,
        "coverage": ratio(int(answered.sum()), len(y)),
        "abstention_rate": ratio(int((~answered).sum()), len(y)),
        "accuracy_at_coverage": ratio(int(((pred == y) & answered).sum()), int(answered.sum())),
        "accuracy_over_all_queries_abstention_counts_wrong": ratio(int((pred == y).sum()), len(y)),
        "known_movement_queries": int(known.sum()),
        "known_movement_coverage": ratio(int((answered & known).sum()), int(known.sum())),
        "known_movement_abstention_rate": ratio(int((~answered & known).sum()), int(known.sum())),
        "known_movement_accuracy_at_coverage": ratio(
            int(((pred == y) & answered & known).sum()), int((answered & known).sum())
        ),
        "known_movement_correct_over_known": ratio(
            int(((pred == y) & known).sum()), int(known.sum())
        ),
        "ambiguous_or_shared_queries": int(ambiguous.sum()),
        "ambiguous_abstention_rate": ratio(
            int((~answered & ambiguous).sum()), int(ambiguous.sum())
        ),
        "ambiguous_answered_with_a_movement": ratio(
            int((answered & ambiguous).sum()), int(ambiguous.sum())
        ),
        "raw_argmax_accuracy_without_abstention": ratio(int((raw == y).sum()), len(y)),
        "abstention_reasons": dict(reasons),
        "per_class": per_class,
        "confusion_matrix": {"labels_rows_true_cols_pred": labels, "matrix": cm},
        "confusion_matrix_raw_argmax": {"labels_rows_true_cols_pred": labels, "matrix": cm_raw},
        "cpu_latency_ms": {
            "p50": round(float(np.percentile(lat, 50)), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
            "mean": round(float(np.mean(lat)), 2),
            "note": "single frame, feature extraction + classifier, this x86-64 CPU",
        },
    }

    # End-to-end association with the inferred movement.
    auto_records = []
    for r, e in zip(held, estimates, strict=True):
        rr = dict(r)
        rr["movement"] = e.predicted_movement
        auto_records.append(rr)
    model = load_association(args.artifacts)
    assoc = {
        "A_generic_any_green_explicit_movement": compact(run_baseline(held, "end_to_end", "A")),
        "B_nearest_plausible_explicit_movement": compact(run_baseline(held, "end_to_end", "B")),
        "B_nearest_plausible_auto_movement": compact(run_baseline(auto_records, "end_to_end", "B")),
        "C_mylight_explicit_movement": compact(
            run_learned(score_records(held, "end_to_end", model.scorer), model.thresholds)
        ),
        "C_mylight_auto_movement": compact(
            run_learned(score_records(auto_records, "end_to_end", model.scorer), model.thresholds)
        ),
    }
    # Baseline A ignores the movement, so its auto result equals the explicit one.
    assoc["A_generic_any_green_auto_movement"] = assoc["A_generic_any_green_explicit_movement"]

    expanded = None
    if args.extra_records and __import__("os").path.exists(args.extra_records):
        with open(args.extra_records, "rb") as f:
            extra = pickle.load(f)
        ex = [r for r in extra if r["split"] == "extra_eval"]
        ex_est = []
        for r in ex:
            img = cv2.imread(r["image"])
            signals = [
                {
                    "box": d["box"],
                    "shape": d["pred"]["shape"],
                    "direction": d["pred"]["direction"],
                    "color": d["pred"]["color"],
                }
                for d in r["det"]
            ]
            ex_est.append(est.estimate(img, signals, smooth=False))
        ex_scored = [i for i, r in enumerate(ex) if r["gt_color"] in SCORED]
        ey = np.array([ex[i]["movement"] for i in ex_scored])
        ep = np.array([ex_est[i].predicted_movement for i in ex_scored])
        e_answered = ep != "UNKNOWN"
        e_known = ey != "UNKNOWN"
        e_per = {}
        for c in CLASSES:
            tp = int(((ep == c) & (ey == c)).sum())
            fp = int(((ep == c) & (ey != c)).sum())
            fn = int(((ep != c) & (ey == c)).sum())
            e_per[c] = {
                "support": int((ey == c).sum()),
                "predicted": int((ep == c).sum()),
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            }
        e_labels = list(CLASSES)
        expanded = {
            "note": "extra location-disjoint subset_A eval slice",
            "segments": sorted({ex[i]["segment_id"] for i in ex_scored}),
            "scored_queries": len(ex_scored),
            "labels": dict(Counter(ey.tolist())),
            "coverage": ratio(int(e_answered.sum()), len(ey)),
            "accuracy_at_coverage": ratio(
                int(((ep == ey) & e_answered).sum()), int(e_answered.sum())
            ),
            "accuracy_over_all_queries_abstention_counts_wrong": ratio(
                int((ep == ey).sum()), len(ey)
            ),
            "known_movement_abstention_rate": ratio(
                int((~e_answered & e_known).sum()), int(e_known.sum())
            ),
            "ambiguous_abstention_rate": ratio(
                int((~e_answered & ~e_known).sum()), int((~e_known).sum())
            ),
            "per_class": e_per,
            "confusion_matrix": {
                "labels_rows_true_cols_pred": e_labels,
                "matrix": [
                    [int(((ey == a) & (ep == b)).sum()) for b in e_labels] for a in e_labels
                ],
            },
        }
        auto_ex = []
        for r, e in zip(ex, ex_est, strict=True):
            rr = dict(r)
            rr["movement"] = e.predicted_movement
            auto_ex.append(rr)
        expanded["association_end_to_end_no_map_lane"] = {
            "C_mylight_explicit_movement": compact(
                run_learned(
                    score_records(ex, "end_to_end", model.scorer, use_lane=False), model.thresholds
                )
            ),
            "C_mylight_auto_movement": compact(
                run_learned(
                    score_records(auto_ex, "end_to_end", model.scorer, use_lane=False),
                    model.thresholds,
                )
            ),
        }

    from mylight.association.safety import turn_safety

    edge = {
        "u_turn_labels": 0,
        "u_turn_note": "OpenLane-V2 subset A queries used here have no U-turn movement labels.",
        "right_on_red": turn_safety("RED", "RIGHT"),
        "red_stop": turn_safety("RED", "STRAIGHT"),
        "flashing_red": turn_safety("RED", "STRAIGHT", "FLASHING_RED"),
        "flashing_yellow": turn_safety("YELLOW", "LEFT", "FLASHING_YELLOW"),
        "green_go": turn_safety("GREEN", "STRAIGHT"),
    }

    out = {
        "dataset": "OpenLane-V2 subset_A val, Argoverse 2 ring_front_center, frozen "
        "location-cluster-disjoint split, held-out part",
        "protocol": "ego-lane model trained on train split only with balanced sample weights; "
        "per-class thresholds tuned via 5-fold location-clustered GroupKFold CV on train only; "
        "held-out evaluated once. Queries scored are those whose governing lights "
        "show one known colour (same 272 as Phase 4).",
        "ego_lane": ego,
        "association_end_to_end": assoc,
        "expanded_eval": expanded,
        "edge_cases": edge,
        "limitations": [
            "The frozen OpenLane-V2 train split contains only 95 LEFT-only queries across 4 "
            "location clusters (and val contains 0), which sharply limits cross-intersection "
            "LEFT-lane generalization from single front-camera frames without map priors.",
            "OpenLane-V2 has no RIGHT-only ego-lane queries in the held-out split; right turns "
            "appear only inside shared lanes labelled UNKNOWN.",
            "A single front camera frame does not show the driver's intended movement in a "
            "shared lane; UNKNOWN is the correct output there.",
            "Association uses the inferred movement with no map lane geometry, as in replay.",
        ],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"ego_lane": ego, "association_end_to_end": assoc}, indent=2))


if __name__ == "__main__":
    main()
