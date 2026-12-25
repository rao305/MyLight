r"""Held-out evaluation of automatic ego-lane and movement inference.

Runs the ego-lane estimator once on

* the frozen 30-log held-out split of OpenLane-V2 subset A (272 scored queries),
* the expanded location-disjoint evaluation slice (the only data with
  RIGHT-only ego lanes),
* a synthetic low-light stress test on the frozen held-out frames,

and reports per-class precision/recall/F1, coverage and abstention, calibrated
confidence on correct LEFT/RIGHT answers, expected calibration error, the
confusion matrix, CPU latency, and end-to-end association with the inferred
movement (`--movement auto`) against the explicit movement and Baselines A/B.

The deployed setting smooths calibrated probabilities over the last few frames
of a clip (window chosen on training CV); single-frame numbers are reported too.
Nothing here feeds back into training or threshold choice.

Usage:
    python benchmarks/run_ego_lane_eval.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import Counter

import cv2
import numpy as np

from mylight.association.ego_lane import CLASSES, DEFAULT_CNN, EgoLaneEstimator
from mylight.association.ego_lane_model import (
    causal_smooth,
    decide_movement,
    expected_calibration_error,
    lowlight,
)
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


def run_estimator(est: EgoLaneEstimator, records: list[dict], transform=None):
    """Single-frame probabilities, decisions and latency for every record."""
    probs, preds, lat = [], [], []
    for i, r in enumerate(records):
        img = cv2.imread(r["image"])
        if transform is not None:
            img = transform(img, i)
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
        e = est.estimate(img, signals, smooth=False, geometry=False)
        lat.append((time.perf_counter() - t0) * 1e3)
        probs.append([e.probabilities[c] for c in CLASSES])
        preds.append(e.predicted_movement)
    return np.array(probs), np.array(preds), lat


def smoothed_predictions(est, records, probs) -> np.ndarray:
    """Deployed decision: causal mean over the clip, then per-class thresholds."""
    order = sorted(
        range(len(records)),
        key=lambda i: (str(records[i]["segment_id"]), str(records[i]["timestamp"])),
    )
    seq = [str(records[i]["segment_id"]) for i in order]
    sm = causal_smooth(probs[order], seq, est.smooth_window)
    out_p = np.empty_like(probs)
    out_p[order] = sm
    pred = decide_movement(out_p, est.class_thresholds or {}, CLASSES)
    return out_p, pred


def ego_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray) -> dict:
    answered = pred != "UNKNOWN"
    known = y != "UNKNOWN"
    conf = probs.max(1)
    per_class = {}
    for j, c in enumerate(CLASSES):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        m = (pred == c) & (y == c)
        per_class[c] = {
            "support": int((y == c).sum()),
            "predicted": int((pred == c).sum()),
            "tp": tp,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else None,
            "mean_conf_correct": round(float(probs[m, j].mean()), 4) if m.any() else None,
            "median_conf_correct": round(float(np.median(probs[m, j])), 4) if m.any() else None,
        }
    yi = np.array([CLASSES.index(v) for v in y])
    labels = list(CLASSES)
    return {
        "scored_queries": int(len(y)),
        "labels": dict(Counter(y.tolist())),
        "coverage": ratio(int(answered.sum()), len(y)),
        "accuracy_at_coverage": ratio(int(((pred == y) & answered).sum()), int(answered.sum())),
        "accuracy_over_all_queries_abstention_counts_wrong": ratio(int((pred == y).sum()), len(y)),
        "known_movement_coverage": ratio(int((answered & known).sum()), int(known.sum())),
        "known_movement_accuracy_at_coverage": ratio(
            int(((pred == y) & answered & known).sum()), int((answered & known).sum())
        ),
        "ambiguous_abstention_rate": ratio(int((~answered & ~known).sum()), int((~known).sum())),
        "ece_top_label": round(expected_calibration_error(probs, yi), 4),
        "mean_top_confidence": round(float(conf.mean()), 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels_rows_true_cols_pred": labels,
            "matrix": [[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels],
        },
    }


def evaluate_split(est, records):
    probs, single, lat = run_estimator(est, records)
    sm_probs, sm_pred = smoothed_predictions(est, records, probs)
    if est.cnn is None:  # feature classifier: keep its own single-frame decisions
        sm_probs, sm_pred = probs, single
    scored = np.array([r["gt_color"] in SCORED for r in records])
    y = np.array([r["movement"] for r in records])[scored]
    return {
        "probs": probs,
        "single_pred": single,
        "pred": sm_pred,
        "lat": lat,
        "scored": scored,
        "deployed": ego_metrics(y, sm_pred[scored], sm_probs[scored]),
        "single_frame": ego_metrics(y, single[scored], probs[scored]),
    }


def with_movement(records, preds):
    out = []
    for r, m in zip(records, preds, strict=True):
        rr = dict(r)
        rr["movement"] = str(m)
        out.append(rr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/workspace/mylight-data/p4/association_records.pkl")
    ap.add_argument("--artifacts", default="training/artifacts/association")
    ap.add_argument("--out", default="benchmarks/results/ego_lane_eval.json")
    ap.add_argument("--before", default="benchmarks/results/ego_lane_eval_rf_fcc1736.json")
    ap.add_argument("--extra-records", default="/workspace/mylight-data/ego_lane/extra_records.pkl")
    ap.add_argument("--model", default=DEFAULT_CNN, help=".onnx (CNN) or .pkl (feature classifier)")
    ap.add_argument("--cv-summary", default="training/artifacts/ego_lane/cnn_cv_summary.json")
    args = ap.parse_args()

    with open(args.records, "rb") as f:
        records = pickle.load(f)
    held = [r for r in records if r["split"] == "heldout"]
    est = EgoLaneEstimator.load(args.model)
    model = load_association(args.artifacts)

    h = evaluate_split(est, held)
    ego = dict(h["deployed"])
    ego["single_frame"] = h["single_frame"]
    ego["source"] = (
        "cnn" if est.cnn is not None else ("model" if est.model is not None else "fallback")
    )
    ego["heldout_records"] = len(held)
    ego["heldout_logs"] = len({r["log_id"] for r in held})
    ego["class_thresholds"] = est.class_thresholds
    ego["smooth_window_frames"] = est.smooth_window
    if est.cnn is not None:
        ego["model"] = {
            k: est.cnn.meta.get(k)
            for k in ("backbone", "temperature", "input_size_wh", "parity", "cv_run")
        }
        img = cv2.imread(held[0]["image"])
        lat_cnn, lat_full = [], []
        for _ in range(5):
            est.cnn.probabilities(img)
        for _ in range(100):
            t0 = time.perf_counter()
            est.cnn.probabilities(img)
            lat_cnn.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            est.estimate(img, None, smooth=False, geometry=True)
            lat_full.append((time.perf_counter() - t0) * 1e3)
        ego["cpu_latency_ms"] = {
            "cnn_onnx_p50": round(float(np.percentile(lat_cnn, 50)), 2),
            "cnn_onnx_p95": round(float(np.percentile(lat_cnn, 95)), 2),
            "with_lane_bounds_p50": round(float(np.percentile(lat_full, 50)), 2),
            "with_lane_bounds_p95": round(float(np.percentile(lat_full, 95)), 2),
            "per_record_eval_p50": round(float(np.percentile(h["lat"], 50)), 2),
            "note": "single 1550x2048 frame incl. resize, ONNX Runtime FP32, 2 threads, "
            "this x86-64 CPU",
        }

    def assoc_for(recs, preds_single, preds_dep, use_lane=True):
        kw = {} if use_lane else {"use_lane": False}
        return {
            "C_mylight_explicit_movement": compact(
                run_learned(score_records(recs, "end_to_end", model.scorer, **kw), model.thresholds)
            ),
            "C_mylight_auto_movement": compact(
                run_learned(
                    score_records(with_movement(recs, preds_dep), "end_to_end", model.scorer, **kw),
                    model.thresholds,
                )
            ),
            "C_mylight_auto_movement_single_frame": compact(
                run_learned(
                    score_records(
                        with_movement(recs, preds_single), "end_to_end", model.scorer, **kw
                    ),
                    model.thresholds,
                )
            ),
        }

    assoc = {
        "A_generic_any_green_explicit_movement": compact(run_baseline(held, "end_to_end", "A")),
        "B_nearest_plausible_explicit_movement": compact(run_baseline(held, "end_to_end", "B")),
        "B_nearest_plausible_auto_movement": compact(
            run_baseline(with_movement(held, h["pred"]), "end_to_end", "B")
        ),
    }
    assoc.update(assoc_for(held, h["single_pred"], h["pred"]))

    expanded = None
    if args.extra_records and os.path.exists(args.extra_records):
        with open(args.extra_records, "rb") as f:
            extra = pickle.load(f)
        ex = [r for r in extra if r["split"] == "extra_eval"]
        e = evaluate_split(est, ex)
        expanded = dict(e["deployed"])
        expanded["single_frame"] = e["single_frame"]
        expanded["note"] = (
            "location-disjoint subset_A eval slice (only data with RIGHT-only ego lanes)"
        )
        expanded["segments"] = sorted({r["segment_id"] for r in ex})
        expanded["association_end_to_end_no_map_lane"] = assoc_for(
            ex, e["single_pred"], e["pred"], use_lane=False
        )

    # Night / low-light.
    scored = h["scored"]
    sc_idx = np.flatnonzero(scored)
    sc_recs = [held[i] for i in sc_idx]
    luma = [
        float(
            cv2.cvtColor(cv2.resize(cv2.imread(r["image"]), (144, 192)), cv2.COLOR_BGR2GRAY).mean()
        )
        for r in sc_recs
    ]
    night = {
        "real_openlane_v2": {
            "heldout_frames_scored": len(sc_recs),
            "mean_luma_min": round(min(luma), 1),
            "mean_luma_median": round(float(np.median(luma)), 1),
            "frames_with_mean_luma_below_60": int(sum(v < 60 for v in luma)),
            "note": "Argoverse 2 / OpenLane-V2 subset_A frames used here are daytime; the darkest "
            "held-out frame is overcast/shaded, not night. "
            "No real-night ego-lane labels exist here.",
        }
    }
    stress = {}
    yS = np.array([r["movement"] for r in sc_recs])
    for strength in (0.6, 1.0):
        p, sp, _ = run_estimator(
            est, sc_recs, lambda im, i, s=strength: lowlight(im, seed=i, strength=s)
        )
        if est.cnn is not None:
            sm_p, sm_pred = smoothed_predictions(est, sc_recs, p)
        else:
            sm_p, sm_pred = p, sp
        stress[f"strength_{strength}"] = {
            "deployed": ego_metrics(yS, sm_pred, sm_p),
            "single_frame": ego_metrics(yS, sp, p),
        }
    night["synthetic_lowlight_stress_heldout"] = {
        "description": "frozen held-out frames darkened (gamma 1+1.2s, exposure 1-0.6s), "
        "warm cast, "
        "two glare blobs and signal-dependent sensor noise; synthetic, not real night footage",
        "daytime_reference": {"deployed": h["deployed"], "single_frame": h["single_frame"]},
        **stress,
    }
    lisa = {}
    p2 = json.load(open("benchmarks/results/phase2_detection.json"))
    p3 = json.load(open("benchmarks/results/phase3_classification.json"))
    p5 = json.load(open("benchmarks/results/phase5_temporal.json"))
    lisa["detection_tiled_upper"] = p2["modes"]["tiled_upper"]["lisa_test"]["subgroups"][
        "group nightClip5"
    ]
    lisa["detection_full_frame"] = p2["modes"]["full_frame"]["lisa_test"]["subgroups"][
        "group nightClip5"
    ]
    crop = p3["gt_crops"]["lisa_test nightClip5"]
    lisa["classification_gt_crops"] = {
        "crops": crop["crops"],
        "color_confusion": crop["color"]["confusion"],
    }
    lisa["tracking"] = p5["lisa_real_sequences"]["clips"]["nightClip5"]
    night["real_night_lisa_nightClip5"] = lisa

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

    before = None
    if os.path.exists(args.before):
        b = json.load(open(args.before))
        before = {
            "commit": "fcc1736",
            "model": "random forest on hand-built lane features",
            "ego_lane": {
                k: b["ego_lane"][k]
                for k in (
                    "coverage",
                    "accuracy_at_coverage",
                    "known_movement_coverage",
                    "ambiguous_abstention_rate",
                    "per_class",
                    "cpu_latency_ms",
                )
            },
            "association_end_to_end": b["association_end_to_end"],
            "expanded_eval_per_class": (b.get("expanded_eval") or {}).get("per_class"),
        }
    cv = json.load(open(args.cv_summary)) if os.path.exists(args.cv_summary) else None

    out = {
        "dataset": "OpenLane-V2 subset_A val, Argoverse 2 ring_front_center, frozen "
        "location-cluster-disjoint split, held-out part",
        "protocol": "ego-lane CNN trained on a pool that excludes the held-out split and the "
        "expanded eval slice (every pool segment >= 150 m from both); temperature, per-class "
        "thresholds and smoothing window chosen on 5-fold location-clustered CV inside the pool; "
        "held-out evaluated once. Scored queries are those whose governing lights show one "
        "known colour (same 272 as Phase 4).",
        "before": before,
        "training_cv": None
        if cv is None
        else {
            "chosen": cv["chosen"],
            "configs": [
                {
                    k: c[k]
                    for k in (
                        "run",
                        "temperature",
                        "ece_uncalibrated",
                        "argmax_accuracy",
                        "best_window",
                        "best_objective",
                        "single_frame_objective",
                    )
                }
                for c in cv["configs"]
            ],
        },
        "ego_lane": ego,
        "association_end_to_end": assoc,
        "expanded_eval": expanded,
        "night": night,
        "edge_cases": edge,
        "limitations": [
            "RIGHT-only ego lanes are scarce in public OpenLane-V2 subset_A train data "
            "(168 frames from 10 segments in the training pool), and the frozen held-out "
            "split has none; RIGHT is measured on the expanded slice only.",
            "A single front camera frame does not show the driver's intended movement in a "
            "shared lane; UNKNOWN is the correct output there.",
            "Night results for ego-lane inference are synthetic; real-night numbers exist "
            "only for signal detection and classification (LISA nightClip5).",
            "Association uses the inferred movement with no map lane geometry on the "
            "expanded slice.",
        ],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    show = {
        k: ego[k]
        for k in (
            "coverage",
            "accuracy_at_coverage",
            "known_movement_coverage",
            "ambiguous_abstention_rate",
            "ece_top_label",
        )
    }
    show["per_class"] = {
        c: {
            k: v
            for k, v in ego["per_class"][c].items()
            if k
            in (
                "tp",
                "support",
                "predicted",
                "precision",
                "recall",
                "mean_conf_correct",
                "median_conf_correct",
            )
        }
        for c in CLASSES
    }
    print(
        json.dumps(
            {
                "ego_lane": show,
                "single_frame_per_class": {
                    c: (
                        h["single_frame"]["per_class"][c]["recall"],
                        h["single_frame"]["per_class"][c]["precision"],
                    )
                    for c in CLASSES
                },
                "assoc": assoc,
                "latency": ego.get("cpu_latency_ms"),
            },
            indent=1,
        )
    )
    if expanded:
        print(
            "expanded",
            json.dumps(
                {
                    c: {
                        k: expanded["per_class"][c][k]
                        for k in (
                            "tp",
                            "support",
                            "predicted",
                            "precision",
                            "recall",
                            "mean_conf_correct",
                        )
                    }
                    for c in CLASSES
                }
            ),
        )
    for k, v in stress.items():
        print(
            "night",
            k,
            json.dumps(
                {
                    c: (
                        v["deployed"]["per_class"][c]["recall"],
                        v["deployed"]["per_class"][c]["precision"],
                        v["deployed"]["per_class"][c]["mean_conf_correct"],
                    )
                    for c in CLASSES
                }
            ),
        )


if __name__ == "__main__":
    main()
