"""Phase 1 baseline evaluation on the frozen OpenLane-V2 held-out split.

Measures, on identical held-out frames:
  * traffic-light detection precision/recall of the pretrained SSDLite detector
    (score threshold chosen on the val split only),
  * the HSV colour baseline on ground-truth crops and on matched detections,
  * lane association for Baseline A (generic any-green) and Baseline B
    (nearest/plausible heuristic) against ego-lane queries derived from the
    lane-to-traffic-light topology, with oracle inputs (ground-truth boxes and
    colours) and with pipeline inputs (detections and HSV colours),
  * CPU latency per stage.

Usage:
    python benchmarks/run_phase1_baseline.py --olv2-root ... --av2-root ...
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from mylight.association.baselines import (
    GenericAnyGreenBaseline,
    NearestPlausibleHeuristicBaseline,
)
from mylight.association.ego_query import ATTRIBUTE_COLOR, EgoQuery, build_ego_query
from mylight.perception.baseline_detector import SSDLiteTrafficLightDetector
from mylight.perception.color_baseline import estimate_color
from mylight.perception.taxonomy import (
    ActiveLamp,
    BoundingBox,
    IntendedMovement,
    SignalColor,
    SignalObservation,
    SignalShape,
)

SCORED_COLORS = ("RED", "YELLOW", "GREEN")


def load_split(manifest_path: str, split: str) -> list[tuple[str, str, str]]:
    manifest = json.load(open(manifest_path))
    rows = []
    for seg in manifest["segments"]:
        if seg["split"] == split:
            for ts in seg["timestamps"]:
                rows.append((seg["segment_id"], seg["av2_log_id"], ts))
    return rows


def load_frame(olv2_root: str, av2_root: str, seg: str, log: str, ts: str):
    info = json.load(open(os.path.join(olv2_root, "val", seg, "info", f"{ts}-ls.json")))
    image = cv2.imread(
        os.path.join(av2_root, log, "sensors", "cameras", "ring_front_center", f"{ts}.jpg")
    )
    return info, image


def gt_traffic_lights(annotation: dict) -> list[dict]:
    out = []
    for t in annotation["traffic_element"]:
        if t["category"] != 1:
            continue
        (x1, y1), (x2, y2) = t["points"]
        out.append(
            {
                "id": t["id"],
                "box": BoundingBox(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                "color": ATTRIBUTE_COLOR.get(t["attribute"], "UNKNOWN"),
            }
        )
    return out


def crop(image: np.ndarray, box: BoundingBox, pad: float = 0.1) -> np.ndarray:
    h, w = image.shape[:2]
    px, py = box.width * pad, box.height * pad
    x1 = int(max(0, np.floor(box.x_min - px)))
    y1 = int(max(0, np.floor(box.y_min - py)))
    x2 = int(min(w, np.ceil(box.x_max + px)))
    y2 = int(min(h, np.ceil(box.y_max + py)))
    return image[y1:y2, x1:x2]


def match(preds: list[BoundingBox], gts: list[BoundingBox], iou_thr: float) -> dict[int, int]:
    """Greedy one-to-one matching; returns pred index -> gt index."""
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            iou = p.iou(g)
            if iou >= iou_thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, out = set(), set(), {}
    for _, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out[i] = j
    return out


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f, 4),
    }


def color_metrics(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (gt_color, predicted_color); only gt in RED/YELLOW/GREEN scored."""
    scored = [(g, p) for g, p in pairs if g in SCORED_COLORS]
    per_class = {}
    for c in SCORED_COLORS:
        tp = sum(1 for g, p in scored if g == c and p == c)
        fp = sum(1 for g, p in scored if g != c and p == c)
        fn = sum(1 for g, p in scored if g == c and p != c)
        per_class[c] = {"support": sum(1 for g, _ in scored if g == c), **prf(tp, fp, fn)}
    correct = sum(1 for g, p in scored if g == p)
    confusion = Counter(f"{g}->{p}" for g, p in scored)
    return {
        "scored": len(scored),
        "correct": correct,
        "accuracy": round(correct / len(scored), 4) if scored else 0.0,
        "macro_f1": round(float(np.mean([v["f1"] for v in per_class.values()])), 4),
        "per_class": per_class,
        "predicted_unknown_or_off": sum(1 for _, p in scored if p not in SCORED_COLORS),
        "confusion_gt_to_pred": dict(sorted(confusion.items())),
    }


def observation(box: BoundingBox, color: str, score: float, source: str) -> SignalObservation:
    lamp_color = SignalColor(color) if color in SignalColor.__members__ else SignalColor.UNKNOWN
    return SignalObservation(
        box=box,
        lamps=[ActiveLamp(color=lamp_color, shape=SignalShape.UNKNOWN)],
        score=score,
        source=source,
    )


class AssociationTally:
    def __init__(self) -> None:
        self.n = 0
        self.answered = 0
        self.color_correct = 0
        self.green_pred = 0
        self.green_pred_correct = 0
        self.wrong_lane_green = 0
        self.gt_not_green = 0
        self.gt_not_green_with_other_green = 0
        self.wrong_lane_green_on_conflict = 0
        self.selected = 0
        self.selected_governing = 0
        self.by_gt = defaultdict(Counter)

    def add(self, q: EgoQuery, result, observations: list[SignalObservation], governing_ids: set):
        self.n += 1
        gt = q.gt_color
        conflict = gt != "GREEN" and "GREEN" in q.other_group_colors
        if gt != "GREEN":
            self.gt_not_green += 1
        if conflict:
            self.gt_not_green_with_other_green += 1
        pred = result.color.value
        self.by_gt[gt]["n"] += 1
        if result.abstained:
            self.by_gt[gt]["abstained"] += 1
            return
        self.answered += 1
        self.by_gt[gt]["answered"] += 1
        if pred == gt:
            self.color_correct += 1
            self.by_gt[gt]["correct"] += 1
        if pred == "GREEN":
            self.green_pred += 1
            if gt == "GREEN":
                self.green_pred_correct += 1
            else:
                self.wrong_lane_green += 1
                if conflict:
                    self.wrong_lane_green_on_conflict += 1
        if result.selected_index is not None:
            self.selected += 1
            sel = observations[result.selected_index]
            if getattr(sel, "gt_id", None) in governing_ids:
                self.selected_governing += 1

    def summary(self) -> dict:
        return {
            "queries": self.n,
            "answered": self.answered,
            "abstained": self.n - self.answered,
            "coverage": round(self.answered / self.n, 4) if self.n else 0.0,
            "abstention_rate": round((self.n - self.answered) / self.n, 4) if self.n else 0.0,
            "color_correct_over_answered": f"{self.color_correct}/{self.answered}",
            "accuracy_over_answered": round(self.color_correct / self.answered, 4)
            if self.answered
            else 0.0,
            "color_correct_over_all_queries": f"{self.color_correct}/{self.n}",
            "green_predictions": self.green_pred,
            "green_predictions_correct": self.green_pred_correct,
            "wrong_lane_green_events": self.wrong_lane_green,
            "wrong_lane_green_definition": (
                "baseline answered GREEN for the ego lane while the governing lights were not green"
            ),
            "queries_gt_not_green": self.gt_not_green,
            "queries_gt_not_green_and_other_lane_green": self.gt_not_green_with_other_green,
            "wrong_lane_green_events_on_conflict_queries": self.wrong_lane_green_on_conflict,
            "selected_signal_is_governing": f"{self.selected_governing}/{self.selected}",
            "by_gt_color": {k: dict(v) for k, v in sorted(self.by_gt.items())},
        }


def latency_summary(values: list[float]) -> dict:
    if not values:
        return {}
    arr = np.asarray(values)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def run_detector_over(rows, olv2_root, av2_root, detector):
    cache = {}
    for seg, _log, ts in rows:
        info, image = load_frame(olv2_root, av2_root, seg, _log, ts)
        t0 = time.perf_counter()
        dets = detector.detect(image)
        dt = (time.perf_counter() - t0) * 1000
        cache[(seg, ts)] = (info, dets, dt)
    return cache


def choose_threshold(cache, rows, olv2_root, iou_thr: float) -> tuple[float, list[dict]]:
    sweep = []
    for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]:
        tp = fp = fn = 0
        for seg, _log, ts in rows:
            info, dets, _ = cache[(seg, ts)]
            gts = [g["box"] for g in gt_traffic_lights(info["annotation"])]
            preds = [d.box for d in dets if d.score >= thr]
            m = match(preds, gts, iou_thr)
            tp += len(m)
            fp += len(preds) - len(m)
            fn += len(gts) - len(m)
        sweep.append({"score_threshold": thr, **prf(tp, fp, fn)})
    best = max(sweep, key=lambda s: s["f1"])
    return best["score_threshold"], sweep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument(
        "--split-manifest", default="data/manifests/openlane_v2_subset_a_val_split.json"
    )
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="benchmarks/results/phase1_baseline.json")
    args = ap.parse_args()

    detector = SSDLiteTrafficLightDetector(score_threshold=0.05, threads=args.threads)
    val_rows = load_split(args.split_manifest, "val")
    held_rows = load_split(args.split_manifest, "heldout")

    val_cache = run_detector_over(val_rows, args.olv2_root, args.av2_root, detector)
    thr, sweep = choose_threshold(val_cache, val_rows, args.olv2_root, args.iou)
    del val_cache

    det_tp = det_fp = det_fn = 0
    size_bins = {"shorter_side<16": Counter(), "16-32": Counter(), ">=32": Counter()}
    color_gt_pairs: list[tuple[str, str]] = []
    color_det_pairs: list[tuple[str, str]] = []
    tallies = {
        (mode, name): AssociationTally()
        for mode in ("oracle", "pipeline")
        for name in ("generic_any_green", "nearest_plausible_heuristic")
    }
    query_stats = Counter()
    known_movement = {
        (mode, name): AssociationTally()
        for mode in ("oracle", "pipeline")
        for name in ("generic_any_green", "nearest_plausible_heuristic")
    }
    lat = defaultdict(list)
    base_a = GenericAnyGreenBaseline()

    for seg, log, ts in held_rows:
        info, image = load_frame(args.olv2_root, args.av2_root, seg, log, ts)
        if image is None:
            query_stats["missing_image"] += 1
            continue
        h, w = image.shape[:2]
        gts = gt_traffic_lights(info["annotation"])

        t0 = time.perf_counter()
        dets_all = detector.detect(image)
        lat["detector"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        dets = [d for d in dets_all if d.score >= thr]
        det_colors = [estimate_color(crop(image, d.box)).color.value for d in dets]
        lat["color_detection_crops_per_frame"].append((time.perf_counter() - t0) * 1000)
        m = match([d.box for d in dets], [g["box"] for g in gts], args.iou)
        det_tp += len(m)
        det_fp += len(dets) - len(m)
        det_fn += len(gts) - len(m)
        matched_gt = set(m.values())
        for j, g in enumerate(gts):
            s = min(g["box"].width, g["box"].height)
            key = "shorter_side<16" if s < 16 else "16-32" if s < 32 else ">=32"
            size_bins[key]["gt"] += 1
            size_bins[key]["tp"] += j in matched_gt

        t0 = time.perf_counter()
        gt_colors_pred = [estimate_color(crop(image, g["box"])).color.value for g in gts]
        lat["color_gt_crops_per_frame"].append((time.perf_counter() - t0) * 1000)
        color_gt_pairs.extend((g["color"], p) for g, p in zip(gts, gt_colors_pred, strict=True))

        for i, j in m.items():
            color_det_pairs.append((gts[j]["color"], det_colors[i]))

        q = build_ego_query(info["annotation"])
        query_stats["frames"] += 1
        if q is None or q.gt_color is None:
            # No scored query: still time the association step on this frame.
            pipe_obs = [
                observation(d.box, det_colors[i], d.score, "detector") for i, d in enumerate(dets)
            ]
            mv = IntendedMovement(q.movement) if q is not None else IntendedMovement.STRAIGHT
            t0 = time.perf_counter()
            base_a.predict(pipe_obs, mv)
            lat["baseline_a_association"].append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            NearestPlausibleHeuristicBaseline(image_width=w).predict(pipe_obs, mv)
            lat["baseline_b_association"].append((time.perf_counter() - t0) * 1000)
        if q is None:
            query_stats["frames_without_ego_lane_query"] += 1
            continue
        query_stats["frames_with_ego_lane_query"] += 1
        if q.gt_color is None:
            query_stats["queries_gt_unknown_or_conflicting"] += 1
            continue
        query_stats["queries_scored"] += 1
        query_stats[f"movement_{q.movement}"] += 1
        governing = set(q.governing_ids)
        movement = IntendedMovement(q.movement)
        base_b = NearestPlausibleHeuristicBaseline(image_width=w)

        # Oracle inputs: ground-truth boxes and attribute colours.
        oracle_obs = []
        for g in gts:
            o = observation(g["box"], g["color"], 1.0, "ground_truth")
            o.gt_id = g["id"]
            oracle_obs.append(o)
        # Pipeline inputs: detections with HSV colour estimates.
        pipe_obs = []
        for i, d in enumerate(dets):
            o = observation(d.box, det_colors[i], d.score, "detector")
            o.gt_id = gts[m[i]]["id"] if i in m else None
            pipe_obs.append(o)

        for mode, obs in (("oracle", oracle_obs), ("pipeline", pipe_obs)):
            t0 = time.perf_counter()
            ra = base_a.predict(obs, movement)
            ta = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            rb = base_b.predict(obs, movement)
            tb = (time.perf_counter() - t0) * 1000
            if mode == "pipeline":
                lat["baseline_a_association"].append(ta)
                lat["baseline_b_association"].append(tb)
            tallies[(mode, "generic_any_green")].add(q, ra, obs, governing)
            tallies[(mode, "nearest_plausible_heuristic")].add(q, rb, obs, governing)
            if q.movement != "UNKNOWN":
                known_movement[(mode, "generic_any_green")].add(q, ra, obs, governing)
                known_movement[(mode, "nearest_plausible_heuristic")].add(q, rb, obs, governing)

    def det_latency_plus(keys):
        n = len(lat["detector"])
        return [sum(lat[k][i] for k in keys) for i in range(n)]

    result = {
        "dataset": "OpenLane-V2 subset_A val split (Argoverse 2 ring_front_center images)",
        "split": "heldout (frozen, location-cluster disjoint)",
        "heldout_frames": len(held_rows),
        "detector": {
            "model": detector.name,
            "weights": detector.weights_url,
            "score_threshold": thr,
            "score_threshold_selection": "best F1 on the val split",
            "iou_threshold": args.iou,
            "heldout": prf(det_tp, det_fp, det_fn),
            "heldout_recall_by_gt_size": {
                k: {
                    "gt": v["gt"],
                    "tp": v["tp"],
                    "recall": round(v["tp"] / v["gt"], 4) if v["gt"] else 0.0,
                }
                for k, v in size_bins.items()
            },
            "val_threshold_sweep": sweep,
        },
        "color_baseline": {
            "method": "HSV hue votes in the brightest third of the crop",
            "ground_truth_crops": color_metrics(color_gt_pairs),
            "matched_detection_crops": color_metrics(color_det_pairs),
            "note": (
                "ground-truth colour UNKNOWN (unlit, occluded or unclear in OpenLane-V2) "
                "is excluded from scoring"
            ),
        },
        "association": {
            "query": (
                "ego-lane query: traffic lights linked to the ego lane through topology_lste; "
                "intended movement inferred from the ego lane's intersection connectors "
                "(UNKNOWN when the lane permits more than one movement)"
            ),
            "query_stats": dict(query_stats),
            "oracle_inputs": {
                name: tallies[("oracle", name)].summary()
                for name in ("generic_any_green", "nearest_plausible_heuristic")
            },
            "pipeline_inputs": {
                name: tallies[("pipeline", name)].summary()
                for name in ("generic_any_green", "nearest_plausible_heuristic")
            },
            "known_movement_only": {
                "note": (
                    "queries whose ego lane permits exactly one movement; Baseline B abstains on "
                    "every UNKNOWN-movement query, so this subset compares both baselines "
                    "without that abstention"
                ),
                "oracle_inputs": {
                    name: known_movement[("oracle", name)].summary()
                    for name in ("generic_any_green", "nearest_plausible_heuristic")
                },
                "pipeline_inputs": {
                    name: known_movement[("pipeline", name)].summary()
                    for name in ("generic_any_green", "nearest_plausible_heuristic")
                },
            },
        },
        "latency_cpu": {
            "detector_full_frame": latency_summary(lat["detector"]),
            "color_on_detection_crops_per_frame": latency_summary(
                lat["color_detection_crops_per_frame"]
            ),
            "baseline_a_association": latency_summary(lat["baseline_a_association"]),
            "baseline_b_association": latency_summary(lat["baseline_b_association"]),
            "pipeline_baseline_a_total": latency_summary(
                det_latency_plus(
                    ["detector", "color_detection_crops_per_frame", "baseline_a_association"]
                )
            ),
            "pipeline_baseline_b_total": latency_summary(
                det_latency_plus(
                    ["detector", "color_detection_crops_per_frame", "baseline_b_association"]
                )
            ),
            "threads": args.threads,
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "note": "desktop Linux CPU measurements; no Raspberry Pi hardware was used",
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: result[k] for k in ("detector", "query_stats") if k in result}, indent=1))
    print("threshold", thr)


if __name__ == "__main__":
    main()
