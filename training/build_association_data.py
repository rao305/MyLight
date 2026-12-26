"""Build per-query association records for the frozen OpenLane-V2 split.

For every frame with an ego-lane query (see mylight.association.ego_query) this
stores the ground-truth traffic lights and the detector's tiled_upper
detections, each with the Phase 3 classifier's outputs, the pair label
(whether the light governs the ego lane through topology_lste), and the
projected lane geometry. Train and val detections are computed here; held-out
detections come from the Phase 2 cache so every method sees identical inputs.

Usage:
    python training/build_association_data.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import cv2

from mylight.association.ego_query import ATTRIBUTE_COLOR, build_ego_query
from mylight.association.features import lane_context_from_query
from mylight.perception.classifier import SignalHeadClassifier, Thresholds, onnx_classifier_backend
from mylight.perception.detector import SignalHeadDetector, onnx_backend
from mylight.perception.taxonomy import BoundingBox

DET_THRESHOLD = 0.40  # tiled_upper threshold chosen on val in Phase 2
CLS_THRESHOLDS = Thresholds(color=0.63, shape=0.30, direction=0.47)


def pred_dict(pred) -> dict:
    return {
        "color": str(pred.color),
        "shape": str(pred.shape),
        "direction": str(pred.direction),
        "color_probs": pred.color_probs,
        "shape_probs": pred.shape_probs,
        "direction_probs": pred.direction_probs,
    }


def match(det_boxes, gt_boxes, iou_thr=0.5) -> list[int | None]:
    used: set[int] = set()
    out: list[int | None] = []
    for d in det_boxes:
        best, best_j = iou_thr, None
        for j, g in enumerate(gt_boxes):
            if j in used:
                continue
            iou = d.iou(g)
            if iou >= best:
                best, best_j = iou, j
        if best_j is not None:
            used.add(best_j)
        out.append(best_j)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument(
        "--det-onnx", default="training/artifacts/onnx/detector_tiles4_736x832_fp32.onnx"
    )
    ap.add_argument("--cls-onnx", default="training/artifacts/onnx/classifier_b8_96_fp32.onnx")
    ap.add_argument("--det-cache", default="/workspace/mylight-data/p23_eval/detections.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="/workspace/mylight-data/p4/association_records.pkl")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    cache = json.load(open(args.det_cache))["tiled_upper/openlane_v2_heldout"]
    cache = {c["frame"]: c for c in cache}
    detector = SignalHeadDetector(
        onnx_backend(args.det_onnx, args.threads), "tiled_upper", DET_THRESHOLD
    )
    classifier = SignalHeadClassifier(
        onnx_classifier_backend(args.cls_onnx, args.threads), CLS_THRESHOLDS
    )
    records = []
    t0 = time.time()
    for seg in manifest["segments"]:
        for ts in seg["timestamps"]:
            info = json.load(
                open(
                    os.path.join(args.olv2_root, "val", seg["segment_id"], "info", f"{ts}-ls.json")
                )
            )
            ann = info["annotation"]
            q = build_ego_query(ann)
            if q is None:
                continue
            img_path = os.path.join(
                args.av2_root,
                seg["av2_log_id"],
                "sensors",
                "cameras",
                "ring_front_center",
                f"{ts}.jpg",
            )
            image = cv2.imread(img_path)
            h, w = image.shape[:2]
            gov = set(q.governing_ids)
            gt = []
            for t in ann["traffic_element"]:
                if t["category"] != 1:
                    continue
                (x1, y1), (x2, y2) = t["points"]
                gt.append(
                    {
                        "id": t["id"],
                        "box": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                        "gt_color": ATTRIBUTE_COLOR.get(t["attribute"], "UNKNOWN"),
                        "label": int(t["id"] in gov),
                    }
                )
            gt_boxes = [BoundingBox(*g["box"]) for g in gt]
            for g, p in zip(gt, classifier.classify(image, gt_boxes), strict=True):
                g["pred"] = pred_dict(p)
            rel = f"olv2/{seg['segment_id']}_{ts}.jpg"
            if seg["split"] == "heldout":
                c = cache[rel]
                pairs = [
                    (b, s)
                    for b, s in zip(c["boxes"], c["scores"], strict=True)
                    if s >= DET_THRESHOLD
                ]
            else:
                pairs = [
                    ([d.box.x_min, d.box.y_min, d.box.x_max, d.box.y_max], d.score)
                    for d in detector.detect(image)
                ]
            det_boxes = [BoundingBox(*b) for b, _ in pairs]
            matched = match(det_boxes, gt_boxes)
            dets = []
            preds = classifier.classify(image, det_boxes)
            for (b, s), m, p in zip(pairs, matched, preds, strict=True):
                dets.append(
                    {
                        "box": [float(v) for v in b],
                        "score": float(s),
                        "matched_gt": None if m is None else gt[m]["id"],
                        "label": int(m is not None and gt[m]["label"] == 1),
                        "pred": pred_dict(p),
                    }
                )
            sensor = info["sensor"]["ring_front_center"]
            lane = {
                mv: vars(lane_context_from_query(q, sensor, mv))
                for mv in ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
            }
            records.append(
                {
                    "split": seg["split"],
                    "segment_id": seg["segment_id"],
                    "log_id": seg["av2_log_id"],
                    "timestamp": ts,
                    "image": img_path,
                    "width": w,
                    "height": h,
                    "movement": q.movement,
                    "movements": q.movements,
                    "gt_color": q.gt_color,
                    "governing_ids": q.governing_ids,
                    "other_group_colors": q.other_group_colors,
                    "lane": lane,
                    "gt": gt,
                    "det": dets,
                }
            )
            if len(records) % 100 == 0:
                print(len(records), f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(records, f)
    from collections import Counter

    print("records", Counter(r["split"] for r in records))


if __name__ == "__main__":
    main()
