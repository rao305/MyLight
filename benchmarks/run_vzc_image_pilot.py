"""Offline image-level VZC pilot; no vehicle connection, alerts, or controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from run_vzc_relevance import load_records, split_train

from mylight.association.evaluate import run_learned, score_records
from mylight.association.learned import DecisionThresholds, HGBPairScorer
from mylight.perception.classifier import SignalHeadClassifier, Thresholds, onnx_classifier_backend
from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector, onnx_backend
from mylight.perception.taxonomy import BoundingBox


def prediction(p):
    return {"color": str(p.color), "shape": str(p.shape), "direction": str(p.direction),
            "color_probs": p.color_probs, "shape_probs": p.shape_probs,
            "direction_probs": p.direction_probs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--detector-threshold", type=float, default=.40)
    parser.add_argument("--sweep-decode", action="store_true", help="Decode at 0.05; filter merged scores at fixed threshold")
    args = parser.parse_args()
    manifest = json.loads((args.images / "download_manifest.json").read_text())
    assert manifest["split"] == args.split
    all_rows = load_records(args.labels)
    if args.split == "dev":
        _, all_rows = split_train(all_rows)
    lookup = {r["segment_id"]: r for r in all_rows}
    names = [r["file_name"] for r in manifest["files"]]
    assert len(names) == len(set(names)) and all(n in lookup for n in names)
    expected = sorted(lookup, key=lambda n: hashlib.sha256(
        ("mylight-image-pilot-v1:" + n).encode()).hexdigest())[:len(names)]
    assert expected == names, "Pilot must match pre-specified selection"
    det_path = args.artifacts / "onnx/detector_tiles4_736x832_fp32.onnx"
    cls_path = args.artifacts / "onnx/classifier_b8_96_fp32.onnx"
    detector = SignalHeadDetector(onnx_backend(str(det_path), 4), "tiled_upper",
                                  .05 if args.sweep_decode else args.detector_threshold)
    classifier = SignalHeadClassifier(onnx_classifier_backend(str(cls_path), 4),
                                      Thresholds(color=.63, shape=.30, direction=.47))
    acc = DetectionAccumulator()
    elapsed = []
    records = []
    relevant_total = relevant_detected = matched_known = matched_correct = 0
    relevant_known = relevant_correct = oracle_known = oracle_correct = 0
    known_total = relevant_known_total = 0
    for index, name in enumerate(names):
        row = lookup[name]
        image = cv2.imread(str(args.images / name))
        assert image is not None and image.shape[:2] == (row["height"], row["width"])
        gt = row["gt"]
        truth = np.asarray([g["box"] for g in gt], dtype=float).reshape(-1, 4)
        start = time.perf_counter()
        det_image = image if args.scale == 1.0 else cv2.resize(
            image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_LINEAR
        )
        boxes, scores = detector.detect_arrays(det_image)
        boxes = boxes / args.scale
        if args.sweep_decode:
            keep = scores >= args.detector_threshold
            boxes, scores = boxes[keep], scores[keep]
        preds = classifier.classify(image, [BoundingBox(*b) for b in boxes])
        elapsed.append((time.perf_counter() - start) * 1000)
        matches = acc.add(boxes, scores, truth)
        for g, pred in zip(gt, classifier.classify(image, [BoundingBox(*g["box"]) for g in gt]), strict=True):
            g["pred"] = prediction(pred)
            if g["gt_color"] != "UNKNOWN":
                oracle_known += 1
                oracle_correct += int(str(pred.color) == g["gt_color"])
        relevant_total += sum(g["label"] for g in gt)
        known_total += sum(g["gt_color"] != "UNKNOWN" for g in gt)
        relevant_known_total += sum(g["label"] and g["gt_color"] != "UNKNOWN" for g in gt)
        detections = []
        for b, s, matched, pred in zip(boxes, scores, matches, preds, strict=True):
            g = gt[int(matched)] if matched >= 0 else None
            rel = int(g is not None and g["label"])
            relevant_detected += rel
            if g and g["gt_color"] != "UNKNOWN":
                correct = int(str(pred.color) == g["gt_color"])
                matched_known += 1
                matched_correct += correct
                if rel:
                    relevant_known += 1
                    relevant_correct += correct
            detections.append({"box": list(map(float, b)), "score": float(s),
                               "label": rel, "pred": prediction(pred)})
        row["det"] = detections
        records.append(row)
        if (index + 1) % 10 == 0:
            print(f"{index+1}/{len(names)} images", flush=True)
    base_cfg = json.loads((args.artifacts / "association/association_config.json").read_text())
    base = HGBPairScorer.load(str(args.artifacts / "association/hgb.pkl"))
    base_th = DecisionThresholds(**base_cfg["thresholds_by_scorer"]["hgb"])
    cand = HGBPairScorer.load(str(args.candidate))
    cand_th = DecisionThresholds(**json.loads(args.candidate_config.read_text())["thresholds"])
    def ratio(n,d):
        return {"num": n, "den": d, "value": n/d if d else None}
    result = {
        "scope": "offline image frames; no lane geometry or movement input; no chime",
        "split": args.split, "images": len(records), "detector_threshold": args.detector_threshold,
        "scale": args.scale, "sweep_decode": args.sweep_decode,
        "detector": acc.summary(args.detector_threshold),
        "relevant_box_detection_recall": ratio(relevant_detected,relevant_total),
        "color_accuracy_given_ground_truth_box": ratio(oracle_correct,oracle_known),
        "color_accuracy_given_matched_detection": ratio(matched_correct,matched_known),
        "color_accuracy_on_relevant_matched_detections": ratio(relevant_correct,relevant_known),
        "full_detection_color_recall": ratio(matched_correct,known_total),
        "relevant_detection_color_recall": ratio(relevant_correct,relevant_known_total),
        "perception_cpu_ms": {"p50": float(np.median(elapsed)),
                              "p95": float(np.percentile(elapsed,95))},
        "modes": {},
    }
    for mode in ("oracle_gt", "oracle_boxes_classifier", "end_to_end"):
        result["modes"][mode] = {}
        for label, scorer, th in (("original",base,base_th),("vzc_candidate",cand,cand_th)):
            res = run_learned(score_records(records, mode, scorer, False), th)
            res["full_relevance_recall"] = ratio(res["pair"]["tp"], relevant_total)
            result["modes"][mode][label] = res
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    # Private cache only, to separate model errors without repeating image inference.
    args.out.with_name(args.out.stem+"_records.json").write_text(json.dumps(records))
    print("Complete",flush=True)


if __name__ == "__main__":
    main()
