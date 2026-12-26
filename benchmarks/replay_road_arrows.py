"""Inspect road markings on a saved image; no camera, audio or driving action."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from mylight.perception.detector import SignalHeadDetector, onnx_backend
from mylight.perception.road_arrow import (
    LinearMarkingClassifier,
    classify_crops,
    classify_ownership,
    resolve_evidence,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--classifier", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True, help="Frozen training report")
    p.add_argument("--bounds", type=Path, help="Human-labelled lane bounds for this image")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not args.image.is_file():
        p.error("Use a saved image file, not a live input")
    image = cv2.imread(str(args.image))
    if image is None:
        p.error("Image could not be decoded")
    report = json.loads(args.report.read_text())
    selection = report["selection"]
    threshold = float(selection["detection_threshold"])
    margin = float(selection["classifier_margin"])
    bounds = json.loads(args.bounds.read_text()) if args.bounds else None
    h, w = image.shape[:2]
    detector = SignalHeadDetector(
        onnx_backend(str(args.detector), threads=4),
        mode="full_frame",
        full_frame_size=tuple(selection["size"]),
        score_threshold=threshold,
    )
    boxes, scores = detector.detect_arrays(image)
    classifier = LinearMarkingClassifier.load(args.classifier)
    markings = classify_crops(classifier, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes, scores)
    results = [
        {
            "box": list(m.box),
            "marking": m.label,
            "detection_score": m.detection_score,
            "classification_margin": m.classification_margin,
            "spatial_evidence": classify_ownership(m.box, (w, h), bounds),
        }
        for m in markings
    ]
    # Even when bounds are supplied, this is a descriptive offline observation.
    # It does not establish which traffic signal governs a vehicle's movement.
    summary = resolve_evidence(
        markings, (w, h), bounds, det_threshold=threshold, margin_threshold=margin
    )
    output = {
        "scope": "Offline road-marking inspection only; not a traffic signal or driving decision",
        "human_labelled_bounds": bounds is not None,
        "detections": results,
        **summary,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "markings.json").write_text(json.dumps(output, indent=2))
    for row in results:
        x1, y1, x2, y2 = map(round, row["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 180, 0), 2)
        text = row["marking"] if row["classification_margin"] >= margin else "UNKNOWN"
        cv2.putText(
            image,
            text,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 0),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        "OFFLINE RESEARCH - NOT A DRIVING DECISION",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(args.output / "markings.jpg"), image):
        raise OSError("Output image could not be written")


if __name__ == "__main__":
    main()
