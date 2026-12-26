"""Offline detection-only domain-shift pilot on the frozen BDD screening queue.

BDD traffic-light annotations do not establish governing lane, colour accuracy,
or driving safety. Evaluate head boxes with unchanged existing thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector, onnx_backend


def ground_truth(row: dict, width: int, height: int) -> np.ndarray:
    boxes = []
    for d in (row.get("detections") or {}).get("detections", []):
        if d.get("label") == "traffic light":
            x, y, w, h = d["bounding_box"]
            boxes.append([x * width, y * height, (x + w) * width, (y + h) * height])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    source = a.metadata.read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest["metadata_sha256"]:
        raise ValueError("Metadata hash differs from frozen pilot")
    lookup = {r["filepath"]: r for r in json.loads(source)["samples"]}
    configs = {
        "full_frame": ("detector_full_1024x800_fp32.onnx", 0.35),
        "tiled_upper": ("detector_tiles4_736x832_fp32.onnx", 0.40),
    }
    result = {
        "scope": "Detection-only exploratory BDD100K screening queue; no lane association labels",
        "iou": 0.5,
        "frames": len(manifest["selected"]),
        "threads": 4,
        "modes": {},
    }
    for mode, (name, threshold) in configs.items():
        model = a.artifacts / name
        detector = SignalHeadDetector(
            onnx_backend(str(model), threads=4), mode=mode, score_threshold=threshold
        )
        groups = defaultdict(DetectionAccumulator)
        timings = []
        for r in manifest["selected"]:
            image = a.images / (r["id"] + ".jpg")
            if hashlib.sha256(image.read_bytes()).hexdigest() != r["image_sha256"]:
                raise ValueError(f"Frozen image hash differs: {r['id']}")
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Unreadable image: {r['id']}")
            h, w = img.shape[:2]
            gt = ground_truth(lookup[r["path"]], w, h)
            t = time.perf_counter()
            pred, scores = detector.detect_arrays(img)
            timings.append((time.perf_counter() - t) * 1000)
            for g in ("all", r["time"]):
                groups[g].add(pred, scores, gt)
        result["modes"][mode] = {
            "threshold": threshold,
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "metrics": {g: acc.summary(threshold) for g, acc in groups.items()},
            "p50_ms": round(float(np.median(timings)), 1),
            "p95_ms": round(float(np.percentile(timings, 95)), 1),
        }
        a.out.write_text(json.dumps(result, indent=2) + "\n")
        print(mode, result["modes"][mode]["metrics"]["all"]["overall"], flush=True)


if __name__ == "__main__":
    main()
