"""Compare detector checkpoints on an unchanged, evenly spaced LISA clip sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from mylight.datasets import lisa_frames, resolve_lisa
from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector, onnx_backend


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lisa-root", required=True)
    p.add_argument("--models", required=True, nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frames-per-clip", default=100, type=int)
    a = p.parse_args()
    clips = defaultdict(list)
    for frame in lisa_frames([a.lisa_root])["test"]:
        clips[frame["group"]].append(frame)
    rows = []
    for _group, frames in sorted(clips.items()):
        ids = np.linspace(0, len(frames) - 1, min(a.frames_per_clip, len(frames))).astype(int)
        rows.extend(frames[i] for i in ids)
    data = []
    for frame in rows:
        im = cv2.imread(frame["src"])
        resolve_lisa(frame, im.shape[1], im.shape[0])
        data.append((im, frame))
    report = {
        "scope": "Previously inspected original LISA test clips, evenly spaced sample; "
        "regression check, not new heldout benchmark",
        "threshold": 0.4,
        "iou": 0.5,
        "clips": {k: sum(r["group"] == k for r in rows) for k in clips},
        "models": {},
    }
    for model in a.models:
        det = SignalHeadDetector(
            onnx_backend(str(model), threads=4), score_threshold=0.05, upper_fraction=1.0
        )
        groups = defaultdict(DetectionAccumulator)
        for im, r in data:
            boxes, scores = det.detect_arrays(im)
            gt = np.asarray(r["boxes"]).reshape(-1, 4)
            for k in ("all", r["group"]):
                groups[k].add(boxes, scores, gt)
        report["models"][model.name] = {
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "metrics": {k: a.summary(0.4) for k, a in groups.items()},
        }
        a.out.write_text(json.dumps(report, indent=2) + "\n")
        print(model.name, {k: v.summary(0.4)["overall"] for k, v in groups.items()}, flush=True)


if __name__ == "__main__":
    main()
