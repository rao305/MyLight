"""Offline comparison of a pretrained detector against original research data.

The previous evaluation is a diagnostic set, not a new independent test.
Keep model/threshold choice on dev; do not label teacher outputs ground truth.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from mylight.perception.det_metrics import DetectionAccumulator, missed_box_diagnostic
from mylight.perception.detector import merge_tile_detections, upper_tiles


def evaluate(root, rows, predict, threshold=None):
    groups = defaultdict(DetectionAccumulator)
    raw = []
    for i, row in enumerate(rows):
        image = cv2.imread(str(root / "images" / row["path"]))
        if image is None:
            raise FileNotFoundError(row["path"])
        gt = np.array(row["boxes"], dtype=np.float32).reshape(-1, 4)
        start = time.monotonic()
        boxes, scores = predict(image)
        elapsed = time.monotonic() - start
        for key in (row["domain"], row["domain"] + "/" + row["timeofday"]):
            groups[key].add(boxes, scores, gt)
        raw.append((row, gt, boxes, scores, elapsed))
        if (i + 1) % 50 == 0:
            print("EVAL", i + 1, "/", len(rows), flush=True)
    if threshold is None:
        options = []
        for t in np.linspace(0.05, 0.95, 19):
            metrics = [groups[d].summary(float(t))["overall"] for d in ("bdd", "lisa")]
            ok = min(x["precision"] for x in metrics) >= 0.65
            options.append((ok, sum(x["f1"] for x in metrics) / 2, float(t)))
        floor, _, threshold = max(options)
    else:
        floor = None
    diagnoses = Counter()
    latencies = []
    for row, gt, boxes, scores, elapsed in raw:
        latencies.append(elapsed * 1000)
        active = scores >= threshold
        from mylight.perception.det_metrics import match_by_score

        matched = set(match_by_score(boxes[active], scores[active], gt))
        for j, box in enumerate(gt):
            if j not in matched:
                diag = missed_box_diagnostic(box, boxes, scores, threshold)
                diagnoses[row["domain"] + "/" + diag["reason"]] += 1
    return {
        "threshold": threshold,
        "dev_precision_floor_met": floor,
        "metrics": {g: acc.summary(threshold) for g, acc in groups.items()},
        "fixed_0.4": {g: acc.summary(0.4) for g, acc in groups.items()},
        "miss_reasons": dict(diagnoses),
        "p50_ms": float(np.median(latencies)),
        "p95_ms": float(np.quantile(latencies, 0.95)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=["rfdetr", "fasterrcnn"], required=True)
    a = p.parse_args()
    if a.model == "rfdetr":
        from PIL import Image
        from rfdetr import RFDETRLarge

        model = RFDETRLarge()

        def infer(im):
            det = model.predict(
                Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), threshold=0.01
            )
            # Official COCO sparse category ID 10 = traffic light. Confirm via class metadata.
            names = det.data.get("class_name")
            keep = (
                np.array([str(x).lower() == "traffic light" for x in names], dtype=bool)
                if names is not None
                else det.class_id == 10
            )
            return det.xyxy[keep], det.confidence[keep]
    else:
        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        traffic_id = weights.meta["categories"].index("traffic light")
        model = (
            fasterrcnn_resnet50_fpn_v2(
                weights=weights, box_score_thresh=0.01, box_detections_per_img=300
            )
            .cuda()
            .eval()
        )

        @torch.inference_mode()
        def infer(im):
            tensor = (
                torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)))
                .cuda()
                .float()
                / 255
            )
            output = model([tensor])[0]
            keep = output["labels"] == traffic_id
            return output["boxes"][keep].cpu().numpy(), output["scores"][keep].cpu().numpy()

    def tiled(im):
        h, w = im.shape[:2]
        tiles = upper_tiles(w, h, tile_w=640, tile_h=640, upper_fraction=1.0, min_overlap=96)
        raw = [infer(im[t.y0 : t.y0 + t.height, t.x0 : t.x0 + t.width]) for t in tiles]
        return merge_tile_detections(raw, tiles, w, h)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    dev = json.loads((a.pack / "dev.json").read_text())
    old_test = json.loads((a.pack / "heldout.json").read_text())
    report = {
        "model": a.model,
        "scope": (
            "offline diagnostic rerun on previous mixed-domain test; not new independent holdout"
        ),
        "variants": {},
    }
    for key, fn in (("full", infer), ("tiled", tiled)):
        print("DEV", key, flush=True)
        v = evaluate(a.pack, dev, fn)
        print(
            "DEV RESULT",
            key,
            v["threshold"],
            {d: v["metrics"][d]["overall"] for d in ("bdd", "lisa")},
            flush=True,
        )
        report["variants"][key] = {"dev": v}
        a.out.write_text(json.dumps(report, indent=2))
    best = max(
        report["variants"],
        key=lambda k: (
            report["variants"][k]["dev"]["dev_precision_floor_met"],
            sum(
                report["variants"][k]["dev"]["metrics"][d]["overall"]["f1"] for d in ("bdd", "lisa")
            )
            / 2,
        ),
    )
    report["selected_variant"] = best
    print("DIAGNOSTIC", best, flush=True)
    report["diagnostic"] = evaluate(
        a.pack,
        old_test,
        infer if best == "full" else tiled,
        report["variants"][best]["dev"]["threshold"],
    )
    a.out.write_text(json.dumps(report, indent=2))
    print("DONE", a.model, flush=True)


if __name__ == "__main__":
    main()
