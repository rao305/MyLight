"""Export the trained ego-lane CNN to static-shape ONNX FP32 and check parity.

Writes ego_lane_cnn.onnx and ego_lane_cnn.json (class order, temperature,
per-class thresholds and smoothing window taken from the CV calibration
summary for the chosen run).

Usage:
    python training/export_ego_lane_cnn.py --ckpt runs/x/final.pt \
        --cv-summary training/artifacts/ego_lane/cnn_cv_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch

from mylight.association.ego_lane_model import (
    CNN_CLASSES,
    DEFAULT_ONNX,
    INPUT_H,
    INPUT_W,
    OnnxEgoLaneModel,
    build_torch_model,
    to_input,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cv-summary", required=True)
    ap.add_argument("--run", default=None, help="config name in the CV summary (default: chosen)")
    ap.add_argument("--window", type=int, default=None, help="override smoothing window")
    ap.add_argument("--out", default=DEFAULT_ONNX)
    ap.add_argument("--parity-images", default="/workspace/mylight-data/ego_lane_cnn/images")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_torch_model(ck["backbone"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    cv = json.load(open(args.cv_summary))
    run = args.run or cv["chosen"]
    cfg = next(c for c in cv["configs"] if c["run"] == run)
    window = args.window or cfg["best_window"]
    w = cfg["windows"][str(window)]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    size = tuple(ck["config"].get("size_wh") or (INPUT_W, INPUT_H))
    dummy = torch.zeros(1, 3, size[1], size[0])
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    meta = {
        "classes": list(CNN_CLASSES),
        "backbone": ck["backbone"],
        "input_size_wh": list(size),
        "input": "float32 RGB NCHW in [0, 1], whole frame resized with INTER_AREA",
        "temperature": cfg["temperature"],
        "class_thresholds": w["class_thresholds"],
        "smooth_window": window,
        "calibration": "temperature (NLL) and thresholds chosen on out-of-fold "
        "predictions from 5-fold location-clustered CV inside the training pool",
        "cv_run": run,
        "train_config": {k: v for k, v in ck["config"].items() if k not in ("pack", "out")},
    }
    meta_path = os.path.splitext(args.out)[0] + ".json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    files = sorted(glob.glob(os.path.join(args.parity_images, "*.jpg")))[::150][:32]
    onnx_model = OnnxEgoLaneModel(args.out, meta)
    diffs, agree = [], 0
    for fpath in files:
        img = cv2.imread(fpath)
        with torch.no_grad():
            pt = model(torch.from_numpy(to_input(img, size))).numpy()[0]
        ox = onnx_model.logits(img)
        diffs.append(float(np.abs(pt - ox).max()))
        agree += int(pt.argmax() == ox.argmax())
    parity = {
        "images": len(files),
        "max_abs_logit_diff": max(diffs),
        "argmax_agreement": f"{agree}/{len(files)}",
    }
    meta["parity"] = parity
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(parity), os.path.getsize(args.out) / 1e6, "MB")


if __name__ == "__main__":
    main()
