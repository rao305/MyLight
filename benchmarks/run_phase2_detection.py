"""Phase 2 detection evaluation on held-out data.

1. Exports the trained detector to static-shape ONNX (FP32) for both modes.
2. Chooses a score threshold per mode on the OpenLane-V2 val split (max F1).
3. Evaluates full_frame and tiled_upper on the frozen OpenLane-V2 held-out
   split (IoU 0.5): precision/recall/F1/AP overall and by box width, plus
   subgroups (frame brightness, signal density), CPU latency, and failure
   examples.
4. Evaluates both modes on the Bosch test bag and the LISA test clips
   (whole-frame tiling, since those cameras are mounted differently), giving
   day/night results from LISA.

Detections at the chosen thresholds are cached for the Phase 3 evaluation.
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
import torch

from mylight.datasets import bosch_frames, lisa_frames, olv2_frames, resolve_lisa
from mylight.perception.det_metrics import SIZE_BINS, DetectionAccumulator, missed_box_diagnostic
from mylight.perception.detector import SignalHeadDetector, onnx_backend
from mylight.perception.detector_model import SignalHeadNet, export_onnx

MODES = ("full_frame", "tiled_upper")
PHASE1_RECALL = {"tp": 83, "gt": 2071, "recall": 0.040}


def latency(values: list[float]) -> dict:
    v = np.asarray(values)
    return {
        "frames": len(v),
        "p50_ms": round(float(np.percentile(v, 50)), 1),
        "p95_ms": round(float(np.percentile(v, 95)), 1),
        "mean_ms": round(float(v.mean()), 1),
    }


def run(detector, frames, need_latency=False):
    out = []
    lat = []
    for f in frames:
        img = cv2.imread(f["src"])
        if f["source"] == "lisa" and "yolo" in f:
            resolve_lisa(f, img.shape[1], img.shape[0])
        t = time.perf_counter()
        boxes, scores = detector.detect_arrays(img)
        lat.append((time.perf_counter() - t) * 1000)
        luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[: int(img.shape[0] * 0.65)].mean())
        out.append({"boxes": boxes, "scores": scores, "luma": luma})
    return out, lat


def best_threshold(frames, results) -> tuple[float, list[dict]]:
    sweep = []
    for thr in np.round(np.arange(0.05, 0.9, 0.05), 2):
        acc = DetectionAccumulator()
        for f, r in zip(frames, results, strict=True):
            keep = r["scores"] >= thr
            acc.add(r["boxes"][keep], r["scores"][keep], np.array(f["boxes"]).reshape(-1, 4))
        o = acc.summary()["overall"]
        sweep.append({"threshold": float(thr), **{k: o[k] for k in ("precision", "recall", "f1")}})
    best = max(sweep, key=lambda s: s["f1"])
    return best["threshold"], sweep


def evaluate(frames, results, thr, extra_bins=True) -> dict:
    acc = DetectionAccumulator()
    groups: dict[str, DetectionAccumulator] = defaultdict(DetectionAccumulator)
    shorter = {b[0]: [0, 0] for b in SIZE_BINS}
    misses = []
    miss_reasons = Counter()
    for f, r in zip(frames, results, strict=True):
        gt = np.array(f["boxes"], np.float64).reshape(-1, 4)
        keep = r["scores"] >= 0.05
        m = acc.add(r["boxes"][keep], r["scores"][keep], gt)
        bright = "dark (upper-frame mean luma < 80)" if r["luma"] < 80 else "bright (luma >= 80)"
        dense = "dense (>= 4 lights)" if len(gt) >= 4 else "sparse (1-3 lights)"
        for key in (bright, dense, f"group {f['group']}" if not extra_bins else None):
            if key:
                groups[key].add(r["boxes"][keep], r["scores"][keep], gt)
        hit = set(m[(m >= 0) & (r["scores"][keep] >= thr)].tolist())
        for j, g in enumerate(gt):
            side = min(g[2] - g[0], g[3] - g[1])
            name = "<16" if side < 16 else "16-32" if side < 32 else ">=32"
            shorter[name][1] += 1
            shorter[name][0] += int(j in hit)
            if j not in hit:
                diagnostic = missed_box_diagnostic(g, r["boxes"][keep], r["scores"][keep], thr)
                miss_reasons[diagnostic["reason"]] += 1
                misses.append(
                    {
                        "frame": f["rel"],
                        "box": [round(float(v), 1) for v in g],
                        "width": round(float(g[2] - g[0]), 1),
                        **diagnostic,
                    }
                )
    s = acc.summary(threshold=thr)
    s["recall_by_shorter_side (Phase 1 bins)"] = {
        k: {"tp": v[0], "gt": v[1], "recall": round(v[0] / v[1], 4) if v[1] else None}
        for k, v in shorter.items()
    }
    s["subgroups"] = {k: g.summary(threshold=thr)["overall"] for k, g in sorted(groups.items())}
    miss_w = np.array([m["width"] for m in misses]) if misses else np.zeros(0)
    s["missed_examples"] = {
        "total_missed": len(misses),
        "reason_counts": dict(miss_reasons),
        "width_p50": round(float(np.median(miss_w)), 1) if len(miss_w) else None,
        "with_nearby_box_iou_0.1_to_0.5": int(sum(0.1 <= m["best_iou"] < 0.5 for m in misses)),
        "examples": sorted(misses, key=lambda m: m["width"])[:: max(1, len(misses) // 12)][:12],
    }
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="training/artifacts/detector/detector_best.pt")
    ap.add_argument("--onnx-dir", default="training/artifacts/onnx")
    ap.add_argument("--cache", default="/workspace/mylight-data/p23_eval/detections.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--bosch-dir", default="/workspace/mylight-data/bosch")
    ap.add_argument("--lisa-root", default="/workspace/mylight-data/lisa/raw")
    ap.add_argument("--limit", type=int, default=0, help="frames per set (quick runs)")
    ap.add_argument("--out", default="benchmarks/results/phase2_detection.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    net = SignalHeadNet(pretrained=False)
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    net.eval()
    os.makedirs(args.onnx_dir, exist_ok=True)
    paths = {
        "tiled_upper": os.path.join(args.onnx_dir, "detector_tiles4_736x832_fp32.onnx"),
        "full_frame": os.path.join(args.onnx_dir, "detector_full_1024x800_fp32.onnx"),
    }
    export_onnx(net, paths["tiled_upper"], 4, 736, 832)
    export_onnx(net, paths["full_frame"], 1, 1024, 800)

    def lim(x):
        return x[: args.limit] if args.limit else x

    val = lim(olv2_frames(args.manifest, "val", args.olv2_root, args.av2_root))
    held = lim(olv2_frames(args.manifest, "heldout", args.olv2_root, args.av2_root))
    bosch_test = lim(bosch_frames(args.bosch_dir)["test"])
    lisa_test = lim(lisa_frames([args.lisa_root])["test"])
    report = {
        "detector": "MobileNetV3-Large FPN, stride-4 centre heatmap, 1 class (traffic_light)",
        "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 3),
        "onnx": {k: os.path.basename(v) for k, v in paths.items()},
        "protocol": "IoU 0.5 greedy one-to-one matching by score; AP all-point interpolated; "
        "score threshold per mode chosen by max F1 on the OpenLane-V2 val split",
        "cpu": {
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "threads": args.threads,
            "runtime": "onnxruntime CPUExecutionProvider",
        },
        "phase1_ssdlite_heldout_recall": PHASE1_RECALL,
        "modes": {},
    }
    cache = {}
    for mode in MODES:
        backend = onnx_backend(paths[mode], threads=args.threads)
        probe = SignalHeadDetector(backend, mode=mode, score_threshold=0.05)
        val_res, _ = run(probe, val)
        thr, sweep = best_threshold(val, val_res)
        held_res, lat = run(probe, held)
        entry = {
            "score_threshold_from_val": thr,
            "val_sweep": sweep,
            "openlane_v2_heldout": evaluate(held, held_res, thr),
            "latency": latency(lat[3:]),
        }
        other = {}
        for name, frames in (("bosch_test", bosch_test), ("lisa_test", lisa_test)):
            det = SignalHeadDetector(backend, mode=mode, score_threshold=0.05, upper_fraction=1.0)
            res, _ = run(det, frames)
            ev = evaluate(frames, res, thr, extra_bins=False)
            ev.pop("missed_examples")
            other[name] = ev
            cache[f"{mode}/{name}"] = [
                {
                    "frame": f["rel"],
                    "boxes": r["boxes"][r["scores"] >= thr].round(2).tolist(),
                    "scores": r["scores"][r["scores"] >= thr].round(4).tolist(),
                }
                for f, r in zip(frames, res, strict=True)
            ]
        entry.update(other)
        report["modes"][mode] = entry
        cache[f"{mode}/openlane_v2_heldout"] = [
            {
                "frame": f["rel"],
                "boxes": r["boxes"][r["scores"] >= thr].round(2).tolist(),
                "scores": r["scores"][r["scores"] >= thr].round(4).tolist(),
            }
            for f, r in zip(held, held_res, strict=True)
        ]
        o = entry["openlane_v2_heldout"]["overall"]
        print(mode, "thr", thr, o, entry["latency"], flush=True)
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    json.dump(cache, open(args.cache, "w"))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
