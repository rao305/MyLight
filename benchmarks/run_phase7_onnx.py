"""Phase 7: ONNX FP32/INT8 export, parity, accuracy delta and CPU profiling.

1. Exports the detector (tiled_upper graph, 4 x 736 x 832), the classifier
   (8 x 96 x 96) and the MLP association scorer to ONNX FP32.
2. Builds INT8 models with ONNX Runtime: static QDQ calibrated on val inputs,
   and dynamic INT8, for the detector and the classifier.
3. Checks PyTorch vs ONNX FP32 agreement and the FP32 vs INT8 accuracy delta on
   the frozen OpenLane-V2 held-out split.
4. Profiles the full pipeline per stage (p50/p95 ms), FPS and peak RSS on this
   CPU for FP32 and INT8, each in a fresh process.

Raspberry Pi 5 numbers are not measured here; see deploy/pi/.

Usage:
    python benchmarks/run_phase7_onnx.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import onnxruntime as ort

from mylight.datasets import olv2_frames
from mylight.inference.onnx_export import (
    export_association_mlp,
    export_classifier,
    export_detector,
    max_abs_diff,
    quantize_dynamic_int8,
    quantize_static_int8,
)
from mylight.perception.classifier import (
    crop_with_context,
    letterbox,
    onnx_classifier_backend,
    softmax,
    to_input,
)
from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector, extract_tiles, onnx_backend
from mylight.perception.labels import COLORS
from mylight.perception.taxonomy import BoundingBox

DET_THR = 0.40
COLOR_THR = 0.63
MAX_DROP = 0.01


def lat(values: list[float]) -> dict:
    v = np.asarray(values) * 1e3
    return {
        "p50": round(float(np.percentile(v, 50)), 2),
        "p95": round(float(np.percentile(v, 95)), 2),
    }


def time_session(path: str, batch: np.ndarray, n: int = 50, threads: int = 4) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for _ in range(5):
        sess.run(None, {name: batch})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {name: batch})
        ts.append(time.perf_counter() - t0)
    return lat(ts)


def crops_and_labels(frames: list[dict], limit_frames: int):
    canv, colors, widths = [], [], []
    for f in frames[:limit_frames]:
        img = cv2.imread(f["src"])
        for b, lab in zip(f["boxes"], f["labels"], strict=True):
            box = BoundingBox(*b)
            canv.append(letterbox(crop_with_context(img, box)))
            colors.append(str(COLORS[lab[0]]) if lab[0] >= 0 else "UNKNOWN")
            widths.append(box.width)
    return np.stack([to_input(c) for c in canv]), colors, widths


def classifier_probs(path: str, batch: np.ndarray):
    be = onnx_classifier_backend(path, threads=4)
    outs = [[], [], []]
    for s in range(0, len(batch), 64):
        c, sh, d = be(batch[s : s + 64])
        for k, x in enumerate((c, sh, d)):
            outs[k].append(softmax(x))
    return [np.concatenate(o) for o in outs]


def colour_metrics(probs: np.ndarray, colors: list[str]) -> dict:
    known = [i for i, c in enumerate(colors) if c in ("RED", "YELLOW", "GREEN")]
    answered = [
        i
        for i in known
        if probs[i].max() >= COLOR_THR and str(COLORS[int(probs[i].argmax())]) != "UNKNOWN"
    ]
    correct = [i for i in answered if str(COLORS[int(probs[i].argmax())]) == colors[i]]
    red_as_green = sum(
        1 for i in answered if colors[i] == "RED" and str(COLORS[int(probs[i].argmax())]) == "GREEN"
    )
    return {
        "known_colour_crops": len(known),
        "coverage": f"{len(answered)}/{len(known)}",
        "accuracy_at_coverage": f"{len(correct)}/{len(answered)}",
        "accuracy_value": round(len(correct) / len(answered), 4) if answered else None,
        "red_read_as_green": red_as_green,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="training/artifacts")
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--records", default="/workspace/mylight-data/p4/association_records.pkl")
    ap.add_argument("--latency-frames", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0, help="held-out frames for detector accuracy")
    ap.add_argument("--out", default="benchmarks/results/phase7_onnx_benchmark.json")
    args = ap.parse_args()
    onnx_dir = os.path.join(args.artifacts, "onnx")
    assoc_dir = os.path.join(args.artifacts, "association")
    det_fp32 = os.path.join(onnx_dir, "detector_tiles4_736x832_fp32.onnx")
    cls_fp32 = os.path.join(onnx_dir, "classifier_b8_96_fp32.onnx")
    paths = {
        "det_static": os.path.join(onnx_dir, "detector_tiles4_736x832_int8_static.onnx"),
        "det_static_pct": os.path.join(onnx_dir, "detector_tiles4_736x832_int8_static_pct.onnx"),
        "det_dynamic": os.path.join(onnx_dir, "detector_tiles4_736x832_int8_dynamic.onnx"),
        "cls_static": os.path.join(onnx_dir, "classifier_b8_96_int8_static.onnx"),
        "cls_static_pct": os.path.join(onnx_dir, "classifier_b8_96_int8_static_pct.onnx"),
        "cls_dynamic": os.path.join(onnx_dir, "classifier_b8_96_int8_dynamic.onnx"),
        "mlp_fp32": os.path.join(assoc_dir, "mlp_fp32.onnx"),
        "mlp_dynamic": os.path.join(assoc_dir, "mlp_int8_dynamic.onnx"),
    }
    out: dict = {
        "cpu": {
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "logical_cpus": os.cpu_count(),
            "onnxruntime": ort.__version__,
            "threads": 4,
        },
        "raspberry_pi_5": "not measured: no Pi hardware attached; use deploy/pi/",
    }

    # 1. export
    export_detector(f"{args.artifacts}/detector/detector_best.pt", det_fp32, 4, 736, 832)
    export_classifier(f"{args.artifacts}/classifier/classifier_best.pt", cls_fp32)
    export_association_mlp(os.path.join(assoc_dir, "mlp.npz"), paths["mlp_fp32"])
    quantize_dynamic_int8(paths["mlp_fp32"], paths["mlp_dynamic"])

    held = olv2_frames(args.manifest, "heldout", args.olv2_root, args.av2_root)
    val = olv2_frames(args.manifest, "val", args.olv2_root, args.av2_root)
    rng = np.random.default_rng(0)
    val_pick = [val[i] for i in rng.choice(len(val), 64, replace=False)]

    # 2. quantise (calibration on val only)
    det_probe = SignalHeadDetector(onnx_backend(det_fp32), "tiled_upper", DET_THR)
    calib_tiles = []
    for f in val_pick[:16]:
        img = cv2.imread(f["src"])
        calib_tiles.append(extract_tiles(img, det_probe.tiles_for(img.shape[1], img.shape[0])))
    quantize_static_int8(det_fp32, paths["det_static"], calib_tiles)
    # Histogram calibration keeps every activation in memory (about 3 GB per 4-tile
    # frame), so the percentile variant calibrates on the first 2 val frames only.
    quantize_static_int8(det_fp32, paths["det_static_pct"], calib_tiles[:2], method="percentile")
    quantize_dynamic_int8(det_fp32, paths["det_dynamic"])
    val_crops, _, _ = crops_and_labels(val_pick, 64)
    n = len(val_crops) // 8 * 8
    cls_batches = list(val_crops[:n].reshape(-1, 8, 3, 96, 96))
    quantize_static_int8(cls_fp32, paths["cls_static"], cls_batches)
    quantize_static_int8(cls_fp32, paths["cls_static_pct"], cls_batches, method="percentile")
    quantize_dynamic_int8(cls_fp32, paths["cls_dynamic"])
    out["quantisation"] = {
        "static": "ONNX Runtime quantize_static, QDQ, uint8 activations / int8 per-channel "
        "weights; MinMax calibration (static) or 99.99th percentile (static_pct)",
        "detector_calibration": f"{len(calib_tiles) * 4} upper-frame tiles from 16 val frames "
        "(static); first 8 tiles from 2 val frames (static_pct, memory bound)",
        "classifier_calibration": f"{n} val ground-truth crops",
        "dynamic": "ONNX Runtime quantize_dynamic, int8 weights",
        "model_size_mb": {
            k: round(os.path.getsize(p) / 1e6, 2)
            for k, p in {"det_fp32": det_fp32, "cls_fp32": cls_fp32, **paths}.items()
        },
    }

    # 3a. PyTorch vs ONNX FP32 parity
    import torch

    from mylight.perception.classifier_model import MultiHeadSignalNet, torch_classifier_backend
    from mylight.perception.detector_model import SignalHeadNet, torch_backend

    torch.set_num_threads(4)
    net = SignalHeadNet(pretrained=False)
    net.load_state_dict(
        torch.load(f"{args.artifacts}/detector/detector_best.pt", map_location="cpu")
    )
    t_det = torch_backend(net.eval())
    o_det = onnx_backend(det_fp32, 4)
    d_peaks = d_reg = 0.0
    agree = total = 0
    for f in held[:: max(1, len(held) // 16)][:16]:
        img = cv2.imread(f["src"])
        tiles = extract_tiles(img, det_probe.tiles_for(img.shape[1], img.shape[0]))
        tp, tr = t_det(tiles)
        op, orr = o_det(tiles)
        d_peaks, d_reg = max(d_peaks, max_abs_diff(tp, op)), max(d_reg, max_abs_diff(tr, orr))
        a = SignalHeadDetector(t_det, "tiled_upper", DET_THR).detect(img)
        b = SignalHeadDetector(o_det, "tiled_upper", DET_THR).detect(img)
        total += max(len(a), len(b))
        agree += sum(1 for x in a if any(x.box.iou(y.box) >= 0.99 for y in b))
    cnet = MultiHeadSignalNet(pretrained=False)
    cnet.load_state_dict(
        torch.load(f"{args.artifacts}/classifier/classifier_best.pt", map_location="cpu")
    )
    held_crops, held_colors, _ = crops_and_labels(held, len(held))
    tc = torch_classifier_backend(cnet.eval())
    t_probs = [[], [], []]
    for s in range(0, len(held_crops), 64):
        for k, x in enumerate(tc(held_crops[s : s + 64])):
            t_probs[k].append(softmax(x))
    t_probs = [np.concatenate(x) for x in t_probs]
    o_probs = classifier_probs(cls_fp32, held_crops)
    out["parity_pytorch_vs_onnx_fp32"] = {
        "detector": {
            "frames": 16,
            "max_abs_diff_peaks": d_peaks,
            "max_abs_diff_reg": d_reg,
            "detections_matched_iou_0.99": f"{agree}/{total}",
        },
        "classifier": {
            "crops": len(held_crops),
            "max_abs_prob_diff": max(
                max_abs_diff(a, b) for a, b in zip(t_probs, o_probs, strict=True)
            ),
            "argmax_agreement": {
                h: round(float((a.argmax(1) == b.argmax(1)).mean()), 5)
                for h, a, b in zip(("color", "shape", "direction"), t_probs, o_probs, strict=True)
            },
        },
    }
    print("parity", json.dumps(out["parity_pytorch_vs_onnx_fp32"]), flush=True)

    # 3b. classifier FP32 vs INT8 on held-out ground-truth crops
    cls_res = {"fp32": colour_metrics(o_probs[0], held_colors)}
    for key in ("cls_static", "cls_static_pct", "cls_dynamic"):
        p = classifier_probs(paths[key], held_crops)
        cls_res[key] = colour_metrics(p[0], held_colors)
        cls_res[key]["argmax_agreement_vs_fp32"] = {
            h: round(float((a.argmax(1) == b.argmax(1)).mean()), 5)
            for h, a, b in zip(("color", "shape", "direction"), o_probs, p, strict=True)
        }
        cls_res[key]["max_abs_prob_diff_vs_fp32"] = round(max_abs_diff(o_probs[0], p[0]), 4)
    out["classifier_heldout_gt_crops"] = cls_res
    print("classifier", json.dumps(cls_res), flush=True)

    # 3c. detector FP32 vs INT8 on held-out frames (one decode per frame)
    dets = {
        k: SignalHeadDetector(onnx_backend(p, 4), "tiled_upper", 0.05)
        for k, p in (
            ("fp32", det_fp32),
            ("det_static", paths["det_static"]),
            ("det_static_pct", paths["det_static_pct"]),
            ("det_dynamic", paths["det_dynamic"]),
        )
    }
    accs = {k: DetectionAccumulator() for k in dets}
    times = {k: [] for k in dets}
    frames = held[: args.limit] if args.limit else held
    for f in frames:
        img = cv2.imread(f["src"])
        gt = np.array(f["boxes"], np.float64).reshape(-1, 4)
        for k, d in dets.items():
            t0 = time.perf_counter()
            boxes, scores = d.detect_arrays(img)
            times[k].append(time.perf_counter() - t0)
            accs[k].add(boxes, scores, gt)
    out["detector_heldout"] = {
        k: {
            "frames": len(frames),
            "score_threshold": DET_THR,
            **{name: v for name, v in accs[k].summary(threshold=DET_THR).items()},
            "latency_ms_per_frame": lat(times[k][3:]),
        }
        for k in dets
    }
    print(
        "detector",
        json.dumps({k: v["overall"] for k, v in out["detector_heldout"].items()}),
        flush=True,
    )

    # 3d. association MLP parity
    from mylight.association.evaluate import run_learned, score_records
    from mylight.association.learned import MLPPairScorer, OnnxPairScorer, load_association

    with open(args.records, "rb") as fh:
        held_recs = [r for r in pickle.load(fh) if r["split"] == "heldout"]
    mlp = load_association(assoc_dir, "mlp")
    np_scores = score_records(held_recs, "end_to_end", mlp.scorer)
    ox32 = score_records(held_recs, "end_to_end", OnnxPairScorer(paths["mlp_fp32"]))
    ox8 = score_records(held_recs, "end_to_end", OnnxPairScorer(paths["mlp_dynamic"]))
    flat = lambda s: np.concatenate([x[3] for x in s if len(x[3])])  # noqa: E731
    q = {
        name: run_learned(s, mlp.thresholds)["query"]
        for name, s in (("numpy", np_scores), ("onnx_fp32", ox32), ("onnx_int8_dynamic", ox8))
    }
    out["association_mlp"] = {
        "pairs": int(len(flat(np_scores))),
        "max_abs_prob_diff_onnx_fp32_vs_numpy": max_abs_diff(flat(np_scores), flat(ox32)),
        "max_abs_prob_diff_onnx_int8_vs_numpy": max_abs_diff(flat(np_scores), flat(ox8)),
        "end_to_end_query_metrics": {
            k: {
                "coverage": v["coverage"],
                "accuracy_at_coverage": v["accuracy_at_coverage"],
                "wrong_lane_green_events": v["wrong_lane_green_events"],
            }
            for k, v in q.items()
        },
        "note": "the HGB scorer chosen on val runs through scikit-learn; the MLP is the "
        "exportable alternative",
    }
    assert isinstance(mlp.scorer, MLPPairScorer)

    # 3e. standalone model latency
    tiles = calib_tiles[0]
    crops8 = val_crops[:8]
    out["model_latency_ms"] = {
        "detector_batch4_tiles": {
            "fp32": time_session(det_fp32, tiles),
            **{
                k: time_session(paths[k], tiles)
                for k in ("det_static", "det_static_pct", "det_dynamic")
            },
        },
        "classifier_batch8": {
            "fp32": time_session(cls_fp32, crops8),
            **{
                k: time_session(paths[k], crops8)
                for k in ("cls_static", "cls_static_pct", "cls_dynamic")
            },
        },
    }
    print("model latency", json.dumps(out["model_latency_ms"]), flush=True)

    # Choose per model: the most accurate INT8 variant, used only if it stays within
    # MAX_DROP of FP32 on held-out data; otherwise that model stays FP32 in the
    # "int8" pipeline (mixed precision).
    det_ap = {k: out["detector_heldout"][k]["overall"]["ap50"] for k in dets}
    cls_acc = {k: cls_res[k]["accuracy_value"] for k in cls_res}
    det_pick = max(("det_static", "det_static_pct", "det_dynamic"), key=lambda k: det_ap[k])
    cls_pick = max(("cls_static", "cls_static_pct", "cls_dynamic"), key=lambda k: cls_acc[k])
    use_det = det_ap["fp32"] - det_ap[det_pick] <= MAX_DROP
    use_cls = cls_acc["fp32"] - cls_acc[cls_pick] <= MAX_DROP
    shutil.copy(
        paths[det_pick] if use_det else det_fp32,
        os.path.join(onnx_dir, "detector_tiles4_736x832_int8.onnx"),
    )
    shutil.copy(
        paths[cls_pick] if use_cls else cls_fp32,
        os.path.join(onnx_dir, "classifier_b8_96_int8.onnx"),
    )
    out["int8_pipeline"] = {
        "detector": det_pick if use_det else "fp32 (best INT8 variant lost too much accuracy)",
        "classifier": cls_pick if use_cls else "fp32 (best INT8 variant lost too much accuracy)",
        "rule": f"most accurate INT8 variant, used only if held-out AP@0.5 (detector) or "
        f"colour accuracy (classifier) drops by at most {MAX_DROP}",
        "detector_ap50": det_ap,
        "classifier_colour_accuracy": cls_acc,
    }

    # 4. full pipeline per stage, fresh process per precision
    tmp = tempfile.mkdtemp(prefix="mylight_frames_")
    for f in held[: args.latency_frames]:
        os.symlink(f["src"], os.path.join(tmp, os.path.basename(f["src"])))
    out["pipeline"] = {}
    for precision in ("fp32", "int8"):
        cmd = [
            sys.executable,
            "-m",
            "mylight.cli",
            "benchmark",
            "--precision",
            precision,
            "--input",
            tmp,
            "--frames",
            str(args.latency_frames - 5),
            "--warmup",
            "5",
            "--artifacts",
            args.artifacts,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out["pipeline"][precision] = json.loads(res.stdout)
        print(precision, res.stdout, flush=True)
    shutil.rmtree(tmp)
    out["pipeline"]["frames_source"] = (
        f"first {args.latency_frames} OpenLane-V2 held-out frames (1550x2048), "
        "image decode excluded, 5 warm-up frames"
    )
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
