"""Phase 3 colour / shape / direction evaluation.

1. Exports the classifier to static-shape ONNX (batch 8) and checks PyTorch vs
   ONNX agreement on val crops.
2. Calibrates per-head confidence thresholds on the val crops only
   (OpenLane-V2 val, Bosch val bag, LISA val clips).
3. Evaluates the ONNX model with abstention on
   a. ground-truth crops: OpenLane-V2 held-out (colour), Bosch test bag and
      LISA test clips (colour, shape, direction);
   b. actual tiled_upper detector outputs from Phase 2 matched to ground
      truth at IoU 0.5 on the same held-out sets.
4. Reports confusion matrices, per-class precision/recall/F1 with counts,
   red-as-green and wrong-direction errors, abstention rate and accuracy at
   coverage, all also split by crop width.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import Counter

import cv2
import numpy as np
import torch

from mylight.datasets import bosch_frames, lisa_frames, olv2_frames, resolve_lisa
from mylight.perception.classifier import (
    MIN_READABLE_WIDTH,
    Thresholds,
    interpret,
    letterbox,
    onnx_classifier_backend,
    softmax,
    to_input,
)
from mylight.perception.classifier import crop_with_context as ctx_crop
from mylight.perception.classifier_model import (
    MultiHeadSignalNet,
    export_onnx,
    torch_classifier_backend,
)
from mylight.perception.det_metrics import match_by_score
from mylight.perception.labels import COLORS, DIRECTIONS, IGNORE, SHAPES
from mylight.perception.taxonomy import ArrowDirection, BoundingBox, SignalColor, SignalShape

KNOWN_COLORS = ("RED", "YELLOW", "GREEN", "OFF")
TURN_DIRS = ("LEFT", "RIGHT", "STRAIGHT", "U_TURN")
WIDTH_BINS = (("<15", 0, 15), ("15-30", 15, 30), (">=30", 30, 1e9))


def wbin(w: float) -> str:
    return next(n for n, lo, hi in WIDTH_BINS if lo <= w < hi)


def probs_for(backend, canvases: list[np.ndarray]):
    if not canvases:
        z = np.zeros((0, 1), np.float32)
        return z, z, z
    batch = np.stack([to_input(c) for c in canvases])
    c, s, d = backend(batch)
    return softmax(c), softmax(s), softmax(d)


def val_records(pack: str, backend) -> list[dict]:
    items = pickle.load(open(os.path.join(pack, "cls_val.pkl"), "rb"))
    canv, meta = [], []
    for it in items:
        img = cv2.imdecode(np.frombuffer(it["crop"], np.uint8), cv2.IMREAD_COLOR)
        box = BoundingBox(*it["box"])
        canv.append(letterbox(ctx_crop(img, box)))
        meta.append({"label": it["label"], "width": box.width, "source": it["source"]})
    cp, sp, dp = probs_for(backend, canv)
    for k, m in enumerate(meta):
        m.update(cp=cp[k], sp=sp[k], dp=dp[k])
    return meta


def pick_threshold(conf: np.ndarray, correct: np.ndarray, target: float) -> dict:
    grid = np.round(np.arange(0.3, 0.995, 0.01), 3)
    rows = []
    for t in grid:
        ans = conf >= t
        cov = ans.mean() if len(ans) else 0.0
        acc = correct[ans].mean() if ans.any() else 0.0
        rows.append((float(t), float(cov), float(acc)))
    ok = [r for r in rows if r[2] >= target and r[1] >= 0.5]
    fallback = [r for r in rows if r[1] >= 0.5] or rows
    t, cov, acc = ok[0] if ok else max(fallback, key=lambda r: r[2])
    return {
        "threshold": t,
        "val_coverage": round(cov, 4),
        "val_accuracy_at_coverage": round(acc, 4),
        "target_accuracy": target,
        "n": int(len(conf)),
    }


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def calibrate(val: list[dict]) -> tuple[Thresholds, dict]:
    lab = np.array([v["label"] for v in val])
    width = np.array([v["width"] for v in val])
    cp = np.stack([v["cp"] for v in val])
    sp = np.stack([v["sp"] for v in val])
    dp = np.stack([v["dp"] for v in val])
    unk = COLORS.index(SignalColor.UNKNOWN)
    m = (lab[:, 0] != IGNORE) & (lab[:, 0] != unk)
    color = pick_threshold(cp[m].max(1), cp[m].argmax(1) == lab[m, 0], 0.98)
    m = (lab[:, 1] != IGNORE) & (width >= MIN_READABLE_WIDTH)
    shape = pick_threshold(sp[m].max(1), sp[m].argmax(1) == lab[m, 1], 0.97)
    arrow = SHAPES.index(SignalShape.ARROW)
    m = (lab[:, 1] == arrow) & (lab[:, 2] != IGNORE) & (width >= MIN_READABLE_WIDTH)
    direction = pick_threshold(dp[m].max(1), dp[m].argmax(1) == lab[m, 2], 0.95)
    th = Thresholds(color["threshold"], shape["threshold"], direction["threshold"])
    return th, {
        "color": color,
        "shape": shape,
        "direction": direction,
        "rule": "smallest threshold reaching the target val accuracy with >= 50% coverage",
    }


def gt_crop_sets(args) -> dict[str, list[dict]]:
    sets = {
        "openlane_v2_heldout": olv2_frames(args.manifest, "heldout", args.olv2_root, args.av2_root),
        "bosch_test": bosch_frames(args.bosch_dir)["test"],
        "lisa_test": lisa_frames([args.lisa_root])["test"],
    }
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}
    return sets


def classify_frames(frames, backend, th, det_cache=None) -> tuple[list[dict], list[dict]]:
    """Returns (gt-crop records, detector-crop records)."""
    gt_recs, det_recs = [], []
    by_frame = {d["frame"]: d for d in det_cache} if det_cache else {}
    for f in frames:
        img = cv2.imread(f["src"])
        if "yolo" in f:
            resolve_lisa(f, img.shape[1], img.shape[0])
        gts = [BoundingBox(*b) for b in f["boxes"]]
        sel = [k for k, b in enumerate(gts) if b.width >= 3]
        canv = [letterbox(ctx_crop(img, gts[k])) for k in sel]
        cp, sp, dp = probs_for(backend, canv)
        for i, k in enumerate(sel):
            p = interpret(cp[i], sp[i], dp[i], gts[k].width, th)
            gt_recs.append(
                {"label": f["labels"][k], "width": gts[k].width, "pred": p, "group": f["group"]}
            )
        if f["rel"] in by_frame:
            d = by_frame[f["rel"]]
            pb = np.array(d["boxes"], np.float64).reshape(-1, 4)
            m = match_by_score(pb, np.array(d["scores"]), np.array(f["boxes"]).reshape(-1, 4), 0.5)
            idx = [i for i in range(len(pb)) if m[i] >= 0]
            boxes = [BoundingBox(*pb[i]) for i in idx]
            canv = [letterbox(ctx_crop(img, b)) for b in boxes]
            cp, sp, dp = probs_for(backend, canv)
            for j, i in enumerate(idx):
                p = interpret(cp[j], sp[j], dp[j], boxes[j].width, th)
                det_recs.append(
                    {
                        "label": f["labels"][m[i]],
                        "width": boxes[j].width,
                        "pred": p,
                        "group": f["group"],
                    }
                )
    return gt_recs, det_recs


def prf_table(gt: list[str], pred: list[str], classes) -> dict:
    out = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gt, pred, strict=True))
        n_pred = sum(p == c for p in pred)
        n_gt = sum(g == c for g in gt)
        prec = tp / n_pred if n_pred else None
        rec = tp / n_gt if n_gt else None
        f1 = 2 * tp / (n_pred + n_gt) if n_pred + n_gt else None
        out[c] = {
            "tp": tp,
            "predicted": n_pred,
            "support": n_gt,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4),
        }
    return out


def confusion(gt, pred, rows, cols) -> dict:
    c = Counter(zip(gt, pred, strict=True))
    return {
        "rows_gt": list(rows),
        "cols_pred": list(cols),
        "matrix": [[c[(r, k)] for k in cols] for r in rows],
    }


def head_report(recs: list[dict]) -> dict:
    out = {"crops": len(recs)}
    # colour
    col = [r for r in recs if r["label"][0] != IGNORE]
    gt_c = [COLORS[r["label"][0]].value for r in col]
    pr_c = [r["pred"].color.value for r in col]
    known = [i for i, g in enumerate(gt_c) if g in KNOWN_COLORS]
    kg, kp = [gt_c[i] for i in known], [pr_c[i] for i in known]
    answered = [i for i, p in enumerate(kp) if p != "UNKNOWN"]
    argmax_ok = sum(
        COLORS[int(np.argmax(list(col[i]["pred"].color_probs.values())))].value == gt_c[i]
        for i in known
    )
    color = {
        "confusion": confusion(gt_c, pr_c, [c.value for c in COLORS], [c.value for c in COLORS]),
        "per_class_known_gt": prf_table(kg, kp, KNOWN_COLORS),
        "known_gt_crops": len(kg),
        "answered": len(answered),
        "abstained": len(kg) - len(answered),
        "abstention_rate": round(1 - len(answered) / len(kg), 4) if kg else None,
        "accuracy_at_coverage": f"{sum(kp[i] == kg[i] for i in answered)}/{len(answered)}",
        "accuracy_at_coverage_value": round(
            sum(kp[i] == kg[i] for i in answered) / len(answered), 4
        )
        if answered
        else None,
        "argmax_accuracy_no_abstention": f"{argmax_ok}/{len(kg)}",
        "red_as_green": sum(g == "RED" and p == "GREEN" for g, p in zip(kg, kp, strict=True)),
        "green_as_red": sum(g == "GREEN" and p == "RED" for g, p in zip(kg, kp, strict=True)),
        "yellow_as_green": sum(g == "YELLOW" and p == "GREEN" for g, p in zip(kg, kp, strict=True)),
        "gt_unknown_predicted": dict(
            Counter(pr_c[i] for i, g in enumerate(gt_c) if g == "UNKNOWN")
        ),
        "by_width": {},
    }
    for name, lo, hi in WIDTH_BINS:
        idx = [i for i in known if lo <= col[i]["width"] < hi]
        ans = [i for i in idx if pr_c[i] != "UNKNOWN"]
        color["by_width"][name] = {
            "crops": len(idx),
            "answered": len(ans),
            "correct": sum(pr_c[i] == gt_c[i] for i in ans),
            "red_as_green": sum(gt_c[i] == "RED" and pr_c[i] == "GREEN" for i in idx),
        }
    out["color"] = color
    # shape
    sh = [r for r in recs if r["label"][1] != IGNORE]
    if sh:
        gs = [SHAPES[r["label"][1]].value for r in sh]
        ps = [r["pred"].shape.value for r in sh]
        ans = [i for i, p in enumerate(ps) if p != "UNKNOWN"]
        out["shape"] = {
            "confusion": confusion(
                gs, ps, [s.value for s in SHAPES], [s.value for s in SHAPES] + ["UNKNOWN"]
            ),
            "per_class": prf_table(gs, ps, [s.value for s in SHAPES]),
            "abstained": len(sh) - len(ans),
            "abstention_rate": round(1 - len(ans) / len(sh), 4),
            "accuracy_at_coverage": f"{sum(gs[i] == ps[i] for i in ans)}/{len(ans)}",
            "abstain_reasons": dict(
                Counter(
                    r["pred"].abstain_reasons.get("shape")
                    for r in sh
                    if "shape" in r["pred"].abstain_reasons
                )
            ),
        }
    # direction on ground-truth arrows
    arrow = SHAPES.index(SignalShape.ARROW)
    ar = [r for r in recs if r["label"][1] == arrow and r["label"][2] != IGNORE]
    if ar:
        gd = [DIRECTIONS[r["label"][2]].value for r in ar]
        pd = [r["pred"].direction.value for r in ar]
        reasons = Counter()
        for r in ar:
            if r["pred"].direction is ArrowDirection.UNKNOWN:
                why = r["pred"].abstain_reasons.get("direction")
                reasons[why or f"shape predicted {r['pred'].shape.value}"] += 1
        ans = [i for i, p in enumerate(pd) if p != "UNKNOWN"]
        dir_cols = [d.value for d in DIRECTIONS]
        out["direction_on_gt_arrows"] = {
            "confusion": confusion(
                gd, pd, [d.value for d in DIRECTIONS if d is not ArrowDirection.UNKNOWN], dir_cols
            ),
            "per_class": prf_table(
                gd, pd, [d.value for d in DIRECTIONS if d is not ArrowDirection.UNKNOWN]
            ),
            "gt_arrows": len(ar),
            "answered": len(ans),
            "abstention_rate": round(1 - len(ans) / len(ar), 4),
            "not_answered_reasons": dict(reasons),
            "accuracy_at_coverage": f"{sum(gd[i] == pd[i] for i in ans)}/{len(ans)}",
            "wrong_direction": sum(
                g in TURN_DIRS and p in TURN_DIRS and g != p for g, p in zip(gd, pd, strict=True)
            ),
            "by_width": {
                name: {
                    "arrows": sum(lo <= ar[i]["width"] < hi for i in range(len(ar))),
                    "answered": sum(lo <= ar[i]["width"] < hi for i in ans),
                    "correct": sum(lo <= ar[i]["width"] < hi and gd[i] == pd[i] for i in ans),
                }
                for name, lo, hi in WIDTH_BINS
            },
        }
        # circles must not be given a direction
        circ = [r for r in recs if r["label"][1] == SHAPES.index(SignalShape.CIRCLE)]
        out["circles_given_a_direction"] = sum(
            r["pred"].direction is not ArrowDirection.UNKNOWN for r in circ
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="training/artifacts/classifier/classifier_best.pt")
    ap.add_argument("--pack", default="/workspace/mylight-data/p23_pack")
    ap.add_argument("--onnx", default="training/artifacts/onnx/classifier_b8_96_fp32.onnx")
    ap.add_argument("--det-cache", default="/workspace/mylight-data/p23_eval/detections.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--bosch-dir", default="/workspace/mylight-data/bosch")
    ap.add_argument("--lisa-root", default="/workspace/mylight-data/lisa/raw")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="benchmarks/results/phase3_classification.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    net = MultiHeadSignalNet(pretrained=False)
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    net.eval()
    os.makedirs(os.path.dirname(args.onnx), exist_ok=True)
    export_onnx(net, args.onnx, batch=8)
    backend = onnx_classifier_backend(args.onnx, threads=args.threads)
    tback = torch_classifier_backend(net)

    val = val_records(args.pack, backend)
    th, calib = calibrate(val)
    print("thresholds", th, flush=True)

    # PyTorch vs ONNX agreement on val crops
    items = pickle.load(open(os.path.join(args.pack, "cls_val.pkl"), "rb"))[::10]
    batch = np.stack(
        [
            to_input(
                letterbox(
                    ctx_crop(
                        cv2.imdecode(np.frombuffer(it["crop"], np.uint8), 1),
                        BoundingBox(*it["box"]),
                    )
                )
            )
            for it in items
        ]
    )
    o, t = backend(batch), tback(batch)
    parity = {
        "crops": len(batch),
        "max_abs_prob_diff": float(
            max(np.abs(softmax(a) - softmax(b)).max() for a, b in zip(o, t, strict=True))
        ),
        "argmax_agreement": {
            h: float((a.argmax(1) == b.argmax(1)).mean())
            for h, a, b in zip(("color", "shape", "direction"), o, t, strict=True)
        },
    }
    lat = []
    for _ in range(50):
        s = time.perf_counter()
        backend(batch[:8])
        lat.append((time.perf_counter() - s) * 1000)

    cache = json.load(open(args.det_cache)) if os.path.exists(args.det_cache) else {}
    report = {
        "model": "torchvision mobilenet_v3_small (ImageNet weights) + 3 linear heads, "
        "96x96 letterboxed crops",
        "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 3),
        "thresholds": {
            "color": th.color,
            "shape": th.shape,
            "direction": th.direction,
            "min_readable_width_px": MIN_READABLE_WIDTH,
            "calibration_on_val": calib,
        },
        "onnx_parity": parity,
        "onnx_latency_batch8_ms": {
            "p50": round(float(np.percentile(lat, 50)), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
        },
        "gt_crops": {},
        "detector_crops": {},
    }
    for name, frames in gt_crop_sets(args).items():
        det = cache.get(f"tiled_upper/{name}")
        g, d = classify_frames(frames, backend, th, det)
        report["gt_crops"][name] = head_report(g)
        if name == "lisa_test":
            for clip in ("dayClip8", "nightClip5"):
                report["gt_crops"][f"lisa_test {clip}"] = head_report(
                    [r for r in g if r["group"] == clip]
                )
        if det is not None:
            report["detector_crops"][name] = head_report(d)
        c = report["gt_crops"][name]["color"]
        print(
            name,
            "colour acc@cov",
            c["accuracy_at_coverage"],
            "abst",
            c["abstention_rate"],
            "red->green",
            c["red_as_green"],
            flush=True,
        )
    json.dump(report, open(args.out, "w"), indent=1, default=_plain)


if __name__ == "__main__":
    main()
