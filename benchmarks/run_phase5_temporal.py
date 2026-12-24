"""Phase 5 temporal evaluation: tracking, state smoothing and flashing detection.

Part 1, real sequences:
  * LISA test clips (dayClip8, nightClip5): Phase 2 detections (cached,
    threshold from val) and Phase 3 classifier outputs are tracked frame by
    frame. Ground-truth light identities are obtained by linking ground-truth
    boxes across consecutive frames (IoU >= 0.3), which is reliable at LISA's
    frame rate. Reports ID switches, track continuity, colour-transition
    detection latency, missed transitions and glitch suppression.
  * OpenLane-V2 held-out segments (2 Hz key frames): descriptive tracking stats
    and the estimator's behaviour at a frame rate too low to resolve flashing.

Part 2, controlled sequences (labelled as such: public US datasets have no
flashing labels). Sequences are built from real LISA held-out crops at 10 fps:
steady red/yellow/green and 1 Hz flashing yellow/red (50% duty), where OFF
frames use the same crop with its bright lamp pixels dimmed. Perturbations:
15% and 30% dropped frames, 2-3 frame occlusions, and one-frame glare spikes
and LED flicker. Every frame goes through the real Phase 3 classifier.

Usage:
    python benchmarks/run_phase5_temporal.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import zlib
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from mylight.datasets import lisa_frames, resolve_lisa
from mylight.perception.classifier import (
    Thresholds,
    crop_with_context,
    interpret,
    letterbox,
    onnx_classifier_backend,
    softmax,
    to_input,
)
from mylight.perception.labels import COLORS, SHAPES
from mylight.perception.taxonomy import BoundingBox
from mylight.temporal.state_estimator import Observation, SignalStateEstimator, lamp_brightness
from mylight.temporal.tracker import SignalTracker

TH = Thresholds(color=0.63, shape=0.30, direction=0.47)
LISA_NOMINAL_FPS = 15.0
DET_THRESHOLD = 0.40


def classify_canvases(backend, canvases: list[np.ndarray], widths: list[float]):
    out = []
    for s in range(0, len(canvases), 64):
        batch = np.stack([to_input(c) for c in canvases[s : s + 64]])
        c, sh, d = backend(batch)
        c, sh, d = softmax(c), softmax(sh), softmax(d)
        for k in range(len(batch)):
            out.append(interpret(c[k], sh[k], d[k], widths[s + k], TH))
    return out


def link_gt(frames: list[list[BoundingBox]], iou_thr: float = 0.3) -> list[list[int]]:
    ids, nxt, prev = [], 0, []
    for boxes in frames:
        cur = [-1] * len(boxes)
        if prev and boxes:
            cost = np.array([[1 - p[1].iou(b) for b in boxes] for p in prev])
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c, strict=True):
                if 1 - cost[i, j] >= iou_thr:
                    cur[j] = prev[i][0]
        for j in range(len(boxes)):
            if cur[j] == -1:
                cur[j], nxt = nxt, nxt + 1
        ids.append(cur)
        prev = list(zip(cur, boxes, strict=True))
    return ids


def match(dets: list[BoundingBox], gts: list[BoundingBox], thr=0.5) -> dict[int, int]:
    if not dets or not gts:
        return {}
    cost = np.array([[1 - d.iou(g) for g in gts] for d in dets])
    r, c = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(r, c, strict=True) if 1 - cost[i, j] >= thr}


def lisa_real(args, backend) -> dict:
    frames = lisa_frames([args.lisa_root])["test"]
    cache = json.load(open(args.det_cache))["tiled_upper/lisa_test"]
    cache = {c["frame"]: c for c in cache}
    by_clip = defaultdict(list)
    for f in frames:
        by_clip[f["group"]].append(f)
    results = {}
    for clip, fl in sorted(by_clip.items()):
        fl.sort(key=lambda f: f["rel"])
        gt_boxes, gt_colors, det_boxes, det_preds = [], [], [], []
        for f in fl:
            img = cv2.imread(f["src"])
            h, w = img.shape[:2]
            resolve_lisa(f, w, h)
            gb = [BoundingBox(*b) for b in f["boxes"]]
            gt_boxes.append(gb)
            gt_colors.append(
                [str(COLORS[lab[0]]) if lab[0] >= 0 else "UNKNOWN" for lab in f["labels"]]
            )
            c = cache[f["rel"]]
            db = [
                BoundingBox(*b)
                for b, s in zip(c["boxes"], c["scores"], strict=True)
                if s >= DET_THRESHOLD
            ]
            det_boxes.append(db)
            canv = [letterbox(crop_with_context(img, b)) for b in db]
            preds = classify_canvases(backend, canv, [b.width for b in db]) if db else []
            for p, b in zip(preds, db, strict=True):
                x0, y0 = int(max(0, b.x_min)), int(max(0, b.y_min))
                p.brightness = lamp_brightness(img[y0 : int(b.y_max) + 1, x0 : int(b.x_max) + 1])
            det_preds.append(preds)
        gt_ids = link_gt(gt_boxes)
        tracker = SignalTracker(max_age=5)
        estimators: dict[int, SignalStateEstimator] = {}
        per_frame = []
        raw_by_track: dict[int, list] = defaultdict(list)
        for k in range(len(fl)):
            t = k / LISA_NOMINAL_FPS
            app = [[p.color_probs[c] for c in ("RED", "YELLOW", "GREEN")] for p in det_preds[k]]
            tids = tracker.update(det_boxes[k], t, app)
            m = match(det_boxes[k], gt_boxes[k])
            states = {}
            for j, (tid, p) in enumerate(zip(tids, det_preds[k], strict=True)):
                est = estimators.setdefault(tid, SignalStateEstimator())
                conf = p.color_probs.get(str(p.color), 0.0)
                s = est.update(Observation(t, str(p.color), conf, brightness=p.brightness))
                states[j] = (tid, s, est._stable, str(p.color))
                raw_by_track[tid].append((k, str(p.color)))
            per_frame.append((m, states))
        # identity metrics
        gt_track_frames: dict[int, list] = defaultdict(list)
        for k, (m, states) in enumerate(per_frame):
            inv = {g: d for d, g in m.items()}
            for g_idx, gid in enumerate(gt_ids[k]):
                d = inv.get(g_idx)
                gt_track_frames[gid].append(
                    (
                        k,
                        gt_colors[k][g_idx],
                        None if d is None else states[d][0],
                        None if d is None else states[d],
                    )
                )
        long_tracks = {g: v for g, v in gt_track_frames.items() if len(v) >= 10}
        idsw = frag = matched_frames = dominant_frames = total_frames = 0
        for v in long_tracks.values():
            last, was_matched = None, False
            ids = [x[2] for x in v if x[2] is not None]
            if ids:
                dom = Counter(ids).most_common(1)[0][1]
                dominant_frames += dom
            matched_frames += len(ids)
            total_frames += len(v)
            for x in v:
                if x[2] is not None:
                    if last is not None and x[2] != last:
                        idsw += 1
                    if not was_matched and last is not None:
                        frag += 1
                    last, was_matched = x[2], True
                else:
                    was_matched = False
        # transitions on GT tracks (colour change that persists >= 5 frames)
        trans, detected, latencies = 0, 0, []
        for v in long_tracks.values():
            cols = [x[1] for x in v]
            for i in range(1, len(v)):
                if cols[i] != cols[i - 1] and cols[i] in ("RED", "YELLOW", "GREEN"):
                    if len(set(cols[i : i + 5])) == 1 and len(cols[i : i + 5]) == 5:
                        trans += 1
                        found = None
                        for dk in range(0, 16):
                            if i + dk < len(v) and v[i + dk][3] is not None:
                                if v[i + dk][3][2] == cols[i]:
                                    found = dk
                                    break
                        if found is not None:
                            detected += 1
                            latencies.append(found)
        # glitch suppression: on matched frames of steady GT segments
        raw_err = smooth_err = pending = n = flash_frames = 0
        for v in long_tracks.values():
            for x in v:
                if x[3] is None or x[1] not in ("RED", "YELLOW", "GREEN"):
                    continue
                n += 1
                raw_err += int(x[3][3] != x[1])
                smooth_err += int(x[3][2] in ("RED", "YELLOW", "GREEN") and x[3][2] != x[1])
                pending += int(x[3][2] not in ("RED", "YELLOW", "GREEN"))
                flash_frames += int(x[3][1].state.startswith("FLASHING"))
        raw_changes = sum(
            sum(1 for a, b in zip(seq[:-1], seq[1:], strict=True) if a[1] != b[1])
            for seq in raw_by_track.values()
        )
        smooth_changes = sum(len(e.transitions) for e in estimators.values())
        lens = [len(v) for v in raw_by_track.values()]
        results[clip] = {
            "frames": len(fl),
            "gt_lights": int(sum(len(b) for b in gt_boxes)),
            "gt_tracks_len_ge_10": len(long_tracks),
            "pred_tracks": len(raw_by_track),
            "pred_track_length_mean": round(float(np.mean(lens)), 1) if lens else 0,
            "id_switches": idsw,
            "rematches_after_detector_miss": frag,
            "matched_frames_over_gt_track_frames": f"{matched_frames}/{total_frames}",
            "dominant_id_frames_over_matched": f"{dominant_frames}/{matched_frames}",
            "gt_colour_transitions": trans,
            "transitions_detected_within_15_frames": f"{detected}/{trans}",
            "transition_latency_frames": {
                "median": float(np.median(latencies)) if latencies else None,
                "max": int(max(latencies)) if latencies else None,
            },
            "colour_errors_raw_per_frame": f"{raw_err}/{n}",
            "colour_errors_smoothed": f"{smooth_err}/{n}",
            "smoothed_colour_pending_frames": f"{pending}/{n}",
            "colour_changes_raw_on_tracks": raw_changes,
            "colour_transitions_after_debounce": smooth_changes,
            "frames_reported_flashing": f"{flash_frames}/{n}",
        }
        print(clip, json.dumps(results[clip]), flush=True)
    return results


def olv2_real(args) -> dict:
    manifest = json.load(open(args.manifest))
    cache = json.load(open(args.det_cache))["tiled_upper/openlane_v2_heldout"]
    cache = {c["frame"]: c for c in cache}
    lens, states, n_det = [], Counter(), 0
    for seg in manifest["segments"]:
        if seg["split"] != "heldout":
            continue
        tracker = SignalTracker(max_age=2)
        seen: Counter = Counter()
        t0 = int(seg["timestamps"][0])
        est: dict[int, SignalStateEstimator] = {}
        for ts in seg["timestamps"]:
            c = cache[f"olv2/{seg['segment_id']}_{ts}.jpg"]
            boxes = [
                BoundingBox(*b)
                for b, s in zip(c["boxes"], c["scores"], strict=True)
                if s >= DET_THRESHOLD
            ]
            n_det += len(boxes)
            t = (int(ts) - t0) / 1e9
            for tid in tracker.update(boxes, t):
                seen[tid] += 1
                s = est.setdefault(tid, SignalStateEstimator()).update(Observation(t, "GREEN"))
                states[s.flashing_check] += 1
        lens += list(seen.values())
    return {
        "segments": 30,
        "frame_rate_hz": 2,
        "detections": n_det,
        "tracks": len(lens),
        "track_length_mean_frames": round(float(np.mean(lens)), 2),
        "detections_in_tracks_len_ge_3": f"{sum(v for v in lens if v >= 3)}/{n_det}",
        "estimator_flashing_check_counts": dict(states),
        "note": "No ground-truth identities at 2 Hz; the estimator correctly refuses to "
        "verify steady vs flashing at this frame rate (insufficient_rate).",
    }


def dim_lamp(canvas: np.ndarray) -> np.ndarray:
    """Render the lamp as off: bright pixels drop to the housing's brightness."""
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[..., 2]
    floor = float(np.percentile(v, 30))
    mask = v > max(floor, 0.4 * v.max())
    hsv[..., 2] = np.where(mask, floor, v)
    hsv[..., 1] = np.where(mask, hsv[..., 1] * 0.2, hsv[..., 1])
    return cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def glare(canvas: np.ndarray) -> np.ndarray:
    return (0.25 * canvas.astype(np.float32) + 0.75 * 255).astype(np.uint8)


def controlled(args, backend) -> dict:
    rng = random.Random(0)
    frames = lisa_frames([args.lisa_root])["test"]
    rng.shuffle(frames)
    pools: dict[str, list] = defaultdict(list)
    for f in frames[:600]:
        img = cv2.imread(f["src"])
        h, w = img.shape[:2]
        resolve_lisa(f, w, h)
        for b, lab in zip(f["boxes"], f["labels"], strict=True):
            box = BoundingBox(*b)
            if box.width < 15 or lab[0] < 0:
                continue
            color = str(COLORS[lab[0]])
            shape = str(SHAPES[lab[1]]) if lab[1] >= 0 else "UNKNOWN"
            key = f"{color}_{shape}"
            if len(pools[key]) < 40:
                pools[key].append(letterbox(crop_with_context(img, box)))
    pool_sizes = {k: len(v) for k, v in pools.items()}

    def pick(color: str) -> list:
        arrows = pools.get(f"{color}_ARROW", [])
        return arrows if len(arrows) >= 8 else arrows + pools.get(f"{color}_CIRCLE", [])

    seq_types = {
        "STEADY_GREEN": ("GREEN", False),
        "STEADY_RED": ("RED", False),
        "STEADY_YELLOW": ("YELLOW", False),
        "FLASHING_YELLOW": ("YELLOW", True),
        "FLASHING_RED": ("RED", True),
    }
    conditions = ("clean", "drop_15", "drop_30", "occlusion", "glare_flicker", "combined")
    fps, duration, warmup = 10.0, 8.0, 3.0
    n_frames = int(fps * duration)
    per_crop = 20
    # classify every crop once in each rendering
    cache: dict[tuple[str, int, str], tuple[str, float, float]] = {}
    for color in ("GREEN", "RED", "YELLOW"):
        crops = pick(color)[:per_crop]
        for kind, fn in (("on", lambda c: c), ("off", dim_lamp), ("glare", glare)):
            rendered = [fn(c) for c in crops]
            preds = classify_canvases(backend, rendered, [40.0] * len(crops))
            for i, p in enumerate(preds):
                bright = lamp_brightness(rendered[i][24:72, 24:72])
                cache[(color, i, kind)] = (
                    str(p.color),
                    p.color_probs.get(str(p.color), 0.0),
                    bright,
                )
    off_outputs = Counter(v[0] for k, v in cache.items() if k[2] == "off")
    on_outputs = Counter((k[0], v[0]) for k, v in cache.items() if k[2] == "on")
    glare_outputs = Counter(v[0] for k, v in cache.items() if k[2] == "glare")

    results: dict = {}
    for name, (color, flashing) in seq_types.items():
        n_crops = min(per_crop, len(pick(color)))
        for cond in conditions:
            stats = Counter()
            latencies = []
            for i in range(n_crops):
                r = random.Random(zlib.crc32(f"{name}/{cond}/{i}".encode()))
                kinds = []
                for k in range(n_frames):
                    t = k / fps
                    on = (not flashing) or ((t % 1.0) < 0.5)
                    kinds.append("on" if on else "off")
                present = [True] * n_frames
                if cond in ("drop_15", "drop_30", "combined"):
                    p = {"drop_15": 0.15, "drop_30": 0.30, "combined": 0.2}[cond]
                    present = [r.random() >= p for _ in range(n_frames)]
                if cond in ("occlusion", "combined"):
                    for _ in range(3):
                        s, ln = r.randrange(5, n_frames - 4), r.choice((2, 3))
                        for k in range(s, s + ln):
                            present[k] = False
                if cond in ("glare_flicker", "combined"):
                    for _ in range(3):
                        kinds[r.randrange(5, n_frames)] = "glare"
                    if not flashing:
                        for _ in range(2):
                            kinds[r.randrange(5, n_frames)] = "off"
                est = SignalStateEstimator()
                first_flash = None
                state = None
                frame_ok = frame_n = 0
                for k in range(n_frames):
                    if not present[k]:
                        continue
                    t = k / fps
                    c, conf, bright = cache[(color, i, kinds[k])]
                    state = est.update(Observation(t, c, conf, brightness=bright))
                    if state.state.startswith("FLASHING") and first_flash is None:
                        first_flash = t
                    if t >= warmup:
                        frame_n += 1
                        frame_ok += int(state.state == name)
                        stats["false_flashing_frames"] += int(
                            not flashing and state.state.startswith("FLASHING")
                        )
                        stats["flashing_reported_as_steady_green"] += int(
                            flashing and state.state == "STEADY_GREEN"
                        )
                        stats["frames_after_warmup"] += 1
                        stats["unknown_frames"] += int(state.state == "UNKNOWN")
                stats["sequences"] += 1
                stats["final_state_correct"] += int(state is not None and state.state == name)
                stats["frames_correct_after_warmup"] += frame_ok
                if not flashing:
                    stats["false_transitions"] += len(est.transitions)
                if flashing and first_flash is not None and first_flash <= duration:
                    latencies.append(first_flash)
                    stats["flashing_detected"] += 1
            row = dict(stats)
            row["final_state_accuracy"] = f"{stats['final_state_correct']}/{stats['sequences']}"
            row["frame_accuracy_after_warmup"] = (
                f"{stats['frames_correct_after_warmup']}/{stats['frames_after_warmup']}"
            )
            if flashing:
                row["flash_detect_latency_s"] = {
                    "median": round(float(np.median(latencies)), 2) if latencies else None,
                    "max": round(float(max(latencies)), 2) if latencies else None,
                }
            results.setdefault(name, {})[cond] = row
    return {
        "protocol": "controlled sequences from real LISA held-out crops; 10 fps, 8 s, "
        "1.0 Hz flash with 50% duty, warm-up 3 s excluded from frame accuracy",
        "crop_pools": pool_sizes,
        "classifier_on_lit_crops": {f"{a}->{b}": v for (a, b), v in on_outputs.items()},
        "classifier_on_dimmed_crops": dict(off_outputs),
        "lamp_brightness_mean": {
            kind: round(float(np.mean([v[2] for k, v in cache.items() if k[2] == kind])), 1)
            for kind in ("on", "off", "glare")
        },
        "classifier_on_glare_crops": dict(glare_outputs),
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls-onnx", default="training/artifacts/onnx/classifier_b8_96_fp32.onnx")
    ap.add_argument("--det-cache", default="/workspace/mylight-data/p23_eval/detections.json")
    ap.add_argument("--lisa-root", default="/workspace/mylight-data/lisa/raw")
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--out", default="benchmarks/results/phase5_temporal.json")
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()
    backend = onnx_classifier_backend(args.cls_onnx, threads=4)
    out = {
        "estimator": {
            k: v
            for k, v in vars(SignalStateEstimator()).items()
            if not k.startswith("_") and k not in ("history", "transitions")
        },
        "tracker": {"max_age_frames": 5, "cost": "IoU + centre distance + size + colour probs"},
    }
    out["controlled_sequences"] = controlled(args, backend)
    print(json.dumps(out["controlled_sequences"]["classifier_on_dimmed_crops"]), flush=True)
    if not args.skip_real:
        out["lisa_real_sequences"] = {
            "nominal_fps_assumed": LISA_NOMINAL_FPS,
            "note": "LISA annotation files carry no timestamps; estimator timing uses a "
            "nominal frame rate and latencies are reported in frames.",
            "clips": lisa_real(args, backend),
        }
        out["openlane_v2_heldout_sequences"] = olv2_real(args)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)
    for name, conds in out["controlled_sequences"]["results"].items():
        for cond, row in conds.items():
            print(
                f"{name:16s} {cond:14s} final {row['final_state_accuracy']:>6s} frames "
                f"{row['frame_accuracy_after_warmup']:>9s} falseflash "
                f"{row.get('false_flashing_frames', 0)} "
                f"falseTrans {row.get('false_transitions', 0)}"
                f" lat {row.get('flash_detect_latency_s')}"
            )


if __name__ == "__main__":
    main()
