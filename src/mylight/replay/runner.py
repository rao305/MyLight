"""Offline replay over a recorded clip or a directory of frames."""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Iterator

import cv2
import numpy as np

from mylight.association.features import LaneContext

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_frames(path: str) -> list[str]:
    files = []
    for ext in IMAGE_EXTS:
        files += glob.glob(os.path.join(path, f"*{ext}"))
    return sorted(files)


def inspect_input(path: str) -> dict:
    """Frame count, frame rate, resolution and duration of a clip or frame folder."""
    if os.path.isdir(path):
        files = list_frames(path)
        if not files:
            raise ValueError(f"no image frames in {path}")
        img = cv2.imread(files[0])
        stamps = [_stamp(f) for f in files]
        fps = None
        if all(s is not None for s in stamps) and len(stamps) > 1:
            span = (stamps[-1] - stamps[0]) / 1e9
            fps = round((len(stamps) - 1) / span, 3) if span > 0 else None
        return {
            "type": "frames_dir",
            "frames": len(files),
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "fps": fps,
            "timestamps": "from file names (ns)" if fps else "frame index / --fps",
        }
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"cannot open {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "type": "video",
        "frames": n,
        "width": w,
        "height": h,
        "fps": fps,
        "duration_s": round(n / fps, 3) if fps else None,
    }


def _stamp(path: str) -> int | None:
    stem = os.path.splitext(os.path.basename(path))[0]
    return int(stem) if stem.isdigit() and len(stem) >= 15 else None


def iter_frames(path: str, fps: float = 10.0) -> Iterator[tuple[int, float, str, np.ndarray]]:
    """Yield (index, timestamp seconds, name, BGR image)."""
    if os.path.isdir(path):
        files = list_frames(path)
        stamps = [_stamp(f) for f in files]
        use_ns = all(s is not None for s in stamps)
        for i, f in enumerate(files):
            img = cv2.imread(f)
            if img is None:
                continue
            t = (stamps[i] - stamps[0]) / 1e9 if use_ns else i / fps
            yield i, t, os.path.basename(f), img
        return
    cap = cv2.VideoCapture(path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, i / vfps, f"frame_{i:06d}", img
        i += 1
    cap.release()


def load_lane_contexts(path: str | None) -> dict[str, LaneContext]:
    """Optional JSON mapping frame name -> {lane_u, stop_u, move_u} in pixels."""
    if not path:
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {k: LaneContext(**v) for k, v in raw.items()}


def run_replay(
    pipeline,
    input_path: str,
    movement: str,
    output_dir: str,
    fps: float = 10.0,
    lane_contexts: dict[str, LaneContext] | None = None,
    roi: tuple[int, int, int, int] | None = None,
    panel_width: int = 640,
    max_frames: int | None = None,
    write_video: bool = True,
    title: str = "",
) -> dict:
    """Run the pipeline over every frame and write predictions, frames and a video."""
    from mylight.replay.render import render_side_by_side

    os.makedirs(os.path.join(output_dir, "frames"), exist_ok=True)
    pipeline.reset()
    lane_contexts = lane_contexts or {}
    writer = None
    rows = []
    out_fps = fps
    with open(os.path.join(output_dir, "predictions.jsonl"), "w") as jf:
        for idx, t, name, img in iter_frames(input_path, fps):
            if max_frames is not None and idx >= max_frames:
                break
            lane = lane_contexts.get(name)
            res = pipeline.process(img, t, movement.upper(), lane, idx, name).to_dict()
            res["lane_geometry"] = lane is not None
            jf.write(json.dumps(res) + "\n")
            rows.append(res)
            frame = render_side_by_side(img, res, roi, panel_width, title)
            cv2.imwrite(os.path.join(output_dir, "frames", f"{idx:06d}.jpg"), frame)
            if write_video:
                if writer is None:
                    if idx == 0 and os.path.isdir(input_path):
                        info = inspect_input(input_path)
                        out_fps = info["fps"] or fps
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        os.path.join(output_dir, "replay.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        out_fps,
                        (w, h),
                    )
                writer.write(frame)
    if writer is not None:
        writer.release()
    summary = summarize(rows)
    summary.update({"input": input_path, "movement": movement.upper(), "frames": len(rows)})
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def summarize(rows: list[dict]) -> dict:
    """Latency percentiles, answer counts and MyLight state transitions."""
    from collections import Counter

    lat = {}
    if rows:
        for k in rows[0]["latency_ms"]:
            v = np.array([r["latency_ms"][k] for r in rows])
            lat[k] = {
                "p50": round(float(np.percentile(v, 50)), 2),
                "p95": round(float(np.percentile(v, 95)), 2),
            }

    def label(a: dict) -> str:
        return "ABSTAIN" if a["abstained"] else a["color"]

    timeline = []
    prev = None
    for r in rows:
        cur = label(r["mylight"])
        if cur != prev:
            timeline.append(
                {
                    "index": r["index"],
                    "timestamp": r["timestamp"],
                    "mylight": cur,
                    "reason": r["mylight"]["reason"],
                }
            )
            prev = cur
    return {
        "latency_ms": lat,
        "baseline_a_answers": dict(Counter(label(r["baseline_a"]) for r in rows)),
        "baseline_b_answers": dict(Counter(label(r["baseline_b"]) for r in rows)),
        "mylight_answers": dict(Counter(label(r["mylight"]) for r in rows)),
        "mylight_timeline": timeline,
        "disagreements_a_vs_mylight": sum(
            1 for r in rows if label(r["baseline_a"]) != label(r["mylight"])
        ),
    }
