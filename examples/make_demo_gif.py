"""Render the README side-by-side GIF from a replay's predictions.jsonl.

Usage:
    python examples/make_demo_gif.py --frames-dir <av2 ring_front_center dir> \
        --predictions replays/10026/predictions.jsonl --start 14 --end 31 \
        --out docs/figures/demo_side_by_side.gif
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

from mylight.replay.render import render_side_by_side


def roi_for(rows: list[dict], width: int, height: int, margin: int = 120) -> tuple:
    boxes = np.array([s["box"] for r in rows for s in r["signals"]])
    x0, y0 = boxes[:, 0].min() - margin, boxes[:, 1].min() - margin
    x1, y1 = boxes[:, 2].max() + margin, boxes[:, 3].max() + margin
    # widen to a 4:3 view so panels stay legible
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(x1 - x0, (y1 - y0) * 4 / 3)
    h = w * 3 / 4
    x0, x1 = max(0, cx - w / 2), min(width, cx + w / 2)
    y0, y1 = max(0, cy - h / 2), min(height, cy + h / 2)
    return int(x0), int(y0), int(x1), int(y1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10**9)
    ap.add_argument("--panel-width", type=int, default=440)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--title", default="OpenLane-V2 held-out segment 10026")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keyframe", help="optional PNG of one frame")
    ap.add_argument("--keyframe-index", type=int)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.predictions)]
    rows = [r for r in rows if args.start <= r["index"] <= args.end]
    first = cv2.imread(os.path.join(args.frames_dir, rows[0]["name"]))
    roi = roi_for(rows, first.shape[1], first.shape[0])
    frames = []
    for r in rows:
        img = cv2.imread(os.path.join(args.frames_dir, r["name"]))
        frame = render_side_by_side(img, r, roi, args.panel_width, args.title)
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if args.keyframe and r["index"] == args.keyframe_index:
            cv2.imwrite(args.keyframe, frame)
    pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal[0].save(
        args.out,
        save_all=True,
        append_images=pal[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    print(
        f"{len(frames)} frames, roi {roi}, {os.path.getsize(args.out) / 1e6:.2f} MB -> {args.out}"
    )


if __name__ == "__main__":
    main()
