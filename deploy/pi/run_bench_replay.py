#!/usr/bin/env python3
"""Raspberry Pi 5 bench replay and stationary soak test for MyLight.

Offline only: replays a recorded clip or frame folder (or, with --camera, a
Camera Module 3 through picamera2 on a stationary bench) through the ONNX
Runtime CPU pipeline. Frames pass through a bounded queue; the script logs
per-stage latency, processed FPS, dropped frames, resident memory and the SoC
temperature from /sys/class/thermal/thermal_zone0/temp.

Examples:
    python deploy/pi/run_bench_replay.py --input clip.mp4 --precision int8
    python deploy/pi/run_bench_replay.py --input frames/ --soak-minutes 30 --loop --source-fps 10
    python deploy/pi/run_bench_replay.py --camera --soak-minutes 30 --source-fps 10
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time


def camera_frames(width: int, height: int):
    from picamera2 import Picamera2  # installed from Raspberry Pi OS packages

    cam = Picamera2()
    cam.configure(
        cam.create_video_configuration(main={"size": (width, height), "format": "BGR888"})
    )
    cam.start()
    try:
        while True:
            yield cam.capture_array()
    finally:
        cam.stop()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="recorded clip (.mp4) or folder of frames")
    src.add_argument("--camera", action="store_true", help="picamera2 stationary bench capture")
    ap.add_argument("--artifacts", default="models", help="folder with onnx/ and association/")
    ap.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    ap.add_argument("--mode", choices=("tiled_upper", "full_frame"), default="tiled_upper")
    ap.add_argument("--movement", default="STRAIGHT")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--queue-size", type=int, default=4)
    ap.add_argument("--source-fps", type=float, help="pace input like a live camera")
    ap.add_argument("--loop", action="store_true", help="repeat a recorded input (soak test)")
    ap.add_argument("--soak-minutes", type=float, help="stop after this many minutes")
    ap.add_argument("--max-frames", type=int, default=300, help="frames to preload from --input")
    ap.add_argument("--camera-size", default="2304x1296")
    ap.add_argument("--out-dir", default="bench_results")
    args = ap.parse_args()

    from mylight.inference.bench import default_report_path, run_bench
    from mylight.inference.pipeline import MyLightPipeline

    pipeline = MyLightPipeline.from_artifacts(
        args.artifacts, args.precision, args.mode, args.threads
    )
    if args.camera:
        w, h = (int(v) for v in args.camera_size.split("x"))
        frames = camera_frames(w, h)
        loop = False
    else:
        from mylight.replay.runner import iter_frames

        frames = []
        for i, (_, _, _, img) in enumerate(iter_frames(args.input)):
            if i >= args.max_frames:
                break
            frames.append(img)
        loop = args.loop

    def process(img, ts):
        return pipeline.process(img, ts, args.movement.upper()).latency_ms

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = default_report_path(args.out_dir, f"bench_{stamp}.jsonl")
    stats = run_bench(
        process,
        frames,
        duration_s=args.soak_minutes * 60 if args.soak_minutes else None,
        queue_size=args.queue_size,
        source_fps=args.source_fps,
        loop=loop,
        log_path=log,
    )
    report = {
        "host": platform.node(),
        "machine": platform.machine(),
        "model": open("/proc/device-tree/model").read().strip("\x00")
        if os.path.exists("/proc/device-tree/model")
        else "unknown",
        "precision": args.precision,
        "mode": args.mode,
        "threads": args.threads,
        "queue_size": args.queue_size,
        "source_fps": args.source_fps,
        **stats.summary(),
        "per_frame_log": log,
    }
    path = default_report_path(args.out_dir, f"bench_{stamp}_summary.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
