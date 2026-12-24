"""Command-line entry point for MyLight (offline research prototype).

mylight inspect   --input clip.mp4|frames_dir
mylight replay    --input clip.mp4|frames_dir --movement left [--output-dir out/]
mylight evaluate  --split heldout
mylight benchmark --backend onnx-cpu [--precision fp32|int8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from mylight import __version__

MOVEMENTS = ("straight", "left", "right", "u_turn", "unknown", "auto")
DEFAULT_RECORDS = "/workspace/mylight-data/p4/association_records.pkl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mylight",
        description="Offline lane-aware traffic signal recognition (research prototype, "
        "not a driving aid).",
    )
    parser.add_argument("--version", action="version", version=f"mylight {__version__}")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("inspect", help="show frame count, fps and resolution of an input")
    p.add_argument("--input", required=True)

    p = sub.add_parser("replay", help="run the pipeline and export side-by-side replay")
    p.add_argument("--input", required=True)
    p.add_argument("--movement", choices=MOVEMENTS, default="unknown")
    p.add_argument("--output-dir", default="replays/latest")
    p.add_argument("--artifacts", default="training/artifacts")
    p.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    p.add_argument("--lane-context", help="JSON: frame name -> {lane_u, stop_u, move_u}")
    p.add_argument("--fps", type=float, default=10.0, help="frame rate for frame folders")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--roi", help="x0,y0,x1,y1 crop for the rendered panels")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--threads", type=int, default=4)

    p = sub.add_parser("evaluate", help="association evaluation on a frozen split")
    p.add_argument("--split", choices=("val", "heldout"), default="heldout")
    p.add_argument("--records", default=DEFAULT_RECORDS)
    p.add_argument("--artifacts", default="training/artifacts")
    p.add_argument("--mode", default="end_to_end")

    p = sub.add_parser("benchmark", help="CPU latency of the full pipeline")
    p.add_argument("--backend", choices=("onnx-cpu",), default="onnx-cpu")
    p.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    p.add_argument("--input", help="clip or frame folder (default: synthetic 1550x2048 frames)")
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--artifacts", default="training/artifacts")
    p.add_argument("--threads", type=int, default=4)
    return parser


def cmd_inspect(args) -> int:
    from mylight.replay.runner import inspect_input

    print(json.dumps(inspect_input(args.input), indent=2))
    return 0


def _pipeline(args, precision: str):
    from mylight.inference.pipeline import MyLightPipeline

    return MyLightPipeline.from_artifacts(args.artifacts, precision, threads=args.threads)


def cmd_replay(args, pipeline=None) -> int:
    from mylight.replay.runner import load_lane_contexts, run_replay

    pipeline = pipeline or _pipeline(args, args.precision)
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    summary = run_replay(
        pipeline,
        args.input,
        args.movement,
        args.output_dir,
        fps=args.fps,
        lane_contexts=load_lane_contexts(args.lane_context),
        roi=roi,
        max_frames=args.max_frames,
        write_video=not args.no_video,
    )
    print(json.dumps({k: summary[k] for k in ("frames", "movement", "mylight_answers")}))
    print(f"wrote {os.path.join(args.output_dir, 'predictions.jsonl')}")
    return 0


def cmd_evaluate(args) -> int:
    import pickle

    from mylight.association.evaluate import run_baseline, run_learned, score_records
    from mylight.association.learned import load_association

    if not os.path.exists(args.records):
        print(f"records file not found: {args.records} (run training/build_association_data.py)")
        return 1
    with open(args.records, "rb") as f:
        records = [r for r in pickle.load(f) if r["split"] == args.split]
    assoc = load_association(os.path.join(args.artifacts, "association"))
    rows = {
        "A_generic_any_green": run_baseline(records, args.mode, "A")["query"],
        "B_nearest_plausible": run_baseline(records, args.mode, "B")["query"],
        "C_mylight_learned": run_learned(
            score_records(records, args.mode, assoc.scorer), assoc.thresholds
        )["query"],
    }
    print(f"split={args.split} mode={args.mode} queries={rows['A_generic_any_green']['queries']}")
    for name, q in rows.items():
        cov, acc = q["coverage"], q["accuracy_at_coverage"]
        print(
            f"{name:22s} coverage {cov['num']}/{cov['den']}  accuracy {acc['num']}/{acc['den']}"
            f"  wrong-lane green {q['wrong_lane_green_events']}"
        )
    return 0


def _frames_for_benchmark(args):
    if args.input:
        from mylight.replay.runner import iter_frames

        for i, (_, _, _, img) in enumerate(iter_frames(args.input)):
            if i >= args.frames + args.warmup:
                break
            yield img
        return
    rng = np.random.default_rng(0)
    for _ in range(args.frames + args.warmup):
        yield rng.integers(0, 255, (2048, 1550, 3), dtype=np.uint8)


def cmd_benchmark(args, pipeline=None) -> int:
    import resource

    pipeline = pipeline or _pipeline(args, args.precision)
    per_stage: dict[str, list[float]] = {}
    for i, img in enumerate(_frames_for_benchmark(args)):
        res = pipeline.process(img, i * 0.1, "STRAIGHT")
        if i < args.warmup:
            continue
        for k, v in res.latency_ms.items():
            per_stage.setdefault(k, []).append(v)
    if not per_stage:
        print("no frames processed")
        return 1
    out = {
        k: {
            "p50": round(float(np.percentile(v, 50)), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
        }
        for k, v in per_stage.items()
    }
    total = np.array(per_stage["total"])
    report = {
        "backend": args.backend,
        "precision": args.precision,
        "frames": len(total),
        "latency_ms": out,
        "fps": round(1000.0 / float(total.mean()), 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handlers = {
        "inspect": cmd_inspect,
        "replay": cmd_replay,
        "evaluate": cmd_evaluate,
        "benchmark": cmd_benchmark,
    }
    try:
        return handlers[args.command](args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
