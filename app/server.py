"""Local desktop viewer for MyLight offline replays (FastAPI).

Serves replay folders written by ``mylight replay`` (predictions.jsonl,
frames/*.jpg, replay.mp4, summary.json) from MYLIGHT_REPLAY_ROOT (default
./replays), plus a static frontend. Offline replay and stationary bench use
only: it never talks to a vehicle.

Run:
    uvicorn app.server:app --port 8000
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC = Path(__file__).parent / "static"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
MOVEMENTS = ("straight", "left", "right", "u_turn", "unknown", "auto")

DISCLAIMER = (
    "MyLight is an offline research prototype. Replays and the optional chime are for "
    "recorded clips and stationary bench tests only. It is not a driver-assistance system "
    "and must not be used while driving."
)

app = FastAPI(title="MyLight offline replay viewer", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def replay_root() -> Path:
    return Path(os.environ.get("MYLIGHT_REPLAY_ROOT", "replays")).resolve()


def replay_dir(name: str) -> Path:
    if not NAME_RE.match(name):
        raise HTTPException(400, "invalid replay name")
    path = replay_root() / name
    if not (path / "predictions.jsonl").exists():
        raise HTTPException(404, f"replay {name} not found")
    return path


@lru_cache(maxsize=16)
def _load_rows(path: str, mtime: float) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rows_for(name: str) -> list[dict]:
    p = replay_dir(name) / "predictions.jsonl"
    return _load_rows(str(p), p.stat().st_mtime)


def _label(ans: dict) -> str:
    return "ABSTAIN" if ans.get("abstained") else ans.get("color", "UNKNOWN")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "mode": "offline replay only", "replay_root": str(replay_root())}


@app.get("/api/movements")
def movements() -> dict:
    """Movement choices for a replay. "auto" infers the ego lane and its movement."""
    return {"movements": list(MOVEMENTS), "manual_override": True}


@app.get("/api/disclaimer")
def disclaimer() -> dict:
    return {"text": DISCLAIMER}


@app.get("/api/replays")
def list_replays() -> list[dict]:
    root = replay_root()
    out = []
    if root.exists():
        for d in sorted(p for p in root.iterdir() if (p / "predictions.jsonl").exists()):
            summary = {}
            if (d / "summary.json").exists():
                summary = json.loads((d / "summary.json").read_text())
            out.append(
                {
                    "name": d.name,
                    "frames": summary.get("frames", len(rows_for(d.name))),
                    "movement": summary.get("movement"),
                    "has_video": (d / "replay.mp4").exists(),
                }
            )
    return out


@app.get("/api/replays/{name}/summary")
def summary(name: str) -> dict:
    d = replay_dir(name)
    if (d / "summary.json").exists():
        return json.loads((d / "summary.json").read_text())
    from mylight.replay.runner import summarize

    return summarize(rows_for(name))


@app.get("/api/replays/{name}/frames")
def frames(name: str, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000)):
    rows = rows_for(name)
    return {"total": len(rows), "frames": rows[offset : offset + limit]}


@app.get("/api/replays/{name}/frames/{index}")
def frame(name: str, index: int) -> dict:
    rows = rows_for(name)
    if not 0 <= index < len(rows):
        raise HTTPException(404, "frame out of range")
    return rows[index]


@app.get("/api/replays/{name}/frames/{index}/image")
def frame_image(name: str, index: int) -> FileResponse:
    path = replay_dir(name) / "frames" / f"{index:06d}.jpg"
    if not path.exists():
        raise HTTPException(404, "frame image not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/replays/{name}/video")
def video(name: str) -> FileResponse:
    path = replay_dir(name) / "replay.mp4"
    if not path.exists():
        raise HTTPException(404, "no video for this replay")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/replays/{name}/timeline")
def timeline(name: str) -> dict:
    """MyLight answer changes, baseline disagreements and per-track state changes."""
    rows = rows_for(name)
    answers, tracks, prev, last_state = [], [], None, {}
    for r in rows:
        cur = _label(r["mylight"])
        if cur != prev:
            answers.append(
                {
                    "index": r["index"],
                    "timestamp": r["timestamp"],
                    "mylight": cur,
                    "baseline_a": _label(r["baseline_a"]),
                    "reason": r["mylight"].get("reason", ""),
                }
            )
            prev = cur
        for s in r["signals"]:
            tid, st = s.get("track_id"), s.get("temporal_state")
            if tid is not None and last_state.get(tid) != st:
                tracks.append(
                    {"index": r["index"], "timestamp": r["timestamp"], "track_id": tid, "state": st}
                )
                last_state[tid] = st
    disagreements = [r["index"] for r in rows if _label(r["baseline_a"]) != _label(r["mylight"])]
    return {"answers": answers, "track_states": tracks, "disagreement_frames": disagreements}


@app.get("/api/replays/{name}/latency")
def latency(name: str) -> dict:
    rows = rows_for(name)
    stages = list(rows[0]["latency_ms"]) if rows else []
    series = {k: [r["latency_ms"][k] for r in rows] for k in stages}
    import numpy as np

    pct = {
        k: {
            "p50": round(float(np.percentile(v, 50)), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
        }
        for k, v in series.items()
    }
    return {"stages": stages, "series": series, "percentiles": pct}


class ReplayRequest(BaseModel):
    input: str
    movement: str = "unknown"
    name: str
    max_frames: int | None = None
    lane_context: str | None = None


@app.post("/api/replays")
def run_replay_endpoint(req: ReplayRequest) -> dict:
    """Run an offline replay on a local clip or frame folder (needs model artifacts)."""
    if not NAME_RE.match(req.name):
        raise HTTPException(400, "invalid replay name")
    if not os.path.exists(req.input):
        raise HTTPException(400, "input not found")
    if req.movement.lower() not in MOVEMENTS:
        raise HTTPException(400, f"movement must be one of {', '.join(MOVEMENTS)}")
    from mylight.inference.pipeline import MyLightPipeline
    from mylight.replay.runner import load_lane_contexts, run_replay

    try:
        pipeline = MyLightPipeline.from_artifacts(
            os.environ.get("MYLIGHT_ARTIFACTS", "training/artifacts")
        )
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    out = run_replay(
        pipeline,
        req.input,
        req.movement,
        str(replay_root() / req.name),
        lane_contexts=load_lane_contexts(req.lane_context),
        max_frames=req.max_frames,
    )
    return {"name": req.name, "frames": out["frames"], "mylight_answers": out["mylight_answers"]}
