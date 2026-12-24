import json
import os

import cv2
import numpy as np
import pytest

from mylight.cli import build_parser, cmd_benchmark, cmd_replay, main
from mylight.inference.pipeline import FrameResult

ARTIFACTS = "training/artifacts"
HAVE_MODELS = os.path.exists(os.path.join(ARTIFACTS, "onnx", "detector_tiles4_736x832_fp32.onnx"))


def write_frames(path, n=4, size=(120, 160)):
    os.makedirs(path, exist_ok=True)
    for i in range(n):
        img = np.full((*size, 3), 40 + 10 * i, np.uint8)
        cv2.imwrite(os.path.join(path, f"{i:04d}.jpg"), img)
    return path


class FakePipeline:
    def __init__(self):
        self.calls = 0

    def reset(self):
        self.calls = 0

    def process(self, image, timestamp, movement="UNKNOWN", lane=None, index=0, name=""):
        self.calls += 1
        sig = {
            "track_id": 1,
            "box": [10, 10, 30, 50],
            "color": "RED",
            "governing": True,
            "association_score": 0.9,
            "temporal_state": "UNKNOWN",
            "shape": "ARROW",
            "direction": "LEFT",
        }
        lat = dict.fromkeys(
            ("preprocess", "detection", "classification", "temporal", "association"), 1.0
        )
        lat["total"] = 5.0
        return FrameResult(
            index,
            timestamp,
            movement,
            [sig],
            {"color": "GREEN", "abstained": False, "selected": 0, "reason": "some signal is green"},
            {"color": "RED", "abstained": False, "selected": 0, "reason": "matching arrow"},
            {
                "color": "RED",
                "abstained": False,
                "governing": [0],
                "reason": "agree",
                "confidence": 0.9,
                "temporal_state": None,
            },
            lat,
            name,
        )


def test_help_exits_cleanly(capsys):
    assert main([]) == 0
    assert "mylight" in capsys.readouterr().out


def test_inspect_frames_dir(tmp_path, capsys):
    d = write_frames(str(tmp_path / "frames"))
    assert main(["inspect", "--input", d]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["frames"] == 4 and info["width"] == 160 and info["height"] == 120


def test_inspect_video(tmp_path, capsys):
    path = str(tmp_path / "clip.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(6):
        w.write(np.full((120, 160, 3), 20 * i, np.uint8))
    w.release()
    assert main(["inspect", "--input", path]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["type"] == "video" and info["frames"] == 6 and info["fps"] == pytest.approx(10)


def test_inspect_missing_input_fails(tmp_path):
    assert main(["inspect", "--input", str(tmp_path / "nope")]) == 1


def test_replay_writes_predictions_and_video(tmp_path):
    d = write_frames(str(tmp_path / "frames"))
    out = str(tmp_path / "out")
    args = build_parser().parse_args(
        ["replay", "--input", d, "--movement", "left", "--output-dir", out]
    )
    fake = FakePipeline()
    assert cmd_replay(args, pipeline=fake) == 0
    rows = [json.loads(line) for line in open(os.path.join(out, "predictions.jsonl"))]
    assert len(rows) == 4 and fake.calls == 4
    assert rows[0]["movement"] == "LEFT"
    assert {"baseline_a", "baseline_b", "mylight", "latency_ms", "signals"} <= set(rows[0])
    assert os.path.exists(os.path.join(out, "replay.mp4"))
    assert len(os.listdir(os.path.join(out, "frames"))) == 4
    summary = json.load(open(os.path.join(out, "summary.json")))
    assert summary["mylight_answers"] == {"RED": 4}
    assert summary["disagreements_a_vs_mylight"] == 4


def test_benchmark_reports_stage_latency(tmp_path, capsys):
    d = write_frames(str(tmp_path / "frames"), n=6)
    args = build_parser().parse_args(["benchmark", "--input", d, "--frames", "4", "--warmup", "1"])
    assert cmd_benchmark(args, pipeline=FakePipeline()) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["frames"] == 4
    assert set(rep["latency_ms"]) >= {"detection", "classification", "association", "total"}
    assert rep["fps"] == pytest.approx(200.0)


def test_evaluate_without_records_fails(tmp_path, capsys):
    assert main(["evaluate", "--records", str(tmp_path / "none.pkl")]) == 1


@pytest.mark.skipif(not HAVE_MODELS, reason="model artifacts not available")
def test_real_pipeline_replay_and_benchmark(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    d = write_frames(str(tmp_path / "frames"), n=2, size=(600, 800))
    out = str(tmp_path / "out")
    assert main(["replay", "--input", d, "--output-dir", out, "--no-video"]) == 0
    assert main(["benchmark", "--input", d, "--frames", "1", "--warmup", "1"]) == 0
