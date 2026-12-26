import json
import os

import cv2
import numpy as np
import pytest

from mylight.association.ego_lane import (
    CLASSES,
    EgoLaneEstimate,
    EgoLaneEstimator,
    extract_features,
)
from mylight.cli import build_parser
from mylight.inference.pipeline import FrameResult
from mylight.replay.render import render_side_by_side
from mylight.replay.runner import run_replay

ARTIFACT = os.path.join("training", "artifacts", "ego_lane", "ego_lane_model.pkl")


def road_frame(left_x=520, right_x=1000, yellow_left=False, marks=True, w=1550, h=2048):
    """Synthetic front-camera frame: grey road, darker sides, painted lane lines."""
    img = np.full((h, w, 3), 70, np.uint8)
    img[int(h * 0.5) :, :] = (95, 95, 95)
    if marks:
        col_l = (40, 200, 220) if yellow_left else (235, 235, 235)
        cv2.line(img, (left_x - 250, h), (left_x + 120, int(h * 0.55)), col_l, 14)
        cv2.line(img, (right_x + 250, h), (right_x - 120, int(h * 0.55)), (235, 235, 235), 14)
    return img


def test_feature_extraction_on_synthetic_road():
    feats, geo = extract_features(road_frame())
    assert feats.ndim == 1 and feats.dtype == np.float32
    assert np.isfinite(feats).all()
    assert geo["bounds"] is not None
    for side in ("left", "right"):
        for x, y in geo["bounds"][side]:
            assert 0.0 <= x <= 1.0
            assert 0.5 <= y <= 1.0
    blank, geo_blank = extract_features(road_frame(marks=False))
    assert blank.shape == feats.shape
    assert geo_blank["bounds"] is None


def test_estimate_contract_and_fallback_without_model(tmp_path):
    est = EgoLaneEstimator.load(str(tmp_path / "missing.pkl"))
    assert not est.has_model
    out = est.estimate(road_frame())
    assert isinstance(out, EgoLaneEstimate)
    assert out.predicted_movement in CLASSES
    assert 0.0 <= out.confidence <= 1.0
    assert set(out.probabilities) == set(CLASSES)
    assert abs(sum(out.probabilities.values()) - 1.0) < 1e-4
    assert out.source == "visual_fallback"
    d = out.to_dict()
    assert {"inferred_movement", "confidence", "lane_bounds", "abstention_reason"} <= set(d)


def test_no_lane_cues_abstains(tmp_path):
    est = EgoLaneEstimator.load(str(tmp_path / "missing.pkl"))
    out = est.estimate(road_frame(marks=False))
    if out.lane_bounds is None:
        assert out.predicted_movement == "UNKNOWN"
        assert out.abstention_reason == "no_lane_cues"


def test_decide_abstains_on_shared_lane_and_low_confidence():
    est = EgoLaneEstimator(model=None, min_confidence=0.6)
    geo = {"bounds": {"left": [[0.3, 0.9]], "right": [[0.7, 0.9]]}, "hint": "middle", "n_marks": 4}
    shared = est.decide(
        {"LEFT": 0.1, "STRAIGHT": 0.2, "RIGHT": 0.05, "UNKNOWN": 0.65}, geo, "model"
    )
    assert shared.predicted_movement == "UNKNOWN"
    assert shared.abstention_reason == "shared_or_ambiguous_lane"
    low = est.decide({"LEFT": 0.45, "STRAIGHT": 0.35, "RIGHT": 0.05, "UNKNOWN": 0.15}, geo, "model")
    assert low.predicted_movement == "UNKNOWN"
    assert low.abstention_reason == "low_confidence"
    assert low.raw_movement == "LEFT"
    sure = est.decide({"LEFT": 0.1, "STRAIGHT": 0.8, "RIGHT": 0.0, "UNKNOWN": 0.1}, geo, "model")
    assert sure.predicted_movement == "STRAIGHT" and sure.abstention_reason is None


def test_decide_supports_per_class_thresholds():
    est = EgoLaneEstimator(
        model=None,
        min_confidence=0.85,
        class_thresholds={"LEFT": 0.2, "STRAIGHT": 0.85, "RIGHT": 0.5},
    )
    geo = {
        "bounds": {"left": [[0.3, 0.9]], "right": [[0.7, 0.9]]},
        "hint": "leftmost",
        "n_marks": 4,
    }
    left = est.decide({"LEFT": 0.35, "STRAIGHT": 0.45, "RIGHT": 0.0, "UNKNOWN": 0.20}, geo, "model")
    assert left.predicted_movement == "LEFT"
    assert left.abstention_reason is None
    abstain = est.decide(
        {"LEFT": 0.10, "STRAIGHT": 0.65, "RIGHT": 0.0, "UNKNOWN": 0.25}, geo, "model"
    )
    assert abstain.predicted_movement == "UNKNOWN"
    assert abstain.abstention_reason == "low_confidence"


@pytest.mark.skipif(not os.path.exists(ARTIFACT), reason="ego-lane artifact not trained")
def test_trained_model_loads_and_predicts():
    est = EgoLaneEstimator.load(ARTIFACT, smooth_window=1)
    assert est.has_model
    out = est.estimate(
        road_frame(),
        [{"box": [700, 300, 730, 380], "shape": "CIRCULAR", "direction": "UNKNOWN"}],
        smooth=False,
    )
    assert out.source == "model"
    assert out.predicted_movement in CLASSES
    assert out.features.shape[0] > 0


def test_cli_accepts_movement_auto():
    args = build_parser().parse_args(["replay", "--input", "x", "--movement", "auto"])
    assert args.movement == "auto"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["replay", "--input", "x", "--movement", "sideways"])


class FakePipeline:
    def __init__(self):
        self.seen = []

    def reset(self):
        pass

    def process(self, image, timestamp, movement="UNKNOWN", lane=None, index=0, name=""):
        self.seen.append(movement)
        sig = {
            "track_id": 1,
            "box": [10, 10, 30, 50],
            "color": "RED",
            "governing": True,
            "association_score": 0.9,
            "temporal_state": "STEADY",
            "shape": "CIRCULAR",
            "direction": "UNKNOWN",
        }
        ans = {"color": "RED", "abstained": False, "selected": 0, "reason": "r"}
        my = dict(ans, governing=[0], confidence=0.9, temporal_state=None)
        res = FrameResult(
            index,
            timestamp,
            "STRAIGHT",
            [sig],
            ans,
            ans,
            my,
            {"detection": 1.0, "total": 2.0},
            name,
        )
        if movement == "AUTO":
            res.movement_mode = "AUTO"
            res.ego_lane = {
                "inferred_movement": "STRAIGHT",
                "raw_movement": "STRAIGHT",
                "confidence": 0.91,
                "probabilities": {"STRAIGHT": 0.91},
                "lane_bounds": {
                    "left": [[0.3, 0.8], [0.2, 0.95]],
                    "right": [[0.7, 0.8], [0.8, 0.95]],
                    "normalised": True,
                },
                "lane_position_hint": "middle",
                "abstention_reason": None,
                "source": "model",
            }
        return res


def test_replay_auto_records_ego_lane_fields(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(3):
        cv2.imwrite(str(frames / f"{i:04d}.jpg"), road_frame(w=320, h=240))
    out = tmp_path / "out"
    fake = FakePipeline()
    run_replay(fake, str(frames), "auto", str(out), write_video=False)
    assert fake.seen == ["AUTO"] * 3
    rows = [json.loads(line) for line in open(out / "predictions.jsonl")]
    assert rows[0]["movement_mode"] == "AUTO"
    assert rows[0]["inferred_movement"] == "STRAIGHT"
    assert rows[0]["ego_lane_confidence"] == 0.91
    assert rows[0]["lane_bounds"]["left"]
    assert "ego_lane_abstention_reason" in rows[0]
    img = render_side_by_side(road_frame(w=320, h=240), rows[0])
    assert img.ndim == 3


def test_app_offers_auto_movement(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MYLIGHT_REPLAY_ROOT", str(tmp_path))
    from app.server import app

    client = TestClient(app)
    data = client.get("/api/movements").json()
    assert "auto" in data["movements"] and "left" in data["movements"]
    html = client.get("/").text
    assert 'id="movement"' in html and "auto" in html
    js = client.get("/static/app.js").text
    assert "ego_lane" in js
    bad = client.post(
        "/api/replays", json={"input": str(tmp_path), "movement": "sideways", "name": "x"}
    )
    assert bad.status_code == 400


def test_turn_safety_never_goes_on_red():
    from mylight.association.safety import turn_safety

    red = turn_safety("RED", "STRAIGHT")
    assert red["go"] is False and red["caution"] == "red_stop"
    right = turn_safety("RED", "RIGHT")
    assert right["go"] is False
    assert right["caution"] == "right_on_red_stop_then_proceed_only_if_permitted"
    flash_red = turn_safety("RED", "LEFT", "FLASHING_RED")
    assert flash_red["go"] is False and flash_red["caution"] == "flashing_red_stop"
    flash_yellow = turn_safety("YELLOW", "LEFT", "FLASHING_YELLOW")
    assert flash_yellow["go"] is False and flash_yellow["caution"] == "flashing_yellow_caution"
    green = turn_safety("GREEN", "STRAIGHT")
    assert green["go"] is False and green["observed_green"] is True
    assert green["caution"] is None
    assert not turn_safety("GREEN", "UNKNOWN")["observed_green"]
    assert not turn_safety("GREEN", "LEFT", "FLASHING_YELLOW")["observed_green"]


def test_right_threshold_does_not_emit_right_below_threshold():
    est = EgoLaneEstimator(
        model=None,
        min_confidence=0.4,
        class_thresholds={"LEFT": 0.3, "STRAIGHT": 0.4, "RIGHT": 0.8},
    )
    geo = {
        "bounds": {"left": [[0.3, 0.9]], "right": [[0.7, 0.9]]},
        "hint": "rightmost",
        "n_marks": 4,
    }
    out = est.decide({"LEFT": 0.05, "STRAIGHT": 0.2, "RIGHT": 0.45, "UNKNOWN": 0.3}, geo, "model")
    assert out.predicted_movement != "RIGHT"


def test_shared_lane_abstains_with_reason():
    est = EgoLaneEstimator(model=None, min_confidence=0.4)
    geo = {
        "bounds": {"left": [[0.3, 0.9]], "right": [[0.7, 0.9]]},
        "hint": "middle",
        "n_marks": 4,
    }
    out = est.decide({"LEFT": 0.1, "STRAIGHT": 0.2, "RIGHT": 0.1, "UNKNOWN": 0.6}, geo, "model")
    assert out.predicted_movement == "UNKNOWN"
    assert out.abstention_reason == "shared_or_ambiguous_lane"


# Visual CNN backend -------------------------------------------------------------

from mylight.association import ego_lane_model as elm  # noqa: E402


def _tiny_cnn(tmp_path, thresholds=None, window=3):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = elm.build_torch_model("mobilenet_v3_small", pretrained=False).eval()
    path = str(tmp_path / "ego_lane_cnn.onnx")
    torch.onnx.export(
        model,
        torch.zeros(1, 3, elm.INPUT_H, elm.INPUT_W),
        path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    meta = {
        "classes": list(elm.CNN_CLASSES),
        "temperature": 1.5,
        "class_thresholds": thresholds or {"LEFT": 0.3, "STRAIGHT": 0.45, "RIGHT": 0.4},
        "smooth_window": window,
        "input_size_wh": [elm.INPUT_W, elm.INPUT_H],
    }
    with open(str(tmp_path / "ego_lane_cnn.json"), "w") as f:
        json.dump(meta, f)
    return model, path


def test_cnn_onnx_forward_matches_torch_and_feeds_estimator(tmp_path):
    torch = pytest.importorskip("torch")
    model, path = _tiny_cnn(tmp_path)
    img = road_frame()
    with torch.no_grad():
        ref = model(torch.from_numpy(elm.to_input(img))).numpy()[0]
    onnx_model = elm.OnnxEgoLaneModel(path)
    assert np.abs(onnx_model.logits(img) - ref).max() < 1e-3
    est = EgoLaneEstimator.load(path)
    assert est.cnn is not None and est.has_model and est.smooth_window == 3
    out = est.estimate(img)
    assert out.source == "cnn"
    assert out.predicted_movement in CLASSES
    assert abs(sum(out.probabilities.values()) - 1.0) < 1e-6
    assert out.lane_bounds is not None  # lane geometry still drawn for the viewer


def test_cnn_is_opt_in(tmp_path, monkeypatch):
    _tiny_cnn(tmp_path)
    monkeypatch.delenv("MYLIGHT_EGO_LANE_CNN", raising=False)
    monkeypatch.setenv("MYLIGHT_EGO_LANE_MODEL", str(tmp_path / "missing.pkl"))
    assert EgoLaneEstimator.load().cnn is None
    monkeypatch.setenv("MYLIGHT_EGO_LANE_CNN", str(tmp_path / "ego_lane_cnn.onnx"))
    assert EgoLaneEstimator.load().cnn is not None
    monkeypatch.setenv("MYLIGHT_EGO_LANE_CNN", str(tmp_path / "absent.onnx"))
    assert EgoLaneEstimator.load().cnn is None


@pytest.mark.parametrize(
    "probs,expected",
    [
        ([0.70, 0.10, 0.10, 0.10], "LEFT"),
        ([0.10, 0.10, 0.70, 0.10], "RIGHT"),
        ([0.10, 0.70, 0.10, 0.10], "STRAIGHT"),
        ([0.10, 0.20, 0.10, 0.60], "UNKNOWN"),  # shared lane
        ([0.38, 0.32, 0.20, 0.10], "UNKNOWN"),  # LEFT below its threshold
    ],
)
def test_cnn_decision_per_class(probs, expected):
    thr = {"LEFT": 0.4, "STRAIGHT": 0.45, "RIGHT": 0.4}
    assert elm.decide_movement(np.array([probs]), thr)[0] == expected


def test_causal_smoothing_stays_inside_each_clip():
    p = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    sm = elm.causal_smooth(p, ["a", "a", "b", "b"], 3)
    assert np.allclose(sm[1], [0.5, 0.5, 0, 0])
    assert np.allclose(sm[2], [0, 0, 1.0, 0])  # new clip, no carry-over
    assert np.allclose(elm.causal_smooth(p, ["a"] * 4, 1), p)


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 4000)
    logits = rng.normal(0, 1, (4000, 4))
    logits[np.arange(4000), y] += 1.0
    logits *= 4.0  # overconfident
    t = elm.fit_temperature(logits, y)
    assert t > 2.0
    before = elm.expected_calibration_error(elm.softmax(logits), y)
    after = elm.expected_calibration_error(elm.softmax(logits, t), y)
    assert after < before and after < 0.05


def test_flip_label_swaps_turns_only():
    assert elm.FLIP_LABEL["LEFT"] == "RIGHT" and elm.FLIP_LABEL["RIGHT"] == "LEFT"
    assert elm.FLIP_LABEL["STRAIGHT"] == "STRAIGHT" and elm.FLIP_LABEL["UNKNOWN"] == "UNKNOWN"


def test_lowlight_is_deterministic_and_darker():
    img = road_frame(w=400, h=520)
    a = elm.lowlight(img, seed=3)
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, elm.lowlight(img, seed=3))
    assert a.mean() < img.mean()
