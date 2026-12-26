"""End-to-end MyLight frame pipeline with per-stage timing.

detector (tiled_upper) -> classifier -> tracker + temporal state -> association.

Runs on ONNX Runtime CPU. Stage timings: ``preprocess`` (tiling, crops,
normalisation), ``detection`` (detector graph, decoding, NMS),
``classification`` (classifier graph, abstention), ``temporal`` (tracking and
state estimation), ``association`` (pair features, scorer, decision rule and
both baselines) and ``total``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from mylight.association.baselines import (
    GenericAnyGreenBaseline,
    NearestPlausibleHeuristicBaseline,
)
from mylight.association.features import LIT_COLORS, Candidate, LaneContext
from mylight.association.learned import LearnedAssociation, load_association
from mylight.perception.classifier import (
    Thresholds,
    crop_with_context,
    interpret,
    letterbox,
    onnx_classifier_backend,
    softmax,
    to_input,
)
from mylight.perception.detector import (
    SignalHeadDetector,
    decode,
    extract_tiles,
    merge_tile_detections,
    nms,
    onnx_backend,
)
from mylight.perception.detector import to_input as det_to_input
from mylight.perception.taxonomy import BoundingBox, IntendedMovement
from mylight.temporal.state_estimator import (
    Observation,
    SignalStateEstimator,
    lamp_brightness,
)
from mylight.temporal.tracker import SignalTracker

DEFAULT_ARTIFACTS = "training/artifacts"
CLS_THRESHOLDS = Thresholds(color=0.63, shape=0.30, direction=0.47)
DET_THRESHOLDS = {"tiled_upper": 0.40, "full_frame": 0.35}
ONNX_FILES = {
    ("tiled_upper", "fp32"): "detector_tiles4_736x832_fp32.onnx",
    ("tiled_upper", "int8"): "detector_tiles4_736x832_int8.onnx",
    ("full_frame", "fp32"): "detector_full_1024x800_fp32.onnx",
    ("full_frame", "int8"): "detector_full_1024x800_int8.onnx",
    ("classifier", "fp32"): "classifier_b8_96_fp32.onnx",
    ("classifier", "int8"): "classifier_b8_96_int8.onnx",
}
STAGES = ("preprocess", "detection", "classification", "temporal", "association", "total")


@dataclass
class FrameResult:
    index: int
    timestamp: float
    movement: str
    signals: list[dict]
    baseline_a: dict
    baseline_b: dict
    mylight: dict
    latency_ms: dict[str, float]
    name: str = ""
    movement_mode: str = ""
    ego_lane: dict | None = None

    def to_dict(self) -> dict:
        out = {
            "index": self.index,
            "name": self.name,
            "timestamp": round(self.timestamp, 4),
            "movement": self.movement,
            "signals": self.signals,
            "baseline_a": self.baseline_a,
            "baseline_b": self.baseline_b,
            "mylight": self.mylight,
            "latency_ms": {k: round(v, 3) for k, v in self.latency_ms.items()},
        }
        if self.ego_lane is not None:
            out["movement_mode"] = "AUTO"
            out["ego_lane"] = self.ego_lane
            out["inferred_movement"] = self.ego_lane["inferred_movement"]
            out["ego_lane_confidence"] = self.ego_lane["confidence"]
            out["lane_bounds"] = self.ego_lane["lane_bounds"]
            out["ego_lane_abstention_reason"] = self.ego_lane["abstention_reason"]
        return out


def sig_box(cand) -> list[float]:
    b = cand.box
    return [float(b.x_min), float(b.y_min), float(b.x_max), float(b.y_max)]


@dataclass
class MyLightPipeline:
    detector: SignalHeadDetector
    classifier_backend: object
    association: LearnedAssociation
    tracker: SignalTracker = field(default_factory=lambda: SignalTracker(max_age=5))
    estimators: dict[int, SignalStateEstimator] = field(default_factory=dict)
    thresholds: Thresholds = CLS_THRESHOLDS
    use_temporal_colour: bool = True
    ego_lane: object = None

    @classmethod
    def from_artifacts(
        cls,
        artifacts: str = DEFAULT_ARTIFACTS,
        precision: str = "fp32",
        mode: str = "tiled_upper",
        threads: int | None = 4,
        association_kind: str | None = None,
    ) -> MyLightPipeline:
        onnx_dir = os.path.join(artifacts, "onnx")
        det_path = os.path.join(onnx_dir, ONNX_FILES[(mode, precision)])
        cls_path = os.path.join(onnx_dir, ONNX_FILES[("classifier", precision)])
        for p in (det_path, cls_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing model file {p}")
        detector = SignalHeadDetector(
            onnx_backend(det_path, threads), mode=mode, score_threshold=DET_THRESHOLDS[mode]
        )
        assoc = load_association(os.path.join(artifacts, "association"), association_kind)
        return cls(detector, onnx_classifier_backend(cls_path, threads), assoc)

    def reset(self) -> None:
        self.tracker.reset()
        self.estimators.clear()
        if self.ego_lane is not None:
            self.ego_lane.reset()

    def _detect(self, image: np.ndarray, lat: dict) -> tuple[np.ndarray, np.ndarray]:
        det = self.detector
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        if det.mode == "full_frame":
            in_w, in_h = det.full_frame_size
            scale = min(in_w / w, in_h / h)
            rw, rh = round(w * scale), round(h * scale)
            resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
            batch = np.zeros((1, 3, in_h, in_w), np.float32)
            batch[0, :, :rh, :rw] = det_to_input(resized)
            t1 = time.perf_counter()
            peaks, reg = det.backend(batch)
            boxes, scores = decode(peaks[0], reg[0], det.score_threshold)
            boxes /= scale
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
            keep = nms(boxes, scores, det.nms_iou)
            boxes, scores = boxes[keep], scores[keep]
        else:
            tiles = det.tiles_for(w, h)
            batch = extract_tiles(image, tiles)
            t1 = time.perf_counter()
            peaks, reg = det.backend(batch)
            per_tile = [decode(peaks[k], reg[k], det.score_threshold) for k in range(len(tiles))]
            boxes, scores = merge_tile_detections(per_tile, tiles, w, h, det.nms_iou)
        t2 = time.perf_counter()
        lat["preprocess"] += (t1 - t0) * 1e3
        lat["detection"] += (t2 - t1) * 1e3
        return boxes, scores

    def _classify(self, image: np.ndarray, boxes: list[BoundingBox], lat: dict):
        if not boxes:
            return []
        t0 = time.perf_counter()
        batch = np.stack([to_input(letterbox(crop_with_context(image, b))) for b in boxes])
        t1 = time.perf_counter()
        c, s, d = self.classifier_backend(batch)
        c, s, d = softmax(c), softmax(s), softmax(d)
        preds = [
            interpret(c[k], s[k], d[k], boxes[k].width, self.thresholds) for k in range(len(boxes))
        ]
        t2 = time.perf_counter()
        lat["preprocess"] += (t1 - t0) * 1e3
        lat["classification"] += (t2 - t1) * 1e3
        return preds

    def process(
        self,
        image: np.ndarray,
        timestamp: float,
        movement: str = "UNKNOWN",
        lane: LaneContext | None = None,
        index: int = 0,
        name: str = "",
    ) -> FrameResult:
        lat = dict.fromkeys(STAGES, 0.0)
        t_start = time.perf_counter()
        h, w = image.shape[:2]
        raw_boxes, scores = self._detect(image, lat)
        boxes = [BoundingBox(*map(float, b)) for b in raw_boxes]
        preds = self._classify(image, boxes, lat)

        t0 = time.perf_counter()
        app = [[p.color_probs[c] for c in LIT_COLORS] for p in preds]
        track_ids = self.tracker.update(boxes, timestamp, app)
        live = {t.track_id for t in self.tracker.tracks}
        for tid in list(self.estimators):
            if tid not in live:
                del self.estimators[tid]
        cands, states = [], []
        for b, p, s, tid in zip(boxes, preds, scores, track_ids, strict=True):
            x0, y0 = int(max(0, b.x_min)), int(max(0, b.y_min))
            bright = lamp_brightness(image[y0 : int(b.y_max) + 1, x0 : int(b.x_max) + 1])
            conf = p.color_probs.get(str(p.color), 0.0)
            est = self.estimators.setdefault(tid, SignalStateEstimator())
            st = est.update(
                Observation(timestamp, str(p.color), conf, str(p.shape), str(p.direction), bright)
            )
            cand = Candidate.from_prediction(b, p, float(s))
            cand.track_id = tid
            if self.use_temporal_colour and st.color in LIT_COLORS and cand.color != "OFF":
                cand.color = st.color  # debounced colour suppresses one-frame glitches
            cands.append(cand)
            states.append(st)
        lat["temporal"] = (time.perf_counter() - t0) * 1e3

        ego = None
        requested = movement
        if str(movement).upper() == "AUTO":
            from mylight.association.ego_lane import EgoLaneEstimator

            t_ego = time.perf_counter()
            if self.ego_lane is None:
                self.ego_lane = EgoLaneEstimator.load()
            ego = self.ego_lane.estimate(
                image,
                [
                    {
                        "box": sig_box(c),
                        "shape": c.shape,
                        "direction": c.direction,
                        "color": c.color,
                    }
                    for c in cands
                ],
            )
            movement = ego.predicted_movement
            lat["ego_lane"] = (time.perf_counter() - t_ego) * 1e3

        t0 = time.perf_counter()
        obs = [c.to_observation() for c in cands]
        mv = IntendedMovement(movement)
        res_a = GenericAnyGreenBaseline().predict(obs, mv)
        res_b = NearestPlausibleHeuristicBaseline(w).predict(obs, mv)
        dec = self.association.predict(cands, movement, lane, w, h)
        lat["association"] = (time.perf_counter() - t0) * 1e3
        lat["total"] = (time.perf_counter() - t_start) * 1e3

        governing = set(dec.governing)
        signals = []
        for i, (c, st, p) in enumerate(zip(cands, states, preds, strict=True)):
            signals.append(
                {
                    "track_id": c.track_id,
                    "box": [
                        round(v, 1) for v in (c.box.x_min, c.box.y_min, c.box.x_max, c.box.y_max)
                    ],
                    "det_score": round(c.score, 3),
                    "color": c.color,
                    "frame_color": str(p.color),
                    "color_conf": round(c.color_conf, 3),
                    "shape": c.shape,
                    "direction": c.direction,
                    "temporal_state": st.state,
                    "flashing_check": st.flashing_check,
                    "association_score": round(float(dec.scores[i]), 4) if dec.scores else None,
                    "governing": i in governing,
                    "abstain_reasons": p.abstain_reasons,
                }
            )
        flashing = sorted(
            {states[i].state for i in governing if states[i].state.startswith("FLASHING")}
        )
        my = dec.to_dict()
        my["temporal_state"] = flashing[0] if flashing else None
        if flashing and not dec.abstained:
            my["note"] = f"governing signal is {flashing[0].lower().replace('_', ' ')}"
        from mylight.association.safety import turn_safety

        safety = turn_safety(my["color"], movement, my["temporal_state"])
        my["go"] = safety["go"]
        my["observed_green"] = safety["observed_green"] and not dec.abstained
        my["caution"] = safety["caution"]

        def base(r) -> dict:
            return {
                "color": str(r.color),
                "abstained": r.abstained,
                "selected": r.selected_index,
                "reason": r.reason,
            }

        result = FrameResult(
            index, timestamp, movement, signals, base(res_a), base(res_b), my, lat, name
        )
        if ego is not None:
            result.movement_mode = "AUTO"
            result.ego_lane = ego.to_dict()
        elif str(requested).upper() != "AUTO":
            result.movement_mode = str(requested).upper()
        return result
