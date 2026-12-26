"""Visual ego-lane movement classifier (CNN, exported to ONNX).

The classifier looks at the whole front-camera frame, resized to 288x384
(W x H, the Argoverse 2 ring_front_center aspect ratio), so it sees both the
road surface (lane lines, turn-pocket paint, pavement arrows) and the overhead
intersection context. It outputs logits for LEFT, STRAIGHT, RIGHT and UNKNOWN
(shared or ambiguous lane).

Runtime inference uses ONNX Runtime on CPU. Training code imports torch lazily,
so the runtime path never needs torch.

The artifact is two files: `ego_lane_cnn.onnx` and `ego_lane_cnn.json`. The
JSON holds the class order, the temperature fitted for calibration and the
per-class confidence thresholds, all chosen on location-clustered
cross-validation inside the training pool.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

CNN_CLASSES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
INPUT_W, INPUT_H = 288, 384
DEFAULT_ONNX = os.path.join("training", "artifacts", "ego_lane", "ego_lane_cnn.onnx")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Horizontal flip swaps the side of the road a turn pocket sits on.
FLIP_LABEL = {"LEFT": "RIGHT", "RIGHT": "LEFT", "STRAIGHT": "STRAIGHT", "UNKNOWN": "UNKNOWN"}


def resize_frame(
    image_bgr: np.ndarray, size_wh: tuple[int, int] = (INPUT_W, INPUT_H)
) -> np.ndarray:
    """Resize a BGR frame to the network input size (no crop)."""
    return cv2.resize(image_bgr, tuple(size_wh), interpolation=cv2.INTER_AREA)


def to_input(image_bgr: np.ndarray, size_wh: tuple[int, int] = (INPUT_W, INPUT_H)) -> np.ndarray:
    """BGR uint8 frame of any size -> float32 RGB NCHW in [0, 1]."""
    small = image_bgr
    if small.shape[:2] != (size_wh[1], size_wh[0]):
        small = resize_frame(image_bgr, size_wh)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def decide_movement(
    probs: np.ndarray, thresholds: dict[str, float], classes: tuple[str, ...] = CNN_CLASSES
) -> np.ndarray:
    """Per-row decision: the argmax movement if it clears its threshold, else UNKNOWN.

    probs is (N, len(classes)). A row whose argmax is UNKNOWN stays UNKNOWN
    (shared or ambiguous lane).
    """
    probs = np.atleast_2d(probs)
    arg = probs.argmax(1)
    out = np.array([classes[i] for i in arg], dtype=object)
    for c, t in thresholds.items():
        if c not in classes:
            continue
        j = classes.index(c)
        low = (arg == j) & (probs[:, j] < t)
        out[low] = "UNKNOWN"
    return out.astype(str)


def causal_smooth(probs: np.ndarray, sequence_ids, window: int) -> np.ndarray:
    """Mean of the last `window` probability vectors inside each sequence.

    Rows must be in time order within a sequence. window=1 returns probs.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if window <= 1:
        return probs.copy()
    out = np.empty_like(probs)
    seq = list(sequence_ids)
    start = 0
    for i in range(len(seq)):
        if i == 0 or seq[i] != seq[i - 1]:
            start = i
        lo = max(start, i - window + 1)
        out[i] = probs[lo : i + 1].mean(0)
    return out


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    probs = np.asarray(probs)
    conf = probs.max(1)
    correct = probs.argmax(1) == np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature that minimises the negative log-likelihood (grid + refine)."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)

    def nll(t: float) -> float:
        p = softmax(logits, t)
        return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())

    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 60))
    best = min(grid, key=nll)
    fine = np.linspace(best * 0.9, best * 1.1, 21)
    return float(min(fine, key=nll))


def lowlight(image_bgr: np.ndarray, seed: int = 0, strength: float = 1.0) -> np.ndarray:
    """Deterministic synthetic night / low-light version of a daytime frame.

    Darkening gamma and exposure, a warm sodium-lamp cast, two glare blobs
    (headlights / street lights) and signal-dependent sensor noise. Used only for
    the stress test; it is not a substitute for real night footage.
    """
    rng = np.random.default_rng(seed)
    x = image_bgr.astype(np.float32) / 255.0
    gamma = 1.0 + 1.2 * strength
    expo = 1.0 - 0.6 * strength
    x = np.clip(x, 1e-4, 1.0) ** gamma * expo
    x *= np.array([0.85, 1.0, 1.12], dtype=np.float32)  # BGR warm cast
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(2):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.4, 0.7) * h
        rad = rng.uniform(0.03, 0.07) * w
        amp = 0.8 * strength
        blob = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad**2))
        x += blob[..., None] * np.array([0.85, 0.95, 1.0], dtype=np.float32)
    x += rng.normal(0, 1, x.shape).astype(np.float32) * (0.01 + 0.03 * np.sqrt(np.clip(x, 0, 1)))
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def build_torch_model(backbone: str, pretrained: bool = True):
    """Torch module: normalisation + torchvision backbone + 4-way head.

    Input is float32 RGB NCHW in [0, 1]; output is raw logits.
    """
    import torch
    import torchvision.models as tvm
    from torch import nn

    n = len(CNN_CLASSES)
    if backbone == "mobilenet_v3_large":
        net = tvm.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
    elif backbone == "mobilenet_v3_small":
        net = tvm.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
    elif backbone == "resnet18":
        net = tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n)
    elif backbone == "resnet50":
        net = tvm.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n)
    elif backbone == "convnext_tiny":
        net = tvm.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
    elif backbone == "convnext_small":
        net = tvm.convnext_small(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
    elif backbone == "efficientnet_v2_s":
        net = tvm.efficientnet_v2_s(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n)
    else:
        raise ValueError(f"unknown backbone {backbone}")

    class EgoLaneNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
            self.net = net

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    return EgoLaneNet()


class OnnxEgoLaneModel:
    """ONNX Runtime wrapper returning calibrated class probabilities."""

    def __init__(self, onnx_path: str, meta: dict | None = None, threads: int = 2) -> None:
        import onnxruntime as ort

        if meta is None:
            with open(os.path.splitext(onnx_path)[0] + ".json") as f:
                meta = json.load(f)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.classes = tuple(meta.get("classes", CNN_CLASSES))
        self.size_wh = tuple(meta.get("input_size_wh", (INPUT_W, INPUT_H)))
        self.temperature = float(meta.get("temperature", 1.0))
        self.class_thresholds = {
            str(k): float(v) for k, v in meta.get("class_thresholds", {}).items()
        }
        self.meta = meta

    @classmethod
    def load(cls, path: str | None = None) -> OnnxEgoLaneModel | None:
        path = path or os.environ.get("MYLIGHT_EGO_LANE_CNN", DEFAULT_ONNX)
        meta_path = os.path.splitext(path)[0] + ".json"
        if not (os.path.exists(path) and os.path.exists(meta_path)):
            return None
        return cls(path)

    def logits(self, image_bgr: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: to_input(image_bgr, self.size_wh)})[0]
        return np.asarray(out[0], dtype=np.float64)

    def probabilities(self, image_bgr: np.ndarray) -> dict[str, float]:
        p = softmax(self.logits(image_bgr), self.temperature)
        return {c: float(v) for c, v in zip(self.classes, p, strict=True)}
