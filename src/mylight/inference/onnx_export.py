"""ONNX export and INT8 quantisation for the MyLight models.

* Detector (MobileNetV3-Large FPN) and classifier (MobileNetV3-Small) graphs are
  exported from their PyTorch checkpoints with static shapes (opset 17).
* The MLP association scorer is exported with a dynamic candidate axis.
* INT8 models are produced with ONNX Runtime: static QDQ quantisation
  calibrated on val inputs, or dynamic (weight-only) quantisation.

PyTorch is only needed for export; inference uses ONNX Runtime.
"""

from __future__ import annotations

import numpy as np


def export_detector(checkpoint: str, path: str, batch: int, height: int, width: int) -> None:
    import torch

    from mylight.perception.detector_model import SignalHeadNet, export_onnx

    net = SignalHeadNet(pretrained=False)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    export_onnx(net.eval(), path, batch, height, width)


def export_classifier(checkpoint: str, path: str, batch: int = 8) -> None:
    import torch

    from mylight.perception.classifier_model import MultiHeadSignalNet, export_onnx

    net = MultiHeadSignalNet(pretrained=False)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    export_onnx(net.eval(), path, batch=batch)


def export_association_mlp(npz_path: str, path: str) -> None:
    """Export the NumPy MLP scorer (standardise + 3 linear layers) to ONNX."""
    import torch
    from torch import nn

    with np.load(npz_path) as p:
        params = {k: torch.from_numpy(p[k].astype(np.float32)) for k in p.files}

    class Scorer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", params["mean"])
            self.register_buffer("std", params["std"])
            self.l1 = nn.Linear(*params["w1"].shape[::-1])
            self.l2 = nn.Linear(*params["w2"].shape[::-1])
            self.l3 = nn.Linear(*params["w3"].shape[::-1])
            for k, layer in (("1", self.l1), ("2", self.l2), ("3", self.l3)):
                layer.weight.data.copy_(params["w" + k])
                layer.bias.data.copy_(params["b" + k])

        def forward(self, x):
            h = (x - self.mean) / self.std
            h = torch.relu(self.l1(h))
            h = torch.relu(self.l2(h))
            return self.l3(h)[:, 0]

    model = Scorer().eval()
    torch.onnx.export(
        model,
        torch.zeros(4, params["mean"].shape[0]),
        path,
        input_names=["features"],
        output_names=["logit"],
        dynamic_axes={"features": {0: "candidates"}, "logit": {0: "candidates"}},
        opset_version=17,
        dynamo=False,
    )


class _Reader:
    def __init__(self, input_name: str, batches: list[np.ndarray]) -> None:
        self.input_name = input_name
        self.batches = iter(batches)

    def get_next(self):
        b = next(self.batches, None)
        return None if b is None else {self.input_name: b.astype(np.float32)}


def quantize_static_int8(
    fp32_path: str,
    out_path: str,
    batches: list[np.ndarray],
    per_channel: bool = True,
    method: str = "minmax",
) -> None:
    """Static QDQ INT8 (uint8 activations, int8 weights).

    ``method`` is "minmax" or "percentile" (99.99th percentile activation ranges).
    """
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    name = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    prep = out_path.replace(".onnx", "_prep.onnx")
    quant_pre_process(fp32_path, prep, skip_symbolic_shape=True)
    quantize_static(
        prep,
        out_path,
        _Reader(name, batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=(
            CalibrationMethod.Percentile if method == "percentile" else CalibrationMethod.MinMax
        ),
        extra_options={"CalibPercentile": 99.99} if method == "percentile" else {},
    )
    import os

    os.remove(prep)


def quantize_dynamic_int8(fp32_path: str, out_path: str) -> None:
    """Dynamic INT8: int8 weights, activations quantised at run time."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(fp32_path, out_path, weight_type=QuantType.QInt8)


def max_abs_diff(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
