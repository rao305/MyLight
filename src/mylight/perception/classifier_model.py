"""PyTorch MobileNetV3-Small multi-head classifier and its training loss."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from mylight.perception.labels import COLORS, DIRECTIONS, IGNORE, SHAPES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MultiHeadSignalNet(nn.Module):
    def __init__(self, pretrained: bool = True, embed: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed = nn.Sequential(nn.Linear(576, embed), nn.Hardswish(), nn.Dropout(dropout))
        self.color = nn.Linear(embed, len(COLORS))
        self.shape = nn.Linear(embed, len(SHAPES))
        self.direction = nn.Linear(embed, len(DIRECTIONS))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (x - self.mean) / self.std
        z = self.embed(torch.flatten(self.pool(self.features(x)), 1))
        return self.color(z), self.shape(z), self.direction(z)


def class_weights(counts: np.ndarray, cap: float = 5.0) -> torch.Tensor:
    """Inverse-square-root frequency weights, normalised to mean 1 and capped."""
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / w[counts > 1].mean() if (counts > 1).any() else w
    return torch.tensor(np.clip(w, 1.0 / cap, cap), dtype=torch.float32)


def multihead_loss(
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum of per-head weighted cross-entropy; targets [N,3] with IGNORE masks."""
    total = logits[0].new_zeros(())
    parts = {}
    for k, name in enumerate(("color", "shape", "direction")):
        t = targets[:, k]
        if (t != IGNORE).any():
            loss = F.cross_entropy(
                logits[k].float(), t, weight=weights[k].to(logits[k].device), ignore_index=IGNORE
            )
            total = total + loss
            parts[name] = loss.item()
    return total, parts


def torch_classifier_backend(net: MultiHeadSignalNet, device: str = "cpu"):
    net = net.eval().to(device)

    @torch.inference_mode()
    def run(batch: np.ndarray):
        c, s, d = net(torch.from_numpy(batch).to(device))
        return c.float().cpu().numpy(), s.float().cpu().numpy(), d.float().cpu().numpy()

    return run


def export_onnx(net: MultiHeadSignalNet, path: str, batch: int = 8, size: int = 96) -> None:
    torch.onnx.export(
        net.eval().cpu(),
        torch.zeros(batch, 3, size, size),
        path,
        input_names=["crop"],
        output_names=["color", "shape", "direction"],
        opset_version=17,
        dynamo=False,
    )
