"""PyTorch signal-head detector: MobileNetV3-Large FPN with a stride-4 centre head.

Architecture (all BSD-3-Clause torchvision code, ImageNet-pretrained backbone):

* Backbone: torchvision ``mobilenet_v3_large`` features at strides 4, 8, 16
  and 32 (24, 40, 112 and 160 channels; the final 960-channel 1x1 conv is not
  used).
* Neck: top-down FPN with 1x1 lateral convs to 64 channels, nearest 2x
  upsampling and depthwise-separable 3x3 smoothing.
* Head on the stride-4 map: a centre heatmap (1 channel, focal loss on
  Gaussian targets) and a regression branch (log width, log height, x/y
  sub-cell offset; L1 loss at object centres).

The stride-4 output keeps lights that are only 5-15 px wide on separate grid
cells. Peaks are found with a 3x3 max-pool inside the graph, so the exported
ONNX model has only static tensors and no NMS op.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from mylight.perception.detector import OUTPUT_STRIDE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _dwsep(ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
        nn.BatchNorm2d(ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(ch, ch, 1, bias=False),
        nn.BatchNorm2d(ch),
        nn.ReLU(inplace=True),
    )


def _lateral(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


class SignalHeadNet(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 64) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        f = mobilenet_v3_large(weights=weights).features
        self.s4, self.s8, self.s16, self.s32 = f[:4], f[4:7], f[7:13], f[13:16]
        self.lat = nn.ModuleList([_lateral(c, width) for c in (24, 40, 112, 160)])
        self.smooth = nn.ModuleList([_dwsep(width) for _ in range(3)])
        self.heat = nn.Sequential(_dwsep(width), nn.Conv2d(width, 1, 1))
        self.reg = nn.Sequential(_dwsep(width), nn.Conv2d(width, 4, 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [N,3,H,W] RGB in [0,1], H and W divisible by 32.

        Returns heat logits [N,1,H/4,W/4] and regression [N,4,H/4,W/4].
        """
        x = (x - self.mean) / self.std
        c4 = self.s4(x)
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p = self.lat[3](c32)
        for lat, smooth, c in zip(
            (self.lat[2], self.lat[1], self.lat[0]), self.smooth, (c16, c8, c4), strict=True
        ):
            p = smooth(lat(c) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
        return self.heat(p), self.reg(p)


class DetectorExport(nn.Module):
    """Inference graph: sigmoid heatmap with 3x3 max-pool peak suppression."""

    def __init__(self, net: SignalHeadNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, reg = self.net(x)
        heat = torch.sigmoid(logits)
        peaks = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).to(heat.dtype)
        return peaks, reg


def torch_backend(net: SignalHeadNet, device: str = "cpu"):
    """Backend callable for :class:`mylight.perception.detector.SignalHeadDetector`."""
    model = DetectorExport(net).eval().to(device)

    @torch.inference_mode()
    def run(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        peaks, reg = model(torch.from_numpy(batch).to(device))
        return peaks.float().cpu().numpy(), reg.float().cpu().numpy()

    return run


def encode_targets(
    boxes: np.ndarray, in_h: int, in_w: int, min_sigma: float = 0.6, alpha: float = 0.54
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build training targets for one image.

    boxes: [K,4] xyxy in input pixels. Returns heat [1,h,w], reg [4,h,w],
    reg_mask [1,h,w] where h, w = in_h/4, in_w/4. The heatmap uses elliptical
    Gaussians whose spread follows the box size (TTFNet-style), and keeps the
    element-wise maximum where objects overlap.
    """
    h, w = in_h // OUTPUT_STRIDE, in_w // OUTPUT_STRIDE
    heat = np.zeros((1, h, w), np.float32)
    reg = np.zeros((4, h, w), np.float32)
    mask = np.zeros((1, h, w), np.float32)
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw < 1 or bh < 1:
            continue
        cx, cy = (x1 + x2) / 2 / OUTPUT_STRIDE, (y1 + y2) / 2 / OUTPUT_STRIDE
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < w and 0 <= iy < h):
            continue
        sx = max(min_sigma, alpha * bw / OUTPUT_STRIDE / 6)
        sy = max(min_sigma, alpha * bh / OUTPUT_STRIDE / 6)
        x0, x1_ = max(0, int(ix - 3 * sx)), min(w, int(ix + 3 * sx) + 2)
        y0, y1_ = max(0, int(iy - 3 * sy)), min(h, int(iy + 3 * sy) + 2)
        g = np.exp(
            -((xs[:, x0:x1_] - ix) ** 2) / (2 * sx * sx) - ((ys[y0:y1_] - iy) ** 2) / (2 * sy * sy)
        )
        heat[0, y0:y1_, x0:x1_] = np.maximum(heat[0, y0:y1_, x0:x1_], g)
        heat[0, iy, ix] = 1.0
        reg[:, iy, ix] = (np.log(bw), np.log(bh), cx - ix, cy - iy)
        mask[0, iy, ix] = 1.0
    return heat, reg, mask


def detection_loss(
    logits: torch.Tensor,
    reg: torch.Tensor,
    heat_t: torch.Tensor,
    reg_t: torch.Tensor,
    mask: torch.Tensor,
    size_weight: float = 1.0,
    offset_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CenterNet focal loss on the heatmap plus L1 on log size and offset."""
    logits = logits.float()
    reg = reg.float()
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = heat_t.eq(1).float()
    neg = 1 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred**2 * (1 - heat_t) ** 4 * neg
    num = pos.sum().clamp(min=1.0)
    focal = -(pos_loss.sum() + neg_loss.sum()) / num
    l1 = (reg - reg_t).abs() * mask
    size = l1[:, :2].sum() / num
    offset = l1[:, 2:].sum() / num
    total = focal + size_weight * size + offset_weight * offset
    return total, {"focal": focal.item(), "size": size.item(), "offset": offset.item()}


def export_onnx(net: SignalHeadNet, path: str, batch: int, height: int, width: int) -> None:
    """Export a static-shape ONNX graph (opset 17)."""
    model = DetectorExport(net).eval().cpu()
    dummy = torch.zeros(batch, 3, height, width)
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["image"],
        output_names=["peaks", "reg"],
        opset_version=17,
        dynamo=False,
    )
