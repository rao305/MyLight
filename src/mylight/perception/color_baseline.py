"""Simple HSV/RGB colour baseline for traffic-light crops.

The crop is split into vertical thirds for a vertical head (or horizontal thirds
for a horizontal head). The lit lamp is the third with the most saturated bright
pixels, and its colour comes from hue votes inside that third. Shape and arrow
direction are not estimated by this baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mylight.perception.taxonomy import SignalColor


@dataclass(frozen=True)
class ColorEstimate:
    color: SignalColor
    confidence: float
    lit_fraction: float


def _hue_masks(hsv: np.ndarray) -> dict[SignalColor, np.ndarray]:
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    bright = (s >= 70) & (v >= 90)
    red = bright & ((h <= 10) | (h >= 165))
    yellow = bright & (h >= 15) & (h <= 35)
    green = bright & (h >= 40) & (h <= 100)
    return {SignalColor.RED: red, SignalColor.YELLOW: yellow, SignalColor.GREEN: green}


def estimate_color(crop_bgr: np.ndarray, min_lit_fraction: float = 0.02) -> ColorEstimate:
    """Estimate the active lamp colour of a signal-head crop."""
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 2:
        return ColorEstimate(SignalColor.UNKNOWN, 0.0, 0.0)
    if crop_bgr.ndim == 2:
        crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    masks = _hue_masks(hsv)
    lit = masks[SignalColor.RED] | masks[SignalColor.YELLOW] | masks[SignalColor.GREEN]
    lit_fraction = float(lit.mean())
    if lit_fraction < min_lit_fraction:
        # Nothing clearly lit: dark head, glare or too small to tell.
        v = hsv[..., 2]
        if float(v.mean()) < 60:
            return ColorEstimate(SignalColor.OFF, 0.5, lit_fraction)
        return ColorEstimate(SignalColor.UNKNOWN, 0.0, lit_fraction)

    h, w = lit.shape
    vertical = h >= w
    parts = np.array_split(lit, 3, axis=0 if vertical else 1)
    idx = int(np.argmax([p.mean() if p.size else 0.0 for p in parts]))
    region = np.array_split(np.arange(h if vertical else w), 3)[idx]
    if vertical:
        sel = (slice(region[0], region[-1] + 1), slice(None))
    else:
        sel = (slice(None), slice(region[0], region[-1] + 1))
    votes = {c: int(m[sel].sum()) for c, m in masks.items()}
    total = sum(votes.values())
    if total == 0:
        return ColorEstimate(SignalColor.UNKNOWN, 0.0, lit_fraction)
    color = max(votes, key=votes.get)
    return ColorEstimate(color, votes[color] / total, lit_fraction)
