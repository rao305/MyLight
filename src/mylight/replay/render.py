"""Side-by-side rendering: Baseline A (any-green) next to MyLight (lane-aware)."""

from __future__ import annotations

import cv2
import numpy as np

BGR = {
    "RED": (60, 60, 235),
    "YELLOW": (40, 200, 245),
    "GREEN": (90, 200, 60),
    "OFF": (130, 130, 130),
    "UNKNOWN": (170, 170, 170),
}
PANEL_BG = (32, 32, 32)


def _text(img, text, org, scale=0.6, color=(240, 240, 240), thick=1, outline=False):
    if outline:
        cv2.putText(
            img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA
        )
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _answer_label(ans: dict) -> tuple[str, tuple[int, int, int]]:
    if ans.get("abstained"):
        return "UNKNOWN (abstain)", BGR["UNKNOWN"]
    color = ans.get("color", "UNKNOWN")
    return color, BGR.get(color, BGR["UNKNOWN"])


def crop_box(result: dict, width: int, height: int, roi: tuple | None) -> tuple[int, int, int, int]:
    if roi is not None:
        return roi
    return 0, 0, width, height


def _panel(image, result, which, roi, out_w):
    x0, y0, x1, y1 = roi
    view = image[y0:y1, x0:x1].copy()
    scale = out_w / view.shape[1]
    view = cv2.resize(view, (out_w, round(view.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    sigs = result["signals"]
    if which == "baseline_a":
        selected = result["baseline_a"].get("selected")
        highlight = {selected} if selected is not None else set()
    else:
        highlight = {i for i, s in enumerate(sigs) if s.get("governing")}
    for i, s in enumerate(sigs):
        bx = s["box"]
        p1 = (round((bx[0] - x0) * scale), round((bx[1] - y0) * scale))
        p2 = (round((bx[2] - x0) * scale), round((bx[3] - y0) * scale))
        col = BGR.get(s["color"], BGR["UNKNOWN"])
        if i in highlight:
            pad = 6
            cv2.rectangle(
                view, (p1[0] - pad, p1[1] - pad), (p2[0] + pad, p2[1] + pad), (255, 255, 255), 3
            )
            cv2.rectangle(view, p1, p2, col, 3)
        else:
            cv2.rectangle(view, p1, p2, col, 1)
        if which == "mylight" and s.get("association_score") is not None:
            _text(
                view,
                f"{s['association_score']:.2f}",
                (p1[0], max(14, p1[1] - 10)),
                0.45,
                col,
                outline=True,
            )
    return view


def render_side_by_side(
    image: np.ndarray,
    result: dict,
    roi: tuple[int, int, int, int] | None = None,
    panel_width: int = 640,
    title: str = "",
) -> np.ndarray:
    """Composite frame: Baseline A panel | MyLight panel, with header and footer."""
    h, w = image.shape[:2]
    roi = crop_box(result, w, h, roi)
    left = _panel(image, result, "baseline_a", roi, panel_width)
    right = _panel(image, result, "mylight", roi, panel_width)
    header_h, footer_h, gap = 86, 54, 8
    ph = left.shape[0]
    canvas = np.full((header_h + ph + footer_h, 2 * panel_width + gap, 3), PANEL_BG, np.uint8)
    canvas[header_h : header_h + ph, :panel_width] = left
    canvas[header_h : header_h + ph, panel_width + gap :] = right
    mv = result.get("movement", "UNKNOWN")
    for k, (name, ans) in enumerate(
        (
            ("Baseline A: any green", result["baseline_a"]),
            ("MyLight: lane-aware", result["mylight"]),
        )
    ):
        x = k * (panel_width + gap) + 12
        _text(canvas, name, (x, 26), 0.65)
        label, col = _answer_label(ans)
        _text(canvas, f"{mv.lower()} lane -> {label}", (x, 58), 0.8, col, 2)
        if k == 1:
            conf = ans.get("confidence")
            detail = ans.get("reason", "")
            if conf is not None and not ans.get("abstained"):
                detail = f"conf {conf:.2f} | {detail}"
            if ans.get("temporal_state"):
                detail = f"{ans['temporal_state']} | {detail}"
            _text(canvas, detail[:70], (x, 80), 0.45, (210, 210, 210))
        else:
            _text(canvas, ans.get("reason", "")[:70], (x, 80), 0.45, (210, 210, 210))
    lat = result.get("latency_ms", {})
    foot = (
        f"{title}  t={result.get('timestamp', 0):.1f}s  "
        f"CPU total {lat.get('total', 0):.0f} ms (det {lat.get('detection', 0):.0f}, "
        f"cls {lat.get('classification', 0):.1f}, assoc {lat.get('association', 0):.1f})"
    )
    _text(canvas, foot, (12, header_h + ph + 22), 0.5, (200, 200, 200))
    _text(
        canvas,
        "Offline replay research prototype - not a driving aid",
        (12, header_h + ph + 44),
        0.45,
        (150, 150, 150),
    )
    return canvas
