"""Ego-lane and movement inference from a single front-camera frame.

The estimator uses only the image, plus optionally the signal heads already
detected in the upper part of the frame:

1. Painted lane markings (bright, low-saturation paint and yellow paint) are
   found in the lower road region. Their positions are measured on evenly spaced
   scan rows. The markings that bracket the image centre near the bottom give
   the ego-lane boundaries (lane_bounds) and where the ego lane sits across
   the road (lane_position_hint).
2. A fixed feature vector combines those markings, a coarse paint occupancy
   grid, yellow-line statistics, Hough-segment slopes and the layout of the
   detected signal heads.
3. A small scikit-learn classifier on that feature vector predicts the
   movement the ego lane permits. An optional visual CNN on the whole frame
   (mylight.association.ego_lane_model, ONNX on CPU) can be used instead.
   A lane that permits more than one movement (a shared lane) does not
   reveal the driver's intent, so the estimator returns UNKNOWN with an
   abstention_reason. Without a trained artifact a conservative visual
   fallback is used.

Map data and lane topology are never inputs; they only provide training labels.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field

import cv2
import numpy as np

CLASSES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")
DEFAULT_ARTIFACT = os.path.join("training", "artifacts", "ego_lane", "ego_lane_model.pkl")
DEFAULT_CNN = os.path.join("training", "artifacts", "ego_lane", "ego_lane_cnn.onnx")
WORK_WIDTH = 320
N_ROWS = 12
ROW_TOP = 0.05
ROW_BOTTOM = 0.84  # frame rows ~0.57-0.93; below that the bonnet dominates
X_LO, X_HI = -0.6, 1.6  # scan range in units of image width
N_XBINS = 22


@dataclass
class EgoLaneEstimate:
    predicted_movement: str
    confidence: float
    probabilities: dict[str, float]
    lane_bounds: dict | None
    lane_position_hint: str
    abstention_reason: str | None = None
    source: str = "model"
    raw_movement: str = "UNKNOWN"
    features: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "inferred_movement": self.predicted_movement,
            "raw_movement": self.raw_movement,
            "confidence": round(float(self.confidence), 4),
            "probabilities": {k: round(float(v), 4) for k, v in self.probabilities.items()},
            "lane_bounds": self.lane_bounds,
            "lane_position_hint": self.lane_position_hint,
            "abstention_reason": self.abstention_reason,
            "source": self.source,
        }


ROI_TOP = 0.55  # lower road region: bottom ~45% of the frame
WORK_HEIGHT = 160


def _norm(img: np.ndarray) -> np.ndarray:
    """Crop the lower road region and shrink it to WORK_WIDTH x WORK_HEIGHT."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h = img.shape[0]
    roi = img[int(h * ROI_TOP) :]
    return cv2.resize(roi, (WORK_WIDTH, WORK_HEIGHT), interpolation=cv2.INTER_AREA)


def _to_frame_y(y_roi: float) -> float:
    return ROI_TOP + (1.0 - ROI_TOP) * y_roi


def paint_masks(small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Binary masks (uint8 0/1) of white/bright paint and of yellow paint.

    A morphological top-hat keeps thin bright structures (lane lines, arrows) and
    drops large bright areas such as the bonnet, sky or pale vehicles.
    """
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hls = cv2.cvtColor(small, cv2.COLOR_BGR2HLS)
    hue = hls[..., 0].astype(np.int16)
    lig, sat = hls[..., 1], hls[..., 2]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    top_l = cv2.morphologyEx(lig, cv2.MORPH_TOPHAT, k)
    white = (top > 22) & (sat < 80)
    yellow = (top_l > 15) & (sat > 50) & (hue >= 10) & (hue <= 40)
    return white.astype(np.uint8), yellow.astype(np.uint8)


def scan_markings(small: np.ndarray):
    """Paint masks and, per scan row, marking runs (x_norm, width_norm, yellowness)."""
    white, yellow = paint_masks(small)
    paint = ((white > 0) | (yellow > 0)).astype(np.uint8)
    h, w = paint.shape
    rows_y = np.linspace(ROW_TOP, ROW_BOTTOM, N_ROWS)
    runs: list[list[tuple[float, float, float]]] = []
    for yn in rows_y:
        y = int(round(yn * (h - 1)))
        band = slice(max(0, y - 2), min(h, y + 3))
        line = paint[band].max(axis=0)
        yel = yellow[band].max(axis=0)
        found: list[tuple[float, float, float]] = []
        x = 0
        while x < w:
            if line[x]:
                x0 = x
                while x < w and line[x]:
                    x += 1
                width = (x - x0) / w
                if 0.002 <= width <= 0.12:
                    found.append(((x0 + x) / 2 / w, width, float(yel[x0:x].mean())))
            else:
                x += 1
        runs.append(found)
    return rows_y, runs, paint, yellow


def _nearest(run, side: str):
    if side == "left":
        c = [r for r in run if r[0] < 0.5]
        return max(c, key=lambda r: r[0]) if c else None
    c = [r for r in run if r[0] >= 0.5]
    return min(c, key=lambda r: r[0]) if c else None


def _consistent(pts: list) -> list:
    """Keep boundary points from the bottom up until the marking jumps to another lane."""
    out: list = []
    for p in reversed(pts):
        if out and abs(p[1] - out[-1][1]) > 0.12:
            break
        out.append(p)
    return list(reversed(out))


def lane_geometry(rows_y, runs) -> dict:
    """Ego-lane boundaries from the markings bracketing the bottom centre."""
    left_pts, right_pts = [], []
    for yn, run in zip(rows_y, runs, strict=True):
        left = _nearest(run, "left")
        right = _nearest(run, "right")
        if left is not None:
            left_pts.append((float(yn), left[0], left[2]))
        if right is not None:
            right_pts.append((float(yn), right[0], right[2]))
    left_pts, right_pts = _consistent(left_pts), _consistent(right_pts)
    lower = runs[-max(1, N_ROWS // 3) :]
    n_left = float(np.mean([sum(1 for r in run if r[0] < 0.5) for run in lower]))
    n_right = float(np.mean([sum(1 for r in run if r[0] >= 0.5) for run in lower]))
    bounds = None
    if len(left_pts) >= 2 or len(right_pts) >= 2:
        bounds = {
            "left": [[round(p[1], 4), round(_to_frame_y(p[0]), 4)] for p in left_pts],
            "right": [[round(p[1], 4), round(_to_frame_y(p[0]), 4)] for p in right_pts],
            "left_yellow": round(float(np.mean([p[2] for p in left_pts])), 3) if left_pts else None,
            "right_yellow": round(float(np.mean([p[2] for p in right_pts])), 3)
            if right_pts
            else None,
            "normalised": True,
        }
    if bounds is None:
        hint = "unknown"
    elif n_left <= 1 and n_right <= 1:
        hint = "single_lane"
    elif n_left <= 1:
        hint = "leftmost"
    elif n_right <= 1:
        hint = "rightmost"
    else:
        hint = "middle"
    return {
        "bounds": bounds,
        "hint": hint,
        "n_left": n_left,
        "n_right": n_right,
        "left_pts": left_pts,
        "right_pts": right_pts,
        "n_marks": sum(len(r) for r in runs),
    }


def _signal_features(signals: list[dict] | None, width: float) -> list[float]:
    feats = [0.0] * 10
    if not signals:
        return feats
    xs = []
    left_arrow = right_arrow = circular = 0
    for s in signals:
        b = s["box"]
        xs.append(((b[0] + b[2]) / 2) / width)
        shape, direction = str(s.get("shape", "UNKNOWN")), str(s.get("direction", "UNKNOWN"))
        if shape == "ARROW" and direction == "LEFT":
            left_arrow += 1
        elif shape == "ARROW" and direction == "RIGHT":
            right_arrow += 1
        elif shape in ("CIRCLE", "CIRCULAR"):
            circular += 1
    xa = np.asarray(xs)
    n = len(xs)
    return [
        1.0,
        min(n, 12) / 12,
        float(xa.min()),
        float(xa.max()),
        float(xa.mean()),
        float(xa.max() - xa.min()),
        float(np.mean(xa < 0.5)),
        left_arrow / n,
        right_arrow / n,
        circular / n,
    ]


def pocket_features(
    white: np.ndarray,
    yellow: np.ndarray,
    geo: dict,
    signals: list[dict] | None,
    width: float,
) -> list[float]:
    """Left-turn pocket cues from the lower-road paint masks and detected heads.

    Works with or without detected signals. Signal colour is used only when the
    caller supplies it.
    """
    h, w = white.shape
    f: list[float] = []
    lo = slice(int(h * 0.25), h)
    for mask in (yellow, white):
        m = mask[lo].astype(np.float32)
        parts = [
            float(m[:, : w // 3].mean()),
            float(m[:, w // 3 : 2 * w // 3].mean()),
            float(m[:, 2 * w // 3 :].mean()),
        ]
        f += parts + [parts[0] - parts[2], parts[0] - parts[1]]
    bounds = geo["bounds"] or {}
    ly = float(bounds.get("left_yellow") or 0.0)
    ry = float(bounds.get("right_yellow") or 0.0)
    f += [ly, ry, ly - ry]
    if geo["left_pts"] and geo["right_pts"]:
        lx = float(np.mean([p[1] for p in geo["left_pts"]]))
        rx = float(np.mean([p[1] for p in geo["right_pts"]]))
        f += [(lx + rx) / 2 - 0.5, rx - lx, 0.5 - lx, rx - 0.5]
        x0, x1 = lx, rx
    else:
        f += [0.0, 0.0, 0.0, 0.0]
        x0, x1 = 0.32, 0.68
    n, lab, stats, cent = cv2.connectedComponentsWithStats(white, 8)
    ego_n = ego_a = side_n = arrow_l = 0
    for k in range(1, n):
        x, y, ww, hh, area = stats[k]
        if area < 18 or y + hh < h * 0.3:
            continue
        fill = area / (ww * hh + 1e-6)
        aspect = ww / max(hh, 1)
        compact = fill > 0.22 and 0.3 < aspect < 3.2 and ww >= 5 and hh >= 6 and area <= 1800
        if not compact:
            continue
        cx = float(cent[k][0]) / w
        if x0 - 0.03 <= cx <= x1 + 0.03:
            ego_n += 1
            ego_a += int(area)
        else:
            side_n += 1
        comp = lab[y : y + hh, x : x + ww] == k
        top = comp[: max(1, hh // 3)]
        bot = comp[2 * hh // 3 :]
        tc = np.where(top.any(0))[0]
        bc = np.where(bot.any(0))[0]
        if len(tc) and len(bc) and hh >= ww * 0.7:
            left_ext = int(bc[0] - tc[0])
            right_ext = int(tc[-1] - bc[-1])
            if left_ext > right_ext + 1 and left_ext > 2 and x0 - 0.08 <= cx <= x1 + 0.08:
                arrow_l += 1
    f += [float(ego_n), ego_a / 500.0, float(side_n), float(arrow_l), float(ego_n - side_n)]
    band = yellow[int(h * 0.45) :]
    cols = np.where(band.sum(0) > 2)[0]
    f += [float(cols.max() / w) if len(cols) else 0.0, float(len(cols) > 0)]

    if not signals:
        return f + [0.0] * 15
    xs = []
    left_arrow = ul_left = circ = 0
    items = []
    for sig in signals:
        b = sig["box"]
        cx = ((b[0] + b[2]) / 2) / width
        xs.append(cx)
        shape = str(sig.get("shape", "UNKNOWN"))
        direction = str(sig.get("direction", "UNKNOWN"))
        if shape == "ARROW" and direction == "LEFT":
            left_arrow += 1
            if cx < 0.5:
                ul_left += 1
        if shape in ("CIRCLE", "CIRCULAR"):
            circ += 1
        items.append((cx, str(sig.get("color", "UNKNOWN")), shape, direction))
    xa = np.asarray(xs)
    n_s = len(xs)
    lm = items[int(np.argmin(xa))]
    rest = [c[1] for c in items if c is not lm and c[1] in ("RED", "YELLOW", "GREEN")]
    diff_color = float(
        bool(rest)
        and lm[1] in ("RED", "YELLOW", "GREEN")
        and lm[1] != max(set(rest), key=rest.count)
    )
    diff_shape = float(
        lm[2] == "ARROW" and any(c[2] in ("CIRCLE", "CIRCULAR") for c in items if c is not lm)
    )
    f += [
        1.0,
        min(n_s, 12) / 12,
        float(xa.min()),
        float(xa.max()),
        float(xa.mean()),
        float(xa.max() - xa.min()),
        float(np.mean(xa < 0.5)),
        left_arrow / n_s,
        ul_left / n_s,
        circ / n_s,
        float(lm[2] == "ARROW"),
        float(lm[3] == "LEFT"),
        diff_color,
        diff_shape,
        0.5 - float(xa.min()),
    ]
    return f


def extract_features(
    image: np.ndarray, signals: list[dict] | None = None
) -> tuple[np.ndarray, dict]:
    """Feature vector for one BGR frame and the lane geometry behind lane_bounds."""
    small = _norm(image)
    rows_y, runs, paint, yellow = scan_markings(small)
    geo = lane_geometry(rows_y, runs)
    feats: list[float] = []
    edges = np.linspace(X_LO, X_HI, N_XBINS + 1)
    for run in runs:
        occ = np.zeros(N_XBINS)
        yel = np.zeros(N_XBINS)
        for x, _, yc in run:
            b = int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, N_XBINS - 1))
            occ[b] = 1.0
            yel[b] = max(yel[b], yc)
        feats += occ.tolist() + yel.tolist()
    for run in runs:
        left = _nearest(run, "left")
        right = _nearest(run, "right")
        feats += [
            0.5 - left[0] if left else -1.0,
            right[0] - 0.5 if right else -1.0,
            float(left is not None),
            float(right is not None),
            left[2] if left else 0.0,
            right[2] if right else 0.0,
            float(sum(1 for r in run if r[0] < 0.5)),
            float(sum(1 for r in run if r[0] >= 0.5)),
        ]
    for key in ("left_pts", "right_pts"):
        pts = geo[key]
        slope = 0.0
        if len(pts) >= 3:
            ys = np.array([p[0] for p in pts])
            xs = np.array([p[1] for p in pts])
            slope = float(np.polyfit(ys, xs, 1)[0])
        feats += [slope, len(pts) / N_ROWS]
    h = paint.shape[0]
    grid = cv2.resize(
        paint[int(h * 0.5) :].astype(np.float32), (16, 6), interpolation=cv2.INTER_AREA
    )
    feats += grid.ravel().tolist()
    ygrid = cv2.resize(
        yellow[int(h * 0.5) :].astype(np.float32), (16, 3), interpolation=cv2.INTER_AREA
    )
    feats += (ygrid.ravel() / 255.0).tolist()
    feats += [
        float(paint[int(h * 0.5) :].mean()),
        float(yellow[int(h * 0.5) :].mean() / 255.0),
        geo["n_left"],
        geo["n_right"],
        geo["n_left"] - geo["n_right"],
    ]
    lines = cv2.HoughLinesP(
        paint[int(h * 0.45) :] * 255, 1, np.pi / 180, 30, minLineLength=25, maxLineGap=6
    )
    hist = np.zeros(8)
    n_lines = 0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            if 15 < ang < 165:
                hist[int(ang // 22.5) % 8] += 1
                n_lines += 1
    if n_lines:
        hist /= n_lines
    feats += hist.tolist() + [min(n_lines, 60) / 60]
    feats += _signal_features(signals, float(image.shape[1]))
    white = ((paint > 0) & (yellow == 0)).astype(np.uint8)
    pocket = pocket_features(white, yellow, geo, signals, float(image.shape[1]))
    feats += pocket
    geo["pocket_left_arrow_marks"] = float(pocket[20])
    geo["pocket_left_yellow"] = float(pocket[10])
    return np.asarray(feats, dtype=np.float32), geo


class EgoLaneEstimator:
    """Estimate the ego lane and the movement it permits from one frame."""

    def __init__(
        self,
        model=None,
        classes: tuple[str, ...] = CLASSES,
        min_confidence: float = 0.5,
        smooth_window: int = 1,
        class_thresholds: dict[str, float] | None = None,
        cnn=None,
    ) -> None:
        self.model = model
        self.cnn = cnn
        self.classes = tuple(classes)
        self.min_confidence = float(min_confidence)
        self.class_thresholds = (
            {str(k): float(v) for k, v in class_thresholds.items()}
            if class_thresholds is not None
            else None
        )
        self.smooth_window = max(1, int(smooth_window))
        self._history: list[np.ndarray] = []

    @classmethod
    def load(cls, path: str | None = None, smooth_window: int | None = None) -> EgoLaneEstimator:
        """Load the best available estimator.

        The default is the feature classifier pickle, then the conservative
        visual fallback. The visual CNN (ONNX + JSON next to it) is opt-in: pass
        a .onnx path or set MYLIGHT_EGO_LANE_CNN. On location-clustered training
        CV the CNN recalled fewer LEFT lanes than the feature classifier, so it
        is not the default. smooth_window
        defaults to the window chosen on cross-validation for the CNN and to 5
        for the feature classifier.
        """
        from mylight.association.ego_lane_model import OnnxEgoLaneModel

        cnn_path = None
        if path is None:
            cnn_path = os.environ.get("MYLIGHT_EGO_LANE_CNN")
            path = os.environ.get("MYLIGHT_EGO_LANE_MODEL", DEFAULT_ARTIFACT)
        elif path.endswith(".onnx"):
            cnn_path, path = path, None
        if cnn_path:
            cnn = OnnxEgoLaneModel.load(cnn_path)
            if cnn is not None:
                window = smooth_window or int(cnn.meta.get("smooth_window", 1))
                return cls(
                    None,
                    tuple(cnn.classes),
                    0.5,
                    window,
                    class_thresholds=cnn.class_thresholds,
                    cnn=cnn,
                )
        window = smooth_window or 5
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                art = pickle.load(f)
            return cls(
                art["model"],
                tuple(art["classes"]),
                float(art["min_confidence"]),
                window,
                class_thresholds=art.get("class_thresholds"),
            )
        return cls(None, CLASSES, 0.5, window)

    @property
    def has_model(self) -> bool:
        return self.model is not None or self.cnn is not None

    def reset(self) -> None:
        self._history.clear()

    def probabilities(self, feats: np.ndarray) -> dict[str, float]:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            p = self.model.predict_proba(feats[None])[0]
        out = dict.fromkeys(CLASSES, 0.0)
        for c, v in zip(self.model.classes_, p, strict=True):
            out[str(c)] = float(v)
        return out

    @staticmethod
    def fallback_probabilities(geo: dict) -> dict[str, float]:
        """Conservative visual rule used when no trained artifact is available."""
        b = geo["bounds"]
        if b is None:
            return {"LEFT": 0.1, "STRAIGHT": 0.2, "RIGHT": 0.1, "UNKNOWN": 0.6}
        if geo["hint"] == "leftmost" and (b.get("left_yellow") or 0.0) > 0.5:
            return {"LEFT": 0.55, "STRAIGHT": 0.1, "RIGHT": 0.05, "UNKNOWN": 0.3}
        return {"LEFT": 0.1, "STRAIGHT": 0.3, "RIGHT": 0.05, "UNKNOWN": 0.55}

    def decide(self, probs: dict[str, float], geo: dict, source: str) -> EgoLaneEstimate:
        raw = max(CLASSES, key=lambda c: probs[c])
        pred, reason = raw, None
        if geo["bounds"] is None and geo["n_marks"] == 0:
            pred, reason = "UNKNOWN", "no_lane_cues"
        elif raw == "UNKNOWN":
            reason = "shared_or_ambiguous_lane"
        elif self.class_thresholds is not None:
            best, best_score = None, -1.0
            for c in ("LEFT", "STRAIGHT", "RIGHT"):
                p_c = float(probs.get(c, 0.0))
                t_c = float(self.class_thresholds.get(c, self.min_confidence))
                if p_c >= t_c:
                    score = p_c / max(t_c, 1e-6)
                    if score > best_score:
                        best, best_score = c, score
            if best is not None:
                pred = best
            else:
                pred, reason = "UNKNOWN", "low_confidence"
        elif probs[raw] < self.min_confidence:
            pred, reason = "UNKNOWN", "low_confidence"
        return EgoLaneEstimate(
            predicted_movement=pred,
            confidence=float(probs[pred]),
            probabilities=probs,
            lane_bounds=geo["bounds"],
            lane_position_hint=geo["hint"],
            abstention_reason=reason,
            source=source,
            raw_movement=raw,
        )

    def decide_cnn(self, probs: dict[str, float], geo: dict) -> EgoLaneEstimate:
        from mylight.association.ego_lane_model import decide_movement

        vec = np.array([[probs[c] for c in CLASSES]])
        raw = max(CLASSES, key=lambda c: probs[c])
        pred = str(decide_movement(vec, self.class_thresholds or {}, CLASSES)[0])
        reason = None
        if raw == "UNKNOWN":
            reason = "shared_or_ambiguous_lane"
        elif pred == "UNKNOWN":
            reason = "low_confidence"
        return EgoLaneEstimate(
            predicted_movement=pred,
            confidence=float(probs[pred]) if pred != "UNKNOWN" else float(probs[raw]),
            probabilities=probs,
            lane_bounds=geo["bounds"],
            lane_position_hint=geo["hint"],
            abstention_reason=reason,
            source="cnn",
            raw_movement=raw,
        )

    def estimate(
        self,
        image: np.ndarray,
        signals: list[dict] | None = None,
        smooth: bool = True,
        geometry: bool = True,
    ) -> EgoLaneEstimate:
        feats = None
        if self.cnn is not None:
            p = self.cnn.probabilities(image)
            probs = {c: float(p.get(c, 0.0)) for c in CLASSES}
            if geometry:
                rows_y, runs, _, _ = scan_markings(_norm(image))
                geo = lane_geometry(rows_y, runs)
            else:
                geo = {"bounds": None, "hint": "unknown", "n_marks": 0}
            source = "cnn"
        else:
            feats, geo = extract_features(image, signals)
            if self.model is not None:
                probs, source = self.probabilities(feats), "model"
            else:
                probs, source = self.fallback_probabilities(geo), "visual_fallback"
        if smooth and self.smooth_window > 1:
            self._history.append(np.array([probs[c] for c in CLASSES]))
            self._history = self._history[-self.smooth_window :]
            avg = np.mean(self._history, axis=0)
            probs = {c: float(v) for c, v in zip(CLASSES, avg, strict=True)}
        est = self.decide_cnn(probs, geo) if source == "cnn" else self.decide(probs, geo, source)
        est.features = feats
        return est
