"""Detection matching and average precision (IoU threshold, single class)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIZE_BINS = (("<16", 0.0, 16.0), ("16-32", 16.0, 32.0), (">=32", 32.0, float("inf")))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix = np.maximum(
        0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    )
    iy = np.maximum(
        0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    )
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_by_score(
    pred: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_thr: float = 0.5
) -> np.ndarray:
    """Greedy matching in descending score order.

    Returns, for each prediction, the matched ground-truth index or -1.
    """
    out = np.full(len(pred), -1, dtype=np.int64)
    if len(pred) == 0 or len(gt) == 0:
        return out
    ious = iou_matrix(pred, gt)
    used = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(~used, ious[i], -1.0)
        j = int(cand.argmax())
        if cand[j] >= iou_thr:
            out[i] = j
            used[j] = True
    return out


def missed_box_diagnostic(
    gt_box: np.ndarray,
    pred: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    iou_thr: float = 0.5,
) -> dict:
    """Explain an unmatched box using available post-NMS predictions.

    These categories describe observed candidates, not hidden pre-NMS causes.
    """
    pred = np.asarray(pred).reshape(-1, 4)
    scores = np.asarray(scores)
    overlaps = iou_matrix(pred, np.asarray(gt_box).reshape(1, 4)).reshape(-1)
    best_iou = float(overlaps.max()) if len(overlaps) else 0.0
    active = scores >= threshold
    best_active = float(overlaps[active].max()) if active.any() else 0.0
    if best_active >= iou_thr:
        reason = "matching_contention"
    elif best_iou >= iou_thr:
        reason = "below_score_threshold"
    elif best_iou >= 0.1:
        reason = "poor_localization"
    else:
        reason = "no_nearby_candidate"
    best_score = float(scores[int(overlaps.argmax())]) if len(overlaps) else None
    return {
        "reason": reason,
        "best_iou": round(best_iou, 3),
        "best_active_iou": round(best_active, 3),
        "best_overlap_score": best_score,
    }


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """All-point interpolated AP (VOC 2010+ style)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order].astype(np.float64))
    fp = np.cumsum((~is_tp[order]).astype(np.float64))
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def size_bin(width: float) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= width < hi:
            return name
    return SIZE_BINS[-1][0]


@dataclass
class DetectionAccumulator:
    """Collects per-frame matches for overall and per-size-bin P/R/AP.

    Size bins use box width in pixels. For a bin, ground truth is the boxes in
    that bin; a prediction counts as a true positive if it matched a ground
    truth in the bin, as a false positive if it matched nothing and its own
    width falls in the bin, and is ignored if it matched a ground truth in
    another bin.
    """

    iou_thr: float = 0.5
    scores: list[float] = field(default_factory=list)
    tp: list[bool] = field(default_factory=list)
    pred_bin: list[str] = field(default_factory=list)
    matched_bin: list[str | None] = field(default_factory=list)
    gt_bins: dict[str, int] = field(default_factory=lambda: {b[0]: 0 for b in SIZE_BINS})
    n_gt: int = 0

    def add(self, pred: np.ndarray, scores: np.ndarray, gt: np.ndarray) -> np.ndarray:
        pred = np.asarray(pred, np.float64).reshape(-1, 4)
        gt = np.asarray(gt, np.float64).reshape(-1, 4)
        m = match_by_score(pred, np.asarray(scores), gt, self.iou_thr)
        gw = gt[:, 2] - gt[:, 0]
        for w in gw:
            self.gt_bins[size_bin(float(w))] += 1
        self.n_gt += len(gt)
        for i in range(len(pred)):
            self.scores.append(float(scores[i]))
            self.tp.append(bool(m[i] >= 0))
            self.pred_bin.append(size_bin(float(pred[i, 2] - pred[i, 0])))
            self.matched_bin.append(size_bin(float(gw[m[i]])) if m[i] >= 0 else None)
        return m

    def summary(self, threshold: float = 0.0) -> dict:
        s = np.asarray(self.scores, np.float64)
        tp = np.asarray(self.tp, bool)
        out = {"overall": _prf_ap(s, tp, self.n_gt, threshold)}
        for name, _, _ in SIZE_BINS:
            keep = np.array(
                [
                    (mb == name) if mb is not None else (pb == name)
                    for mb, pb in zip(self.matched_bin, self.pred_bin, strict=True)
                ],
                dtype=bool,
            )
            out[f"width {name}"] = _prf_ap(s[keep], tp[keep], self.gt_bins[name], threshold)
        return out


def _prf_ap(scores: np.ndarray, tp: np.ndarray, n_gt: int, thr: float) -> dict:
    sel = scores >= thr
    n_tp = int(tp[sel].sum())
    n_fp = int((~tp[sel]).sum())
    p = n_tp / (n_tp + n_fp) if n_tp + n_fp else 0.0
    r = n_tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "gt": n_gt,
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_gt - n_tp,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f, 4),
        "ap50": round(average_precision(scores, tp, n_gt), 4) if n_gt else None,
    }
