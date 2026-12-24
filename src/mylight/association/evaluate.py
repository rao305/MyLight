"""Shared evaluation for lane-to-signal association (Phase 4).

Records come from training/build_association_data.py. Each record is one
ego-lane query with ground-truth lights and detector outputs. Three input modes
are supported:

* ``oracle_gt``: ground-truth boxes and ground-truth colours (the Phase 1
  oracle protocol),
* ``oracle_boxes_classifier``: ground-truth boxes with Phase 3 classifier
  outputs,
* ``end_to_end``: Phase 2 tiled_upper detections with Phase 3 classifier
  outputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from mylight.association.baselines import (
    GenericAnyGreenBaseline,
    NearestPlausibleHeuristicBaseline,
)
from mylight.association.features import Candidate, LaneContext, frame_features
from mylight.association.learned import DecisionThresholds, decide
from mylight.perception.taxonomy import BoundingBox, IntendedMovement

MODES = ("oracle_gt", "oracle_boxes_classifier", "end_to_end")
SCORED_COLORS = ("RED", "YELLOW", "GREEN")


class _Pred:
    def __init__(self, d: dict) -> None:
        self.color = d["color"]
        self.shape = d["shape"]
        self.direction = d["direction"]
        self.color_probs = d["color_probs"]
        self.shape_probs = d["shape_probs"]
        self.direction_probs = d["direction_probs"]


def candidates(record: dict, mode: str) -> tuple[list[Candidate], np.ndarray]:
    """Candidates and pair labels (1 = governs the ego lane) for one record."""
    if mode == "oracle_gt":
        cands = [
            Candidate(BoundingBox(*g["box"]), color=g["gt_color"], color_conf=1.0)
            for g in record["gt"]
        ]
        labels = [g["label"] for g in record["gt"]]
    elif mode == "oracle_boxes_classifier":
        cands = [
            Candidate.from_prediction(BoundingBox(*g["box"]), _Pred(g["pred"]))
            for g in record["gt"]
        ]
        labels = [g["label"] for g in record["gt"]]
    elif mode == "end_to_end":
        cands = [
            Candidate.from_prediction(BoundingBox(*d["box"]), _Pred(d["pred"]), d["score"])
            for d in record["det"]
        ]
        labels = [d["label"] for d in record["det"]]
    else:
        raise ValueError(mode)
    return cands, np.asarray(labels, dtype=np.int64)


def lane_context(record: dict, use_lane: bool = True) -> LaneContext:
    if not use_lane:
        return LaneContext()
    return LaneContext(**record["lane"][record["movement"]])


def record_features(record: dict, mode: str, use_lane: bool = True):
    cands, labels = candidates(record, mode)
    x = frame_features(
        cands, record["movement"], lane_context(record, use_lane), record["width"], record["height"]
    )
    return cands, x, labels


def _ratio(n: int, d: int) -> dict:
    return {"num": int(n), "den": int(d), "value": round(n / d, 4) if d else None}


def query_metrics(rows: list[dict]) -> dict:
    """rows: dicts with gt, pred (None = abstain), other_green, movement, selected_ok."""
    scored = [r for r in rows if r["gt"] in SCORED_COLORS]
    answered = [r for r in scored if r["pred"] is not None]
    correct = [r for r in answered if r["pred"] == r["gt"]]
    wrong_green = [r for r in answered if r["pred"] == "GREEN" and r["gt"] != "GREEN"]
    green_pred = [r for r in answered if r["pred"] == "GREEN"]
    not_green = [r for r in scored if r["gt"] != "GREEN"]
    conflict = [r for r in not_green if r["other_green"]]
    out = {
        "queries": len(scored),
        "answered": len(answered),
        "abstained": len(scored) - len(answered),
        "coverage": _ratio(len(answered), len(scored)),
        "abstention_rate": _ratio(len(scored) - len(answered), len(scored)),
        "accuracy_at_coverage": _ratio(len(correct), len(answered)),
        "correct_over_all_queries": _ratio(len(correct), len(scored)),
        "wrong_answers": len(answered) - len(correct),
        "wrong_lane_green_events": len(wrong_green),
        "wrong_lane_green_rate_over_not_green_queries": _ratio(len(wrong_green), len(not_green)),
        "wrong_lane_green_on_other_lane_green_queries": _ratio(
            sum(1 for r in conflict if r["pred"] == "GREEN"), len(conflict)
        ),
        "green_precision": _ratio(len(green_pred) - len(wrong_green), len(green_pred)),
        "selected_signal_is_governing": _ratio(
            sum(1 for r in answered if r.get("selected_ok")), len(answered)
        ),
    }
    by_color: dict[str, Counter] = defaultdict(Counter)
    by_move: dict[str, Counter] = defaultdict(Counter)
    for r in scored:
        for table, key in ((by_color, r["gt"]), (by_move, r["movement"])):
            table[key]["n"] += 1
            if r["pred"] is not None:
                table[key]["answered"] += 1
                table[key]["correct"] += int(r["pred"] == r["gt"])
                table[key]["wrong_lane_green"] += int(r["pred"] == "GREEN" and r["gt"] != "GREEN")
    out["by_gt_color"] = {k: dict(v) for k, v in sorted(by_color.items())}
    out["by_movement"] = {k: dict(v) for k, v in sorted(by_move.items())}
    reasons = Counter(r["reason"] for r in scored if r["pred"] is None)
    out["abstain_reasons"] = dict(reasons.most_common(8))
    return out


def pair_metrics(labels: list[np.ndarray], selected: list[set[int]], scores=None) -> dict:
    tp = fp = fn = 0
    for y, sel in zip(labels, selected, strict=True):
        for i, lab in enumerate(y):
            if i in sel:
                tp += int(lab == 1)
                fp += int(lab == 0)
            else:
                fn += int(lab == 1)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "pairs": int(sum(len(y) for y in labels)),
        "positives": int(sum(int(y.sum()) for y in labels)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
    }
    if scores is not None:
        from sklearn.metrics import average_precision_score

        y_all = np.concatenate(labels) if labels else np.zeros(0)
        s_all = np.concatenate(scores) if scores else np.zeros(0)
        out["average_precision"] = (
            round(float(average_precision_score(y_all, s_all)), 4) if y_all.sum() else None
        )
    return out


def _row(record, pred, reason, selected_ok) -> dict:
    return {
        "gt": record["gt_color"],
        "pred": pred,
        "reason": reason,
        "movement": record["movement"],
        "other_green": "GREEN" in record["other_group_colors"],
        "selected_ok": selected_ok,
    }


def run_baseline(records: list[dict], mode: str, which: str) -> dict:
    rows, labels, selected = [], [], []
    for rec in records:
        cands, y = candidates(rec, mode)
        obs = [c.to_observation() for c in cands]
        mv = IntendedMovement(rec["movement"])
        if which == "A":
            res = GenericAnyGreenBaseline().predict(obs, mv)
        else:
            res = NearestPlausibleHeuristicBaseline(rec["width"]).predict(obs, mv)
        sel = set() if res.selected_index is None else {res.selected_index}
        labels.append(y)
        selected.append(sel)
        pred = None if res.abstained else str(res.color)
        ok = res.selected_index is not None and bool(y[res.selected_index])
        rows.append(_row(rec, pred, res.reason, ok))
    return {"query": query_metrics(rows), "pair": pair_metrics(labels, selected)}


def score_records(records: list[dict], mode: str, scorer, use_lane: bool = True):
    out = []
    for rec in records:
        cands, x, y = record_features(rec, mode, use_lane)
        out.append((rec, cands, y, scorer.predict_proba(x) if len(x) else np.zeros(0)))
    return out


def run_learned(
    scored: list[tuple], thresholds: DecisionThresholds, abstain_unknown_movement: bool = False
) -> dict:
    rows, labels, selected, scores = [], [], [], []
    for rec, cands, y, s in scored:
        dec = decide(cands, s, thresholds, rec["movement"], abstain_unknown_movement)
        labels.append(y)
        scores.append(np.asarray(s, dtype=float))
        selected.append({i for i, v in enumerate(s) if v >= thresholds.select})
        pred = None if dec.abstained else str(dec.color)
        ok = bool(dec.governing) and bool(y[dec.governing[0]])
        rows.append(_row(rec, pred, dec.reason, ok))
    return {"query": query_metrics(rows), "pair": pair_metrics(labels, selected, scores)}


def utility(q: dict, wrong_cost: float = 2.0, green_cost: float = 6.0) -> float:
    correct = q["accuracy_at_coverage"]["num"]
    wrong = q["wrong_answers"]
    wg = q["wrong_lane_green_events"]
    return correct - wrong_cost * (wrong - wg) - green_cost * wg


def tune_thresholds(
    scored_sets: list[list[tuple]], select_grid: tuple[float, ...] = (0.5,)
) -> tuple[DecisionThresholds, float]:
    """Grid search on val only. Returns the thresholds with the best pooled utility.

    The governing-set threshold defaults to a fixed 0.5 (the scorer's own decision
    boundary): every candidate the scorer believes more likely than not to govern
    the lane takes part in the colour-agreement check.
    """
    best = (None, -1e9)
    grid = np.round(np.arange(0.10, 0.951, 0.05), 2)
    for select in select_grid:
        for min_score in grid:
            for gm in (0.0, 0.1, 0.2):
                green = float(min(0.99, min_score + gm))
                th = DecisionThresholds(float(min_score), float(select), green)
                u = sum(utility(run_learned(s, th)["query"]) for s in scored_sets)
                if u > best[1]:
                    best = (th, u)
    return best


def threshold_for_coverage(scored: list[tuple], base: DecisionThresholds, target: float):
    """Largest min_score whose coverage on these (val) queries reaches ``target``."""
    for min_score in np.round(np.arange(0.95, 0.0, -0.01), 2):
        th = DecisionThresholds(float(min_score), base.select, float(min_score))
        cov = run_learned(scored, th)["query"]["coverage"]["value"] or 0.0
        if cov >= target:
            return th
    return DecisionThresholds(0.0, base.select, 0.0)
