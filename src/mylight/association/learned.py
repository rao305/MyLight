"""Learned lane-to-signal pair scorers and the query-level decision rule.

Two scorers share one interface (``predict_proba(X) -> P(candidate governs the
query lane)``):

* :class:`HGBPairScorer` wraps a scikit-learn HistGradientBoostingClassifier.
* :class:`MLPPairScorer` is a small two-hidden-layer MLP trained in PyTorch. Its
  weights are stored as a NumPy archive so inference needs neither PyTorch nor
  scikit-learn, and it can be exported to ONNX (see mylight.inference.onnx_export).

:class:`LearnedAssociation` turns per-candidate scores into one answer per
query. It supports several governing heads for one movement: every candidate
above the selection threshold is treated as governing, their readable colours
must agree, and the query abstains (UNKNOWN) when they conflict, when the best
score is below the minimum, or when no governing head is readable.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict, dataclass, field

import numpy as np

from mylight.association.features import (
    FEATURE_NAMES,
    LIT_COLORS,
    Candidate,
    LaneContext,
    frame_features,
)
from mylight.perception.taxonomy import SignalColor


class HGBPairScorer:
    name = "hgb"

    def __init__(self, model) -> None:
        self.model = model

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        # One thread: a few candidates per frame, and OpenMP workers would otherwise
        # contend with ONNX Runtime's thread pool.
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            return self.model.predict_proba(x)[:, 1]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path: str) -> HGBPairScorer:
        with open(path, "rb") as f:
            return cls(pickle.load(f))


class MLPPairScorer:
    """Standardise, then Linear-ReLU-Linear-ReLU-Linear, then sigmoid."""

    name = "mlp"

    def __init__(self, params: dict[str, np.ndarray]) -> None:
        self.params = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}

    def logits(self, x: np.ndarray) -> np.ndarray:
        p = self.params
        h = (np.asarray(x, dtype=np.float32) - p["mean"]) / p["std"]
        h = np.maximum(h @ p["w1"].T + p["b1"], 0.0)
        h = np.maximum(h @ p["w2"].T + p["b2"], 0.0)
        return (h @ p["w3"].T + p["b3"])[:, 0]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-np.clip(self.logits(x), -40.0, 40.0)))

    def save(self, path: str) -> None:
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path: str) -> MLPPairScorer:
        with np.load(path) as data:
            return cls({k: data[k] for k in data.files})


class OnnxPairScorer:
    """ONNX Runtime version of the MLP scorer (input "features", output "logit")."""

    name = "mlp_onnx"

    def __init__(self, path: str, threads: int | None = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0)
        (logit,) = self.sess.run(None, {self.input: np.asarray(x, dtype=np.float32)})
        return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logit).reshape(-1), -40.0, 40.0)))


@dataclass(frozen=True)
class DecisionThresholds:
    min_score: float = 0.5  # best candidate must reach this, otherwise abstain
    select: float = 0.5  # every candidate at or above this governs the movement
    green_min_score: float = 0.5  # a GREEN answer needs a governing score this high


@dataclass
class AssociationDecision:
    color: SignalColor
    abstained: bool
    governing: list[int]
    scores: list[float]
    reason: str
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "color": str(self.color),
            "abstained": self.abstained,
            "governing": self.governing,
            "scores": [round(s, 4) for s in self.scores],
            "reason": self.reason,
            "confidence": round(self.confidence, 4),
        }


def decide(
    cands: list[Candidate],
    scores: np.ndarray | list[float],
    thresholds: DecisionThresholds,
    movement: str = "UNKNOWN",
    abstain_unknown_movement: bool = False,
) -> AssociationDecision:
    """Query-level answer from per-candidate association scores."""
    scores = [float(s) for s in scores]
    if not cands:
        return AssociationDecision(SignalColor.UNKNOWN, True, [], [], "no signal detected")
    if abstain_unknown_movement and movement == "UNKNOWN":
        return AssociationDecision(
            SignalColor.UNKNOWN, True, [], scores, "intended movement unknown or shared"
        )
    top = int(np.argmax(scores))
    if scores[top] < thresholds.min_score:
        return AssociationDecision(
            SignalColor.UNKNOWN,
            True,
            [],
            scores,
            f"max association score {scores[top]:.2f} below {thresholds.min_score:.2f}",
            scores[top],
        )
    governing = [i for i, s in enumerate(scores) if s >= thresholds.select]
    if top not in governing:
        governing.append(top)
    governing.sort(key=lambda i: -scores[i])
    readable = [i for i in governing if cands[i].color in LIT_COLORS]
    if not readable:
        return AssociationDecision(
            SignalColor.UNKNOWN, True, governing, scores, "governing signal unreadable", scores[top]
        )
    colors = sorted({cands[i].color for i in readable})
    if len(colors) > 1:
        return AssociationDecision(
            SignalColor.UNKNOWN,
            True,
            governing,
            scores,
            "governing signals conflict: " + " vs ".join(colors),
            scores[top],
        )
    color = SignalColor(colors[0])
    best = max(scores[i] for i in readable)
    if color is SignalColor.GREEN and best < thresholds.green_min_score:
        return AssociationDecision(
            SignalColor.UNKNOWN,
            True,
            governing,
            scores,
            f"green association score {best:.2f} below {thresholds.green_min_score:.2f}",
            best,
        )
    return AssociationDecision(
        color, False, governing, scores, f"{len(readable)} governing signal(s) agree", best
    )


@dataclass
class LearnedAssociation:
    scorer: object
    thresholds: DecisionThresholds = field(default_factory=DecisionThresholds)
    abstain_unknown_movement: bool = False
    name: str = "mylight_learned"

    def score(
        self, cands: list[Candidate], movement: str, lane: LaneContext | None, w: float, h: float
    ) -> np.ndarray:
        return self.scorer.predict_proba(frame_features(cands, movement, lane, w, h))

    def predict(
        self,
        cands: list[Candidate],
        movement: str,
        lane: LaneContext | None,
        width: float,
        height: float,
    ) -> AssociationDecision:
        scores = self.score(cands, movement, lane, width, height)
        return decide(cands, scores, self.thresholds, movement, self.abstain_unknown_movement)


def save_config(directory: str, kind: str, thresholds: DecisionThresholds, extra: dict) -> None:
    cfg = {
        "scorer": kind,
        "thresholds": asdict(thresholds),
        "feature_names": list(FEATURE_NAMES),
        **extra,
    }
    with open(os.path.join(directory, "association_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def load_association(directory: str, kind: str | None = None) -> LearnedAssociation:
    """Load the scorer chosen on val (or ``kind`` = "hgb" / "mlp" / "mlp_onnx")."""
    with open(os.path.join(directory, "association_config.json")) as f:
        cfg = json.load(f)
    if list(cfg["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("association artifact was trained with a different feature set")
    kind = kind or cfg["scorer"]
    per_kind = cfg.get("thresholds_by_scorer", {})
    th = DecisionThresholds(**per_kind.get(kind.replace("_onnx", ""), cfg["thresholds"]))
    if kind == "hgb":
        scorer = HGBPairScorer.load(os.path.join(directory, "hgb.pkl"))
    elif kind == "mlp":
        scorer = MLPPairScorer.load(os.path.join(directory, "mlp.npz"))
    elif kind == "mlp_onnx":
        scorer = OnnxPairScorer(os.path.join(directory, "mlp_fp32.onnx"))
    else:
        raise ValueError(f"unknown scorer kind {kind}")
    return LearnedAssociation(scorer, th, name=f"mylight_{kind}")
