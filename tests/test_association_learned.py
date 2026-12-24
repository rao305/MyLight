import numpy as np
import pytest

from mylight.association.evaluate import query_metrics
from mylight.association.features import (
    FEATURE_NAMES,
    N_FEATURES,
    Candidate,
    LaneContext,
    frame_features,
    project_to_image,
)
from mylight.association.learned import (
    DecisionThresholds,
    LearnedAssociation,
    MLPPairScorer,
    decide,
)
from mylight.perception.taxonomy import BoundingBox, SignalColor

TH = DecisionThresholds(min_score=0.3, select=0.5, green_min_score=0.3)


def cand(x: float, color: str, shape: str = "UNKNOWN", direction: str = "UNKNOWN") -> Candidate:
    return Candidate(
        BoundingBox(x, 100, x + 20, 150),
        color=color,
        color_conf=0.9,
        shape=shape,
        direction=direction,
    )


def test_two_governing_heads_that_agree_give_one_answer():
    cands = [cand(100, "RED"), cand(300, "RED"), cand(900, "GREEN")]
    d = decide(cands, [0.9, 0.8, 0.1], TH, "LEFT")
    assert not d.abstained
    assert d.color is SignalColor.RED
    assert set(d.governing) == {0, 1}


def test_conflicting_governing_heads_abstain():
    cands = [cand(100, "RED"), cand(300, "GREEN")]
    d = decide(cands, [0.9, 0.7], TH, "STRAIGHT")
    assert d.abstained
    assert "conflict" in d.reason


def test_wrong_lane_green_is_avoided_when_green_head_scores_low():
    # through-lane green head on the right, left-turn red arrow governs the query lane
    cands = [cand(100, "RED", "ARROW", "LEFT"), cand(900, "GREEN"), cand(1100, "GREEN")]
    d = decide(cands, [0.92, 0.2, 0.1], TH, "LEFT")
    assert d.color is SignalColor.RED and not d.abstained


def test_low_max_score_abstains():
    d = decide([cand(100, "GREEN")], [0.1], TH, "STRAIGHT")
    assert d.abstained and "below" in d.reason


def test_unreadable_governing_head_abstains():
    d = decide([cand(100, "UNKNOWN"), cand(500, "GREEN")], [0.9, 0.2], TH, "STRAIGHT")
    assert d.abstained and "unreadable" in d.reason


def test_green_needs_its_own_score_margin():
    strict = DecisionThresholds(min_score=0.3, select=0.5, green_min_score=0.8)
    d = decide([cand(100, "GREEN")], [0.6], strict, "STRAIGHT")
    assert d.abstained and "green" in d.reason


def test_shared_lane_unknown_movement_can_abstain():
    d = decide([cand(100, "GREEN")], [0.9], TH, "UNKNOWN", abstain_unknown_movement=True)
    assert d.abstained
    d = decide([cand(100, "GREEN")], [0.9], TH, "UNKNOWN")
    assert d.color is SignalColor.GREEN


def test_no_candidates():
    assert decide([], [], TH).abstained


def test_features_shape_and_lane_fallback():
    cands = [cand(100, "RED"), cand(700, "GREEN"), cand(1400, "GREEN")]
    with_lane = frame_features(cands, "LEFT", LaneContext(lane_u=150.0, move_u=-200.0), 1550, 2048)
    no_lane = frame_features(cands, "LEFT", None, 1550, 2048)
    assert with_lane.shape == (3, N_FEATURES) == no_lane.shape
    lane_col = FEATURE_NAMES.index("has_lane")
    near_col = FEATURE_NAMES.index("nearest_to_lane")
    assert with_lane[:, lane_col].tolist() == [1, 1, 1]
    assert no_lane[:, lane_col].tolist() == [0, 0, 0]
    assert with_lane[:, near_col].tolist() == [1, 0, 0]
    rank = FEATURE_NAMES.index("x_rank_norm")
    assert with_lane[:, rank].tolist() == [0.0, 0.5, 1.0]
    assert frame_features([], "LEFT", None, 100, 100).shape == (0, N_FEATURES)


def test_arrow_match_feature():
    f = frame_features([cand(100, "RED", "ARROW", "LEFT")], "LEFT", None, 1000, 1000)
    assert f[0, FEATURE_NAMES.index("arrow_matches_movement")] == 1
    f = frame_features([cand(100, "RED", "ARROW", "RIGHT")], "LEFT", None, 1000, 1000)
    assert f[0, FEATURE_NAMES.index("arrow_conflicts_movement")] == 1


def test_projection_puts_forward_point_at_principal_point():
    # camera looking along ego +x: camera z = ego x, camera x = -ego y, camera y = -ego z
    rot = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    k = [[1000, 0, 800], [0, 1000, 1000], [0, 0, 1]]
    uv = project_to_image(
        np.array([[20.0, 0, 0], [20.0, 2.0, 0], [-5.0, 0, 0]]),
        {"rotation": rot, "translation": [0, 0, 0]},
        {"K": k},
    )
    assert uv[0, 0] == pytest.approx(800)
    assert uv[1, 0] < 800  # a point to the ego's left projects left of centre
    assert np.isnan(uv[2, 0])  # behind the camera


def test_mlp_scorer_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    params = {
        "mean": np.zeros(N_FEATURES),
        "std": np.ones(N_FEATURES),
        "w1": rng.normal(size=(8, N_FEATURES)),
        "b1": np.zeros(8),
        "w2": rng.normal(size=(8, 8)),
        "b2": np.zeros(8),
        "w3": rng.normal(size=(1, 8)),
        "b3": np.zeros(1),
    }
    s = MLPPairScorer(params)
    x = rng.normal(size=(5, N_FEATURES)).astype(np.float32)
    s.save(tmp_path / "m.npz")
    s2 = MLPPairScorer.load(str(tmp_path / "m.npz"))
    np.testing.assert_allclose(s.predict_proba(x), s2.predict_proba(x), rtol=1e-6)
    assert ((s.predict_proba(x) >= 0) & (s.predict_proba(x) <= 1)).all()


class _Stub:
    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, x):
        assert x.shape[1] == N_FEATURES
        return self.scores[: len(x)]


def test_learned_association_uses_scorer():
    assoc = LearnedAssociation(_Stub([0.95, 0.05]), TH)
    d = assoc.predict([cand(100, "RED"), cand(800, "GREEN")], "LEFT", None, 1550, 2048)
    assert d.color is SignalColor.RED


def test_query_metrics_counts_wrong_lane_green():
    rows = [
        {"gt": "RED", "pred": "GREEN", "movement": "LEFT", "other_green": True, "reason": ""},
        {"gt": "RED", "pred": None, "movement": "LEFT", "other_green": True, "reason": "x"},
        {
            "gt": "GREEN",
            "pred": "GREEN",
            "movement": "STRAIGHT",
            "other_green": False,
            "reason": "",
        },
        {"gt": None, "pred": "GREEN", "movement": "STRAIGHT", "other_green": False, "reason": ""},
    ]
    q = query_metrics(rows)
    assert q["queries"] == 3
    assert q["coverage"] == {"num": 2, "den": 3, "value": 0.6667}
    assert q["wrong_lane_green_events"] == 1
    assert q["accuracy_at_coverage"]["num"] == 1
    assert q["wrong_lane_green_on_other_lane_green_queries"]["den"] == 2
