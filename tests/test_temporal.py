from mylight.perception.taxonomy import BoundingBox
from mylight.temporal.state_estimator import Observation, SignalStateEstimator, lamp_brightness
from mylight.temporal.tracker import SignalTracker


def box(x: float, y: float = 100, w: float = 20, h: float = 45) -> BoundingBox:
    return BoundingBox(x, y, x + w, y + h)


def test_tracker_keeps_ids_for_moving_heads():
    tr = SignalTracker()
    ids = []
    for k in range(20):
        ids.append(tr.update([box(100 + 3 * k), box(600 - 2 * k)], k * 0.1))
    assert all(i == ids[0] for i in ids)
    assert ids[0][0] != ids[0][1]


def test_tracker_recovers_after_brief_occlusion():
    tr = SignalTracker(max_age=5)
    first = tr.update([box(100)], 0.0)[0]
    for k in range(1, 4):
        tr.update([], k * 0.1)  # three occluded frames
    assert tr.update([box(102)], 0.4)[0] == first


def test_tracker_starts_new_track_after_max_age():
    tr = SignalTracker(max_age=2)
    first = tr.update([box(100)], 0.0)[0]
    for k in range(1, 5):
        tr.update([], k * 0.1)
    assert tr.update([box(100)], 0.5)[0] != first


def test_tracker_does_not_swap_neighbouring_heads():
    tr = SignalTracker()
    a, b = tr.update([box(100), box(140)], 0.0)
    for k in range(1, 10):
        ids = tr.update([box(140 + k), box(100 + k)], k * 0.1)  # order shuffled
        assert ids == [b, a]


def feed(est, seq, fps=10.0, brightness=None):
    out = None
    for k, c in enumerate(seq):
        if c is None:
            continue
        b = None if brightness is None else brightness[k]
        out = est.update(Observation(k / fps, c, 0.95, brightness=b))
    return out


def test_single_frame_is_never_flashing():
    for color in ("YELLOW", "RED", "GREEN", "OFF"):
        s = SignalStateEstimator().update(Observation(0.0, color))
        assert not s.state.startswith("FLASHING")
        assert s.state == "UNKNOWN"


def flashing_seq(color: str, seconds: float = 6.0, fps: float = 10.0):
    return [color if (k / fps) % 1.0 < 0.5 else "OFF" for k in range(int(seconds * fps))]


def test_detects_1hz_flashing_yellow_and_not_steady_green():
    s = feed(SignalStateEstimator(), flashing_seq("YELLOW"))
    assert s.state == "FLASHING_YELLOW"
    assert s.state != "STEADY_GREEN"


def test_detects_flashing_red_from_brightness_when_colour_cue_stays():
    seq = ["RED"] * 60  # classifier keeps naming the colour of the dark lens
    bright = [240 if (k / 10) % 1.0 < 0.5 else 70 for k in range(60)]
    s = feed(SignalStateEstimator(), seq, brightness=bright)
    assert s.state == "FLASHING_RED"


def test_steady_green_is_verified():
    s = feed(SignalStateEstimator(), ["GREEN"] * 30)
    assert s.state == "STEADY_GREEN"
    assert s.flashing_check == "verified_steady"


def test_one_frame_glare_does_not_change_state():
    est = SignalStateEstimator()
    seq = ["RED"] * 20 + ["GREEN"] + ["RED"] * 20
    s = feed(est, seq)
    assert s.state == "STEADY_RED"
    assert est.transitions == []


def test_one_frame_flicker_is_not_flashing():
    est = SignalStateEstimator()
    seq = ["GREEN"] * 40
    seq[10] = seq[22] = seq[31] = "OFF"
    s = feed(est, seq)
    assert s.state == "STEADY_GREEN"


def test_occlusion_gaps_do_not_cause_transitions():
    est = SignalStateEstimator()
    seq = ["GREEN"] * 15 + [None] * 3 + ["GREEN"] * 15
    s = feed(est, seq)
    assert s.state == "STEADY_GREEN" and est.transitions == []


def test_real_transition_is_reported():
    est = SignalStateEstimator()
    s = feed(est, ["GREEN"] * 20 + ["YELLOW"] * 20)
    assert s.state == "STEADY_YELLOW"
    assert [(t.previous, t.current) for t in est.transitions] == [("GREEN", "YELLOW")]


def test_low_frame_rate_cannot_verify_steady():
    s = feed(SignalStateEstimator(), ["GREEN"] * 10, fps=2.0)
    assert s.state == "UNKNOWN" and s.flashing_check == "insufficient_rate"
    assert s.color == "GREEN"


def test_lamp_brightness():
    import numpy as np

    patch = np.zeros((10, 10, 3), np.uint8)
    patch[2:5, 2:6] = 250
    assert lamp_brightness(patch) > 200
    assert lamp_brightness(np.zeros((10, 10, 3), np.uint8)) == 0
