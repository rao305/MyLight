from mylight.association.baselines import (
    GenericAnyGreenBaseline,
    NearestPlausibleHeuristicBaseline,
)
from mylight.perception.taxonomy import (
    ActiveLamp,
    ArrowDirection,
    BoundingBox,
    SignalColor,
    SignalObservation,
    SignalShape,
    SignalType,
)


def head(x, color, shape=SignalShape.CIRCLE, direction=ArrowDirection.UNKNOWN, **kw):
    return SignalObservation(
        box=BoundingBox(x, 100, x + 20, 150),
        lamps=[ActiveLamp(color=color, shape=shape, direction=direction)],
        **kw,
    )


A = GenericAnyGreenBaseline()
B = NearestPlausibleHeuristicBaseline(image_width=1000)


def test_left_arrow_red_while_through_lanes_green():
    # Leftmost head shows a red left arrow; the two heads to its right are circular green.
    obs = [
        head(300, SignalColor.RED, SignalShape.ARROW, ArrowDirection.LEFT),
        head(500, SignalColor.GREEN),
        head(560, SignalColor.GREEN),
    ]
    from mylight.perception.taxonomy import IntendedMovement

    a = A.predict(obs, IntendedMovement.LEFT)
    b = B.predict(obs, IntendedMovement.LEFT)
    assert a.color is SignalColor.GREEN  # wrong-lane green failure
    assert b.color is SignalColor.RED
    assert b.selected_index == 0


def test_right_arrow_green_while_straight_red():
    from mylight.perception.taxonomy import IntendedMovement

    obs = [
        head(450, SignalColor.RED),
        head(520, SignalColor.RED),
        head(700, SignalColor.GREEN, SignalShape.ARROW, ArrowDirection.RIGHT),
    ]
    assert A.predict(obs, IntendedMovement.STRAIGHT).color is SignalColor.GREEN
    straight = B.predict(obs, IntendedMovement.STRAIGHT)
    assert straight.color is SignalColor.RED
    right = B.predict(obs, IntendedMovement.RIGHT)
    assert right.color is SignalColor.GREEN
    assert right.selected_index == 2


def test_shared_lane_unknown_intent_abstains_for_b():
    from mylight.perception.taxonomy import IntendedMovement

    obs = [head(300, SignalColor.RED), head(520, SignalColor.GREEN)]
    b = B.predict(obs, IntendedMovement.UNKNOWN)
    assert b.abstained
    assert b.color is SignalColor.UNKNOWN
    # Baseline A still reports green regardless of intent.
    assert A.predict(obs, IntendedMovement.UNKNOWN).color is SignalColor.GREEN


def test_dark_or_unreadable_signals_abstain():
    from mylight.perception.taxonomy import IntendedMovement

    dark = [head(400, SignalColor.OFF), head(600, SignalColor.UNKNOWN)]
    for baseline in (A, B):
        r = baseline.predict(dark, IntendedMovement.STRAIGHT)
        assert r.abstained
        assert r.color is SignalColor.UNKNOWN
    empty = B.predict([], IntendedMovement.LEFT)
    assert empty.abstained


def test_pedestrian_green_is_ignored():
    from mylight.perception.taxonomy import IntendedMovement

    obs = [
        head(400, SignalColor.RED),
        head(800, SignalColor.GREEN, signal_type=SignalType.PEDESTRIAN),
    ]
    assert A.predict(obs, IntendedMovement.STRAIGHT).color is SignalColor.RED
    assert B.predict(obs, IntendedMovement.RIGHT).color is SignalColor.RED


def test_b_positional_prior_without_arrows():
    from mylight.perception.taxonomy import IntendedMovement

    obs = [
        head(200, SignalColor.RED),
        head(500, SignalColor.GREEN),
        head(800, SignalColor.YELLOW),
    ]
    assert B.predict(obs, IntendedMovement.LEFT).color is SignalColor.RED
    assert B.predict(obs, IntendedMovement.STRAIGHT).color is SignalColor.GREEN
    assert B.predict(obs, IntendedMovement.RIGHT).color is SignalColor.YELLOW
