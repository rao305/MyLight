import pytest

from mylight.perception.taxonomy import (
    ActiveLamp,
    ArrowDirection,
    BoundingBox,
    FlashingState,
    IntendedMovement,
    SignalColor,
    SignalObservation,
    SignalShape,
    SignalType,
    is_steady_green,
    lamp_controls_movement,
)


def lamp(color, shape=SignalShape.CIRCLE, direction=ArrowDirection.UNKNOWN):
    return ActiveLamp(color=color, shape=shape, direction=direction)


def test_multi_lamp_observation_keeps_conflicting_lamps():
    obs = SignalObservation(
        box=BoundingBox(0, 0, 10, 30),
        lamps=[
            lamp(SignalColor.RED),
            lamp(SignalColor.GREEN, SignalShape.ARROW, ArrowDirection.RIGHT),
        ],
    )
    assert len(obs.lamps) == 2
    assert obs.has_conflicting_lamps
    assert {lamp_.color for lamp_ in obs.lamps} == {SignalColor.RED, SignalColor.GREEN}


def test_direction_only_allowed_on_arrows():
    with pytest.raises(ValueError):
        ActiveLamp(color=SignalColor.GREEN, shape=SignalShape.CIRCLE, direction=ArrowDirection.LEFT)


@pytest.mark.parametrize(
    "signal_type",
    [SignalType.PEDESTRIAN, SignalType.BICYCLE, SignalType.TRANSIT, SignalType.LANE_CONTROL],
)
def test_non_vehicle_signals_excluded_from_vehicle_association(signal_type):
    obs = SignalObservation(box=BoundingBox(0, 0, 5, 5), signal_type=signal_type)
    assert not obs.is_vehicle_signal


def test_vehicle_and_unknown_types_are_kept():
    assert SignalObservation(box=BoundingBox(0, 0, 5, 5)).is_vehicle_signal
    unknown = SignalObservation(box=BoundingBox(0, 0, 5, 5), signal_type=SignalType.UNKNOWN)
    assert unknown.is_vehicle_signal


def test_flashing_yellow_is_not_steady_green():
    yellow = lamp(SignalColor.YELLOW)
    assert not is_steady_green(yellow, FlashingState.FLASHING)
    assert not is_steady_green(yellow, FlashingState.STEADY)
    assert is_steady_green(lamp(SignalColor.GREEN), FlashingState.STEADY)
    assert not is_steady_green(lamp(SignalColor.GREEN), FlashingState.UNKNOWN)
    assert (
        lamp_controls_movement(yellow, IntendedMovement.STRAIGHT, flashing=FlashingState.FLASHING)
        is None
    )


def test_circular_green_does_not_apply_to_dedicated_turn_lane():
    green = lamp(SignalColor.GREEN)
    assert lamp_controls_movement(green, IntendedMovement.LEFT, dedicated_turn_lane=True) is False
    assert lamp_controls_movement(green, IntendedMovement.RIGHT, dedicated_turn_lane=True) is False
    assert lamp_controls_movement(green, IntendedMovement.STRAIGHT) is True


def test_arrow_only_controls_its_own_direction():
    left = lamp(SignalColor.RED, SignalShape.ARROW, ArrowDirection.LEFT)
    assert lamp_controls_movement(left, IntendedMovement.LEFT) is True
    assert lamp_controls_movement(left, IntendedMovement.STRAIGHT) is False
    unknown_arrow = lamp(SignalColor.RED, SignalShape.ARROW)
    assert lamp_controls_movement(unknown_arrow, IntendedMovement.LEFT) is None


def test_unknown_movement_is_undecided():
    assert lamp_controls_movement(lamp(SignalColor.GREEN), IntendedMovement.UNKNOWN) is None


def test_iou():
    a = BoundingBox(0, 0, 10, 10)
    assert a.iou(a) == pytest.approx(1.0)
    assert a.iou(BoundingBox(20, 20, 30, 30)) == 0.0
    assert a.iou(BoundingBox(5, 0, 15, 10)) == pytest.approx(1 / 3)
