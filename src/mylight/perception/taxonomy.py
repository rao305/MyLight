"""MUTCD Part 4 inspired traffic-signal taxonomy and observation types.

A signal head can show more than one lamp at a time (for example a circular red
plus a green right arrow on a doghouse head), so observations keep a list of
active lamps instead of collapsing them into a single label. Flashing is a
property of the whole observation and is only decided from temporal evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class SignalColor(StrEnum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    OFF = "OFF"
    UNKNOWN = "UNKNOWN"


class SignalShape(StrEnum):
    CIRCLE = "CIRCLE"
    ARROW = "ARROW"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class ArrowDirection(StrEnum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STRAIGHT = "STRAIGHT"
    U_TURN = "U_TURN"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class FlashingState(StrEnum):
    STEADY = "STEADY"
    FLASHING = "FLASHING"
    UNKNOWN = "UNKNOWN"


class SignalType(StrEnum):
    VEHICLE = "VEHICLE"
    PEDESTRIAN = "PEDESTRIAN"
    BICYCLE = "BICYCLE"
    TRANSIT = "TRANSIT"
    LANE_CONTROL = "LANE_CONTROL"
    UNKNOWN = "UNKNOWN"


class IntendedMovement(StrEnum):
    STRAIGHT = "STRAIGHT"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    U_TURN = "U_TURN"
    UNKNOWN = "UNKNOWN"


NON_VEHICLE_TYPES = frozenset(
    {SignalType.PEDESTRIAN, SignalType.BICYCLE, SignalType.TRANSIT, SignalType.LANE_CONTROL}
)

_ARROW_FOR_MOVEMENT = {
    IntendedMovement.STRAIGHT: ArrowDirection.STRAIGHT,
    IntendedMovement.LEFT: ArrowDirection.LEFT,
    IntendedMovement.RIGHT: ArrowDirection.RIGHT,
    IntendedMovement.U_TURN: ArrowDirection.U_TURN,
}


@dataclass(frozen=True)
class ActiveLamp:
    """One illuminated lamp on a signal head."""

    color: SignalColor
    shape: SignalShape = SignalShape.UNKNOWN
    direction: ArrowDirection = ArrowDirection.UNKNOWN
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.shape is not SignalShape.ARROW and self.direction not in (ArrowDirection.UNKNOWN,):
            raise ValueError("only arrow lamps carry a direction")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")

    @property
    def is_arrow(self) -> bool:
        return self.shape is SignalShape.ARROW


@dataclass(frozen=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    def iou(self, other: BoundingBox) -> float:
        ix = max(0.0, min(self.x_max, other.x_max) - max(self.x_min, other.x_min))
        iy = max(0.0, min(self.y_max, other.y_max) - max(self.y_min, other.y_min))
        inter = ix * iy
        union = self.width * self.height + other.width * other.height - inter
        return inter / union if union > 0 else 0.0


@dataclass
class SignalObservation:
    """One detected signal head in one frame."""

    box: BoundingBox
    lamps: list[ActiveLamp] = field(default_factory=list)
    signal_type: SignalType = SignalType.VEHICLE
    flashing: FlashingState = FlashingState.UNKNOWN
    score: float = 1.0
    track_id: str | None = None
    source: str = "detector"

    @property
    def is_vehicle_signal(self) -> bool:
        return self.signal_type not in NON_VEHICLE_TYPES

    @property
    def lit_lamps(self) -> list[ActiveLamp]:
        return [lamp for lamp in self.lamps if lamp.color not in (SignalColor.OFF,)]

    @property
    def has_conflicting_lamps(self) -> bool:
        colors = {lamp.color for lamp in self.lit_lamps if lamp.color is not SignalColor.UNKNOWN}
        return len(colors) > 1

    def is_readable(self) -> bool:
        lit = self.lit_lamps
        return bool(lit) and any(lamp.color is not SignalColor.UNKNOWN for lamp in lit)


def lamp_controls_movement(
    lamp: ActiveLamp,
    movement: IntendedMovement,
    *,
    flashing: FlashingState = FlashingState.UNKNOWN,
    dedicated_turn_lane: bool = False,
) -> bool | None:
    """Whether a lamp is the indication for ``movement``.

    Returns True/False, or None when the answer cannot be decided from the lamp
    alone. Rules encoded here:

    * An arrow only controls the movement it points to.
    * A circular indication is never assumed to control a dedicated turn lane.
    * A flashing yellow lamp is not treated as a steady green.
    """
    if movement is IntendedMovement.UNKNOWN:
        return None
    if lamp.shape is SignalShape.ARROW:
        if lamp.direction in (ArrowDirection.UNKNOWN, ArrowDirection.OTHER):
            return None
        return lamp.direction is _ARROW_FOR_MOVEMENT[movement]
    if lamp.shape is SignalShape.CIRCLE:
        if dedicated_turn_lane and movement in (IntendedMovement.LEFT, IntendedMovement.RIGHT):
            return False
        if lamp.color is SignalColor.YELLOW and flashing is FlashingState.FLASHING:
            return None
        return movement is IntendedMovement.STRAIGHT or not dedicated_turn_lane
    return None


def is_steady_green(lamp: ActiveLamp, flashing: FlashingState) -> bool:
    """True only for a green lamp that is known to be steady."""
    return lamp.color is SignalColor.GREEN and flashing is FlashingState.STEADY
