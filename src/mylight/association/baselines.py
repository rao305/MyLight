"""Phase 1 association baselines.

Both baselines receive the signal observations in a frame and the intended
movement, and return the colour they believe applies to that movement, or
abstain (UNKNOWN with abstained=True).

* Baseline A, GenericAnyGreenBaseline, answers GREEN whenever any vehicle signal
  in the frame shows green. It ignores which lane or movement a signal controls,
  which is the wrong-lane green failure mode.
* Baseline B, NearestPlausibleHeuristicBaseline, first prefers an arrow whose
  direction matches the movement. Otherwise it orders the plausible vehicle
  signals from left to right in the image and picks the leftmost for LEFT, the
  rightmost for RIGHT and the one nearest the horizontal centre for STRAIGHT.
  It abstains when no plausible signal exists or the movement is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

from mylight.perception.taxonomy import (
    ArrowDirection,
    FlashingState,
    IntendedMovement,
    SignalColor,
    SignalObservation,
    SignalShape,
)

_DIRECTION_FOR_MOVEMENT = {
    IntendedMovement.LEFT: ArrowDirection.LEFT,
    IntendedMovement.RIGHT: ArrowDirection.RIGHT,
    IntendedMovement.STRAIGHT: ArrowDirection.STRAIGHT,
    IntendedMovement.U_TURN: ArrowDirection.U_TURN,
}


@dataclass(frozen=True)
class AssociationResult:
    color: SignalColor
    abstained: bool
    selected_index: int | None
    reason: str


def _dominant_color(obs: SignalObservation) -> SignalColor:
    lit = [lamp for lamp in obs.lit_lamps if lamp.color is not SignalColor.UNKNOWN]
    if not lit:
        return SignalColor.UNKNOWN
    colors = {lamp.color for lamp in lit}
    if len(colors) == 1:
        return lit[0].color
    return SignalColor.UNKNOWN


def _vehicle_signals(observations: list[SignalObservation]) -> list[tuple[int, SignalObservation]]:
    return [(i, o) for i, o in enumerate(observations) if o.is_vehicle_signal]


class GenericAnyGreenBaseline:
    name = "generic_any_green"

    def predict(
        self, observations: list[SignalObservation], movement: IntendedMovement
    ) -> AssociationResult:
        signals = _vehicle_signals(observations)
        if not signals:
            return AssociationResult(SignalColor.UNKNOWN, True, None, "no vehicle signal detected")
        readable = [(i, o) for i, o in signals if o.is_readable()]
        if not readable:
            return AssociationResult(SignalColor.UNKNOWN, True, None, "no readable vehicle signal")
        for i, obs in readable:
            for lamp in obs.lit_lamps:
                if lamp.color is SignalColor.GREEN:
                    return AssociationResult(SignalColor.GREEN, False, i, "some signal is green")
        colors = [_dominant_color(o) for _, o in readable]
        for preferred in (SignalColor.RED, SignalColor.YELLOW):
            if preferred in colors:
                idx = readable[colors.index(preferred)][0]
                return AssociationResult(preferred, False, idx, "no green signal in frame")
        return AssociationResult(SignalColor.UNKNOWN, True, None, "no decisive colour")


class NearestPlausibleHeuristicBaseline:
    name = "nearest_plausible_heuristic"

    def __init__(self, image_width: float = 1.0) -> None:
        self.image_width = image_width

    def predict(
        self, observations: list[SignalObservation], movement: IntendedMovement
    ) -> AssociationResult:
        if movement is IntendedMovement.UNKNOWN:
            return AssociationResult(SignalColor.UNKNOWN, True, None, "intended movement unknown")
        signals = [(i, o) for i, o in _vehicle_signals(observations) if o.is_readable()]
        if not signals:
            return AssociationResult(SignalColor.UNKNOWN, True, None, "no readable vehicle signal")

        wanted = _DIRECTION_FOR_MOVEMENT[movement]
        arrows = []
        any_arrow = False
        for i, obs in signals:
            for lamp in obs.lamps:
                if lamp.shape is SignalShape.ARROW and lamp.color not in (
                    SignalColor.OFF,
                    SignalColor.UNKNOWN,
                ):
                    any_arrow = True
                    if lamp.direction is wanted:
                        arrows.append((i, lamp.color))
        if arrows:
            colors = {c for _, c in arrows}
            if len(colors) == 1:
                return AssociationResult(arrows[0][1], False, arrows[0][0], "matching arrow")
            return AssociationResult(
                SignalColor.UNKNOWN, True, None, "conflicting arrows for movement"
            )

        ordered = sorted(signals, key=lambda p: p[1].box.center_x)
        if movement is IntendedMovement.LEFT:
            idx, chosen = ordered[0]
        elif movement is IntendedMovement.RIGHT:
            idx, chosen = ordered[-1]
        elif movement is IntendedMovement.STRAIGHT:
            centre = self.image_width / 2.0
            idx, chosen = min(ordered, key=lambda p: abs(p[1].box.center_x - centre))
        else:
            return AssociationResult(
                SignalColor.UNKNOWN, True, None, "no positional prior for U-turn"
            )

        lit_arrows = [lamp for lamp in chosen.lit_lamps if lamp.is_arrow]
        if any_arrow and lit_arrows and len(lit_arrows) == len(chosen.lit_lamps):
            # The chosen head only shows arrows for other movements.
            return AssociationResult(
                SignalColor.UNKNOWN, True, idx, "chosen head shows arrows for another movement"
            )
        if chosen.flashing is FlashingState.FLASHING:
            return AssociationResult(SignalColor.UNKNOWN, True, idx, "flashing indication")
        color = _dominant_color(chosen)
        if color is SignalColor.UNKNOWN:
            return AssociationResult(SignalColor.UNKNOWN, True, idx, "chosen signal unreadable")
        return AssociationResult(color, False, idx, "positional heuristic")
