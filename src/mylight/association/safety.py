"""Offline replay annotations, never permission to enter an intersection.

A recognized green is a model observation; it is not a driving decision.
Retain the old go field as false for compatibility so a consumer cannot mistake
an experimental prediction for an authorization to proceed.
"""

from __future__ import annotations


def turn_safety(color: str, movement: str, temporal_state: str | None = None) -> dict:
    color = str(color)
    movement = str(movement).upper()
    temporal = str(temporal_state or "")
    caution = None
    observed_green = (
        color == "GREEN"
        and movement in {"LEFT", "RIGHT", "STRAIGHT", "U_TURN"}
        and not temporal.startswith("FLASHING")
    )
    if temporal.startswith("FLASHING_RED") or (color == "RED" and "FLASHING" in temporal):
        caution = "flashing_red_stop"
    elif temporal.startswith("FLASHING_YELLOW"):
        caution = "flashing_yellow_caution"
    elif color == "RED" and movement == "RIGHT":
        caution = "right_on_red_stop_then_proceed_only_if_permitted"
    elif color == "RED":
        caution = "red_stop"
    return {"go": False, "observed_green": observed_green, "caution": caution}
