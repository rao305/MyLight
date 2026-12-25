"""Turn-safety flags applied after a governing-signal decision.

A red indication is never treated as permission to proceed. A right turn on red
is reported as a caution: stop first, and proceed only where a right turn on red
is allowed. Flashing red is a stop. Flashing yellow is a caution. The colour
itself is not rewritten to GREEN.
"""

from __future__ import annotations


def turn_safety(color: str, movement: str, temporal_state: str | None = None) -> dict:
    color = str(color)
    movement = str(movement).upper()
    temporal = str(temporal_state or "")
    caution = None
    go = color == "GREEN"
    if temporal.startswith("FLASHING_RED") or (color == "RED" and "FLASHING" in temporal):
        go = False
        caution = "flashing_red_stop"
    elif temporal.startswith("FLASHING_YELLOW"):
        go = False
        caution = "flashing_yellow_caution"
    elif color == "RED" and movement == "RIGHT":
        go = False
        caution = "right_on_red_stop_then_proceed_only_if_permitted"
    elif color == "RED":
        go = False
        caution = "red_stop"
    elif color != "GREEN":
        go = False
    return {"go": bool(go), "caution": caution}
