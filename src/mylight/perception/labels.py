"""Map dataset-specific traffic-light labels onto the MyLight taxonomy.

Each mapping returns a :class:`CropLabel` with colour, shape and direction
targets. A target of ``None`` means the dataset does not supervise that head
for this box, and the loss for that head is masked out.

Conventions:

* Circular lamps carry direction ``UNKNOWN`` (only arrows have a direction).
* Combined arrows such as Bosch ``GreenStraightRight`` map to direction
  ``OTHER`` because a single direction label cannot describe them.
* OpenLane-V2 has colour only; its ``unknown`` attribute is kept as colour
  ``UNKNOWN`` and shape/direction are masked.
"""

from __future__ import annotations

from dataclasses import dataclass

from mylight.perception.taxonomy import ArrowDirection, SignalColor, SignalShape

COLORS: tuple[SignalColor, ...] = (
    SignalColor.RED,
    SignalColor.YELLOW,
    SignalColor.GREEN,
    SignalColor.OFF,
    SignalColor.UNKNOWN,
)
SHAPES: tuple[SignalShape, ...] = (SignalShape.CIRCLE, SignalShape.ARROW, SignalShape.OTHER)
DIRECTIONS: tuple[ArrowDirection, ...] = (
    ArrowDirection.LEFT,
    ArrowDirection.RIGHT,
    ArrowDirection.STRAIGHT,
    ArrowDirection.U_TURN,
    ArrowDirection.OTHER,
    ArrowDirection.UNKNOWN,
)

IGNORE = -1


@dataclass(frozen=True)
class CropLabel:
    color: SignalColor | None
    shape: SignalShape | None
    direction: ArrowDirection | None

    def indices(self) -> tuple[int, int, int]:
        """Class indices per head, with IGNORE for unsupervised heads."""
        return (
            COLORS.index(self.color) if self.color is not None else IGNORE,
            SHAPES.index(self.shape) if self.shape is not None else IGNORE,
            DIRECTIONS.index(self.direction) if self.direction is not None else IGNORE,
        )


_COLOR_WORDS = {
    "Red": SignalColor.RED,
    "Yellow": SignalColor.YELLOW,
    "Green": SignalColor.GREEN,
}
_DIRECTION_WORDS = {
    "Left": ArrowDirection.LEFT,
    "Right": ArrowDirection.RIGHT,
    "Straight": ArrowDirection.STRAIGHT,
}


def bosch_label(label: str) -> CropLabel:
    """Bosch Small Traffic Lights label, e.g. ``Red``, ``GreenLeft``, ``off``."""
    if label.lower() == "off":
        return CropLabel(SignalColor.OFF, None, None)
    word = next((w for w in _COLOR_WORDS if label.startswith(w)), None)
    if word is None:
        raise ValueError(f"unknown Bosch label: {label}")
    color = _COLOR_WORDS[word]
    rest = label[len(word) :]
    if not rest:
        return CropLabel(color, SignalShape.CIRCLE, ArrowDirection.UNKNOWN)
    words = []
    while rest:
        for direction_word in _DIRECTION_WORDS:
            if rest.startswith(direction_word):
                words.append(direction_word)
                rest = rest[len(direction_word) :]
                break
        else:
            raise ValueError(f"unknown Bosch label: {label}")
    if len(words) == 1:
        return CropLabel(color, SignalShape.ARROW, _DIRECTION_WORDS[words[0]])
    return CropLabel(color, SignalShape.ARROW, ArrowDirection.OTHER)


LISA_CLASSES = ("go", "goForward", "goLeft", "stop", "stopLeft", "warning", "warningLeft")

_LISA = {
    "go": CropLabel(SignalColor.GREEN, SignalShape.CIRCLE, ArrowDirection.UNKNOWN),
    "goForward": CropLabel(SignalColor.GREEN, SignalShape.ARROW, ArrowDirection.STRAIGHT),
    "goLeft": CropLabel(SignalColor.GREEN, SignalShape.ARROW, ArrowDirection.LEFT),
    "stop": CropLabel(SignalColor.RED, SignalShape.CIRCLE, ArrowDirection.UNKNOWN),
    "stopLeft": CropLabel(SignalColor.RED, SignalShape.ARROW, ArrowDirection.LEFT),
    "warning": CropLabel(SignalColor.YELLOW, SignalShape.CIRCLE, ArrowDirection.UNKNOWN),
    "warningLeft": CropLabel(SignalColor.YELLOW, SignalShape.ARROW, ArrowDirection.LEFT),
}


def lisa_label(label: str | int) -> CropLabel:
    """LISA label name or YOLO class index from the public box export."""
    name = LISA_CLASSES[label] if isinstance(label, int) else label
    return _LISA[name]


_OLV2_COLOR = {
    0: SignalColor.UNKNOWN,
    1: SignalColor.RED,
    2: SignalColor.GREEN,
    3: SignalColor.YELLOW,
}


def openlane_v2_label(attribute: int) -> CropLabel:
    """OpenLane-V2 traffic-light attribute (0 unknown, 1 red, 2 green, 3 yellow)."""
    return CropLabel(_OLV2_COLOR.get(attribute, SignalColor.UNKNOWN), None, None)
