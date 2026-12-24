import pytest

from mylight.perception.labels import IGNORE, bosch_label, lisa_label, openlane_v2_label
from mylight.perception.taxonomy import ArrowDirection, SignalColor, SignalShape


def test_bosch_labels():
    lab = bosch_label("Red")
    assert (lab.color, lab.shape, lab.direction) == (
        SignalColor.RED,
        SignalShape.CIRCLE,
        ArrowDirection.UNKNOWN,
    )
    lab = bosch_label("GreenLeft")
    assert (lab.color, lab.shape, lab.direction) == (
        SignalColor.GREEN,
        SignalShape.ARROW,
        ArrowDirection.LEFT,
    )
    lab = bosch_label("RedStraightLeft")
    assert lab.shape is SignalShape.ARROW and lab.direction is ArrowDirection.OTHER
    lab = bosch_label("Yellow")
    assert lab.shape is SignalShape.CIRCLE and lab.direction is ArrowDirection.UNKNOWN
    assert bosch_label("off").indices()[1:] == (IGNORE, IGNORE)
    with pytest.raises(ValueError):
        bosch_label("Blue")


def test_lisa_labels():
    assert lisa_label("goForward").direction is ArrowDirection.STRAIGHT
    assert lisa_label(4).color is SignalColor.RED and lisa_label(4).direction is ArrowDirection.LEFT
    assert lisa_label("warning").shape is SignalShape.CIRCLE


def test_openlane_v2_labels_mask_shape_and_direction():
    assert openlane_v2_label(1).indices() == (0, IGNORE, IGNORE)
    assert openlane_v2_label(2).color is SignalColor.GREEN
    assert openlane_v2_label(0).color is SignalColor.UNKNOWN
