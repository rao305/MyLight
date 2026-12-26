import numpy as np

from mylight.perception.color_baseline import estimate_color
from mylight.perception.taxonomy import SignalColor


def head(bgr_lit, position, w=18, h=54):
    img = np.full((h, w, 3), 30, np.uint8)
    third = h // 3
    y0 = position * third + 3
    img[y0 : y0 + third - 6, 4 : w - 4] = bgr_lit
    return img


def test_red_top_lamp():
    assert estimate_color(head((0, 0, 230), 0)).color is SignalColor.RED


def test_yellow_middle_lamp():
    assert estimate_color(head((0, 200, 230), 1)).color is SignalColor.YELLOW


def test_green_bottom_lamp():
    assert estimate_color(head((60, 220, 0), 2)).color is SignalColor.GREEN


def test_dark_crop_is_off():
    assert estimate_color(np.full((40, 14, 3), 20, np.uint8)).color is SignalColor.OFF


def test_empty_crop_is_unknown():
    assert estimate_color(np.zeros((0, 0, 3), np.uint8)).color is SignalColor.UNKNOWN
