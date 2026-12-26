import numpy as np
import pytest

from mylight.perception.classifier import (
    INPUT_SIZE,
    Thresholds,
    flip_direction,
    flip_direction_index,
    hflip_with_label,
    interpret,
    letterbox,
)
from mylight.perception.labels import COLORS, DIRECTIONS, IGNORE, SHAPES
from mylight.perception.taxonomy import ArrowDirection, SignalColor, SignalShape


def _one_hot(n, k, p=0.9):
    v = np.full(n, (1 - p) / (n - 1), np.float32)
    v[k] = p
    return v


def test_flip_swaps_left_and_right_only():
    assert flip_direction(ArrowDirection.LEFT) is ArrowDirection.RIGHT
    assert flip_direction(ArrowDirection.RIGHT) is ArrowDirection.LEFT
    for d in (
        ArrowDirection.STRAIGHT,
        ArrowDirection.U_TURN,
        ArrowDirection.OTHER,
        ArrowDirection.UNKNOWN,
    ):
        assert flip_direction(d) is d
    for d in DIRECTIONS:
        assert DIRECTIONS[flip_direction_index(DIRECTIONS.index(d))] is flip_direction(d)
    assert flip_direction_index(IGNORE) == IGNORE


def test_hflip_with_label_mirrors_pixels_and_label():
    img = np.zeros((4, 6, 3), np.uint8)
    img[:, 0] = 255
    out, d = hflip_with_label(img, DIRECTIONS.index(ArrowDirection.LEFT))
    assert out[:, -1].min() == 255 and out[:, 0].max() == 0
    assert DIRECTIONS[d] is ArrowDirection.RIGHT
    out2, d2 = hflip_with_label(out, d)
    np.testing.assert_array_equal(out2, img)
    assert DIRECTIONS[d2] is ArrowDirection.LEFT


def test_letterbox_keeps_aspect_and_size():
    crop = np.full((40, 10, 3), 200, np.uint8)
    canvas = letterbox(crop)
    assert canvas.shape == (INPUT_SIZE, INPUT_SIZE, 3)
    cols = np.where(canvas[:, :, 0].max(axis=0) > 0)[0]
    assert 20 <= len(cols) <= 28


def test_narrow_crop_abstains_on_shape_and_direction_with_reason():
    pred = interpret(
        _one_hot(5, COLORS.index(SignalColor.RED)),
        _one_hot(3, SHAPES.index(SignalShape.ARROW)),
        _one_hot(6, DIRECTIONS.index(ArrowDirection.LEFT)),
        crop_width=12.0,
    )
    assert pred.color is SignalColor.RED
    assert pred.shape is SignalShape.UNKNOWN and pred.direction is ArrowDirection.UNKNOWN
    assert pred.abstain_reasons == {"shape": "too_small", "direction": "too_small"}


def test_readable_arrow_reports_direction_and_probabilities():
    pred = interpret(
        _one_hot(5, COLORS.index(SignalColor.GREEN)),
        _one_hot(3, SHAPES.index(SignalShape.ARROW)),
        _one_hot(6, DIRECTIONS.index(ArrowDirection.LEFT)),
        crop_width=24.0,
    )
    assert (pred.color, pred.shape, pred.direction) == (
        SignalColor.GREEN,
        SignalShape.ARROW,
        ArrowDirection.LEFT,
    )
    assert not pred.abstained
    assert sum(pred.direction_probs.values()) == pytest.approx(1.0)


def test_low_confidence_colour_abstains():
    pred = interpret(
        _one_hot(5, 0, p=0.4),
        _one_hot(3, 0),
        _one_hot(6, 5),
        crop_width=30.0,
        thresholds=Thresholds(color=0.6),
    )
    assert pred.color is SignalColor.UNKNOWN and pred.abstain_reasons["color"] == "low_confidence"


def test_circle_has_no_direction_and_secondary_colour_is_kept():
    color = np.array([0.55, 0.05, 0.38, 0.01, 0.01], np.float32)
    pred = interpret(color, _one_hot(3, 0), _one_hot(6, 0), crop_width=30.0)
    assert pred.shape is SignalShape.CIRCLE and pred.direction is ArrowDirection.UNKNOWN
    assert pred.secondary_color is SignalColor.GREEN


torch = pytest.importorskip("torch")


def test_multihead_output_shapes_and_masked_loss():
    from mylight.perception.classifier_model import (
        MultiHeadSignalNet,
        class_weights,
        multihead_loss,
    )

    net = MultiHeadSignalNet(pretrained=False).eval()
    c, s, d = net(torch.rand(4, 3, INPUT_SIZE, INPUT_SIZE))
    assert c.shape == (4, 5) and s.shape == (4, 3) and d.shape == (4, 6)
    targets = torch.tensor([[0, IGNORE, IGNORE], [2, 1, 0], [4, IGNORE, IGNORE], [1, 0, 5]])
    w = tuple(torch.ones(n) for n in (5, 3, 6))
    loss, parts = multihead_loss((c, s, d), targets, w)
    assert torch.isfinite(loss) and set(parts) == {"color", "shape", "direction"}
    cw = class_weights(np.array([1000, 10, 100, 0, 5]), cap=5.0)
    assert cw[1] > cw[2] > cw[0] and cw.max() <= 5.0


def test_classifier_onnx_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    from mylight.perception.classifier import onnx_classifier_backend
    from mylight.perception.classifier_model import (
        MultiHeadSignalNet,
        export_onnx,
        torch_classifier_backend,
    )

    torch.manual_seed(0)
    net = MultiHeadSignalNet(pretrained=False).eval()
    path = str(tmp_path / "cls.onnx")
    export_onnx(net, path, batch=4)
    x = np.random.default_rng(0).random((6, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for a, b in zip(
        onnx_classifier_backend(path)(x), torch_classifier_backend(net)(x), strict=True
    ):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-4)
