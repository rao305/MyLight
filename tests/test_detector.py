import numpy as np
import pytest

from mylight.perception.det_metrics import DetectionAccumulator, average_precision, match_by_score
from mylight.perception.detector import (
    SignalHeadDetector,
    Tile,
    decode,
    merge_tile_detections,
    nms,
    upper_tiles,
)


def test_upper_tiles_cover_upper_region_with_overlap():
    tiles = upper_tiles(1550, 2048)
    assert len(tiles) == 4
    assert {t.width for t in tiles} == {832} and {t.height for t in tiles} == {736}
    xs = sorted({t.x0 for t in tiles})
    ys = sorted({t.y0 for t in tiles})
    assert xs[0] == 0 and xs[-1] + 832 == 1550
    assert ys[0] == 0 and ys[-1] + 736 == round(2048 * 0.65)
    assert xs[0] + 832 - xs[1] >= 96 and ys[0] + 736 - ys[1] >= 96


def test_upper_tiles_single_tile_when_frame_is_small():
    tiles = upper_tiles(800, 600, upper_fraction=1.0)
    assert tiles == [Tile(0, 0, 832, 736)]


def test_nms_suppresses_overlaps_and_nested_boxes():
    boxes = np.array([[0, 0, 10, 20], [1, 1, 11, 21], [2, 2, 6, 10], [50, 50, 60, 70]], np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    assert nms(boxes, scores, 0.5) == [0, 3]


def test_merge_shifts_tiles_and_dedups_overlap():
    tiles = [Tile(0, 0, 100, 100), Tile(60, 0, 100, 100)]
    same = np.array([[70, 10, 80, 30]], np.float32)
    per_tile = [
        (same, np.array([0.9], np.float32)),
        (same - np.array([60, 0, 60, 0], np.float32), np.array([0.8], np.float32)),
    ]
    boxes, scores = merge_tile_detections(per_tile, tiles, 160, 100)
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0], [70, 10, 80, 30])


def test_merge_downweights_box_cut_by_interior_edge():
    tiles = [Tile(0, 0, 100, 100), Tile(60, 0, 100, 100)]
    cut = (np.array([[90, 10, 100, 30]], np.float32), np.array([0.9], np.float32))
    empty = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
    _, scores = merge_tile_detections([cut, empty], tiles, 160, 100, edge_penalty=0.5)
    assert scores[0] == pytest.approx(0.45)


def test_decode_recovers_box_from_peak():
    peaks = np.zeros((1, 8, 8), np.float32)
    reg = np.zeros((4, 8, 8), np.float32)
    peaks[0, 3, 5] = 0.9
    reg[:, 3, 5] = [np.log(10.0), np.log(20.0), 0.5, 0.25]
    boxes, scores = decode(peaks, reg, 0.5)
    np.testing.assert_allclose(boxes[0], [17, 3, 27, 23], atol=1e-4)
    assert scores[0] == pytest.approx(0.9)


def _fake_backend(batch):
    n, _, h, w = batch.shape
    peaks = np.zeros((n, 1, h // 4, w // 4), np.float32)
    reg = np.zeros((n, 4, h // 4, w // 4), np.float32)
    peaks[:, 0, 10, 10] = 0.8
    reg[:, :, 10, 10] = [np.log(12.0), np.log(30.0), 0.5, 0.5]
    return peaks, reg


@pytest.mark.parametrize("mode", ["full_frame", "tiled_upper"])
def test_detector_modes_return_frame_coordinates(mode):
    det = SignalHeadDetector(_fake_backend, mode=mode, score_threshold=0.5)
    dets = det.detect(np.zeros((2048, 1550, 3), np.uint8))
    assert dets
    for d in dets:
        assert 0 <= d.box.x_min < d.box.x_max <= 1550
        assert 0 <= d.box.y_min < d.box.y_max <= 2048


def test_match_and_ap():
    gt = np.array([[0, 0, 10, 20], [30, 0, 40, 20]], np.float32)
    pred = np.array([[0, 0, 10, 20], [100, 0, 110, 20], [30, 1, 40, 21]], np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    m = match_by_score(pred, scores, gt, 0.5)
    assert m.tolist() == [0, -1, 1]
    ap = average_precision(scores, m >= 0, 2)
    assert ap == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_accumulator_size_bins():
    acc = DetectionAccumulator()
    gt = np.array([[0, 0, 10, 20], [100, 0, 140, 80]], np.float32)
    pred = np.array([[0, 0, 10, 20]], np.float32)
    acc.add(pred, np.array([0.9]), gt)
    s = acc.summary()
    assert s["width <16"]["recall"] == 1.0
    assert s["width >=32"]["recall"] == 0.0
    assert s["overall"]["tp"] == 1 and s["overall"]["fn"] == 1


torch = pytest.importorskip("torch")


def test_network_forward_shapes_and_targets():
    from mylight.perception.detector_model import SignalHeadNet, detection_loss, encode_targets

    net = SignalHeadNet(pretrained=False).eval()
    x = torch.rand(2, 3, 128, 160)
    logits, reg = net(x)
    assert logits.shape == (2, 1, 32, 40) and reg.shape == (2, 4, 32, 40)
    heat, regt, mask = encode_targets(np.array([[20, 30, 32, 60]], np.float32), 128, 160)
    assert heat.max() == 1.0 and mask.sum() == 1
    iy, ix = np.argwhere(mask[0])[0]
    assert regt[0, iy, ix] == pytest.approx(np.log(12.0))
    t = [torch.from_numpy(a)[None].repeat(2, 1, 1, 1) for a in (heat, regt, mask)]
    loss, parts = detection_loss(logits, reg, *t)
    assert torch.isfinite(loss) and set(parts) == {"focal", "size", "offset"}


def test_onnx_export_static_shape_matches_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    from mylight.perception.detector import onnx_backend
    from mylight.perception.detector_model import SignalHeadNet, export_onnx, torch_backend

    torch.manual_seed(0)
    net = SignalHeadNet(pretrained=False).eval()
    path = str(tmp_path / "det.onnx")
    export_onnx(net, path, batch=2, height=96, width=128)
    import onnx

    shape = [d.dim_value for d in onnx.load(path).graph.input[0].type.tensor_type.shape.dim]
    assert shape == [2, 3, 96, 128]
    x = np.random.default_rng(0).random((3, 3, 96, 128), dtype=np.float32)
    p_onnx, r_onnx = onnx_backend(path)(x)
    p_t, r_t = torch_backend(net)(x)
    np.testing.assert_allclose(r_onnx, r_t, atol=1e-3)
    # Peak masks can flip on near-ties between neighbouring cells of an
    # untrained network; values must agree wherever both graphs keep a peak.
    both = (p_onnx > 0) & (p_t > 0)
    assert both.mean() > 0 and ((p_onnx > 0) != (p_t > 0)).mean() < 0.01
    np.testing.assert_allclose(p_onnx[both], p_t[both], atol=1e-4)


def test_missed_box_diagnostic_separates_threshold_and_localization():
    from mylight.perception.det_metrics import missed_box_diagnostic

    gt = np.array([0, 0, 10, 10])
    exact = np.array([[0, 0, 10, 10]])
    near = np.array([[5, 5, 15, 15]])
    assert (
        missed_box_diagnostic(gt, exact, np.array([0.2]), 0.4)["reason"] == "below_score_threshold"
    )
    assert missed_box_diagnostic(gt, exact, np.array([0.8]), 0.4)["reason"] == "matching_contention"
    assert missed_box_diagnostic(gt, near, np.array([0.8]), 0.4)["reason"] == "poor_localization"
    assert (
        missed_box_diagnostic(gt, np.empty((0, 4)), np.empty(0), 0.4)["reason"]
        == "no_nearby_candidate"
    )
