import os
import time

import numpy as np
import pytest

from mylight.inference.bench import BoundedFrameQueue, read_temperature_c, rss_mb, run_bench

ARTIFACTS = "training/artifacts"


def test_queue_drops_oldest_when_full():
    q = BoundedFrameQueue(2)
    for i in range(5):
        q.put(i)
    assert q.dropped == 3 and len(q) == 2
    assert q.get() == 3 and q.get() == 4
    q.close()
    assert q.get(timeout=0.1) is None


def test_queue_get_times_out():
    q = BoundedFrameQueue(1)
    t0 = time.monotonic()
    assert q.get(timeout=0.05) is None
    assert time.monotonic() - t0 < 1.0
    with pytest.raises(ValueError):
        BoundedFrameQueue(0)


def test_temperature_reader(tmp_path):
    p = tmp_path / "temp"
    p.write_text("51234\n")
    assert read_temperature_c(str(p)) == pytest.approx(51.234)
    assert read_temperature_c(str(tmp_path / "missing")) is None
    assert rss_mb() > 0


def test_run_bench_processes_all_frames_without_pacing(tmp_path):
    frames = [np.zeros((4, 4, 3), np.uint8)] * 12
    stats = run_bench(
        lambda img, ts: {"total": 1.0}, frames, queue_size=3, log_path=str(tmp_path / "log.jsonl")
    )
    s = stats.summary()
    assert s["frames_processed"] == 12 and s["frames_dropped"] == 0
    assert s["latency_ms"]["total"]["p50"] == 1.0
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 12


def test_run_bench_drops_frames_when_consumer_is_slow():
    frames = [np.zeros((4, 4, 3), np.uint8)] * 30

    def slow(img, ts):
        time.sleep(0.02)
        return {"total": 20.0}

    stats = run_bench(slow, frames, queue_size=2, source_fps=200.0)
    assert stats.dropped > 0
    assert stats.frames + stats.dropped == 30


def test_soak_loop_stops_at_duration():
    frames = [np.zeros((4, 4, 3), np.uint8)] * 3
    stats = run_bench(
        lambda img, ts: {"total": 0.1}, frames, duration_s=0.3, loop=True, source_fps=100.0
    )
    assert stats.frames > 3  # looped
    assert stats.wall_s < 2.0


def test_association_mlp_onnx_export_matches_numpy(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from mylight.association.features import N_FEATURES
    from mylight.association.learned import MLPPairScorer, OnnxPairScorer
    from mylight.inference.onnx_export import export_association_mlp, quantize_dynamic_int8

    rng = np.random.default_rng(1)
    params = {
        "mean": rng.normal(size=N_FEATURES),
        "std": np.abs(rng.normal(size=N_FEATURES)) + 0.5,
        "w1": rng.normal(size=(16, N_FEATURES)) * 0.3,
        "b1": rng.normal(size=16) * 0.1,
        "w2": rng.normal(size=(16, 16)) * 0.3,
        "b2": rng.normal(size=16) * 0.1,
        "w3": rng.normal(size=(1, 16)) * 0.3,
        "b3": rng.normal(size=1) * 0.1,
    }
    MLPPairScorer(params).save(str(tmp_path / "mlp.npz"))
    export_association_mlp(str(tmp_path / "mlp.npz"), str(tmp_path / "mlp.onnx"))
    x = rng.normal(size=(7, N_FEATURES)).astype(np.float32)
    ref = MLPPairScorer.load(str(tmp_path / "mlp.npz")).predict_proba(x)
    got = OnnxPairScorer(str(tmp_path / "mlp.onnx")).predict_proba(x)
    np.testing.assert_allclose(ref, got, atol=1e-5)
    quantize_dynamic_int8(str(tmp_path / "mlp.onnx"), str(tmp_path / "mlp_int8.onnx"))
    q = OnnxPairScorer(str(tmp_path / "mlp_int8.onnx")).predict_proba(x)
    assert np.abs(q - ref).max() < 0.1


@pytest.mark.skipif(
    not os.path.exists(os.path.join(ARTIFACTS, "onnx", "detector_tiles4_736x832_int8.onnx")),
    reason="INT8 artifacts not available",
)
@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_onnx_pipeline_smoke(precision):
    pytest.importorskip("onnxruntime")
    from mylight.inference.pipeline import STAGES, MyLightPipeline

    pipe = MyLightPipeline.from_artifacts(ARTIFACTS, precision, threads=2)
    img = np.random.default_rng(0).integers(0, 255, (800, 600, 3), dtype=np.uint8)
    res = pipe.process(img, 0.0, "LEFT")
    assert set(res.latency_ms) == set(STAGES)
    assert res.latency_ms["total"] > 0
