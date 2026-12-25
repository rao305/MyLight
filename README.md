# MyLight

Offline lane-aware traffic signal recognition (research prototype).

A driver in a left-turn lane can face a red arrow while the through lanes beside it
have a green light. A recognizer that reacts to any green in view gets this wrong.
MyLight asks which signal head governs the ego lane and its intended movement, what
state that head is in, and whether there is enough evidence to answer at all.

MyLight does not control a vehicle and must not be used to decide whether to proceed
through an intersection.

![Baseline any-green vs MyLight on a held-out left-turn conflict](docs/figures/demo_side_by_side.gif)

## How it works

```mermaid
flowchart LR
    A[Front camera frame] --> B[Tiled upper-frame detector]
    B --> C[Signal tracker]
    C --> D[Colour / shape / direction classifier]
    D --> E[Temporal state: steady, flashing, transition]
    F[Ego lane and intended movement] --> G[Lane-to-signal pair scorer]
    E --> G
    G --> H{Enough evidence?}
    H -->|yes| I[Governing signal state]
    H -->|no| J[Abstain: UNKNOWN]
```

## Results

Held-out OpenLane-V2 subset A split, location-disjoint, 272 scored ego-lane queries,
end to end (detector + classifier + association):

| Method | Coverage | Correct / answered | Wrong-lane green |
| --- | --- | --- | --- |
| A: generic any-green | 270/272 | 250/270 | 18 |
| B: nearest/plausible heuristic | 162/272 | 150/162 | 3 |
| MyLight learned association | 246/272 | 242/246 | 3 |
| MyLight at B's coverage (val-tuned) | 208/272 | 208/208 | 0 |

All 18 conflict queries come from one intersection, and the decision rule was revised
after inspecting held-out failures, so treat these numbers as optimistic. See
[docs/report.md](docs/report.md).

| Perception (held-out) | Result |
| --- | --- |
| Detector, tiled upper frame | P 1430/1887, R 1430/2071, AP@0.5 0.723 |
| Classifier colour, ground-truth crops | 971/1003 at coverage, 1 red read as green |

| ONNX Runtime CPU, x86-64 desktop | FP32 | "INT8" |
| --- | --- | --- |
| Pipeline total p50 / p95 (ms) | 112.7 / 131.9 | 118.2 / 136.2 |
| FPS | 8.7 | 8.4 |

Every INT8 variant lost more than 1 point of accuracy (best detector AP@0.5 0.695 vs
0.723; best classifier colour 0.955 vs 0.968), so the INT8 pipeline keeps the FP32
models. PyTorch and ONNX FP32 agree (classifier argmax agreement 1.0). Raspberry Pi 5
latency has not been measured; [deploy/pi](deploy/pi/README.md) is ready to run on a Pi.

![Benchmark summary](docs/figures/benchmark_summary.png)

### Automatic ego lane (`--movement auto`)

`--movement auto` infers the ego lane and its movement from road markings and
detected signal heads. On the 272 held-out queries it answered 154 (93 correct;
LEFT recall 24/70, precision 24/33). An optional ConvNeXt-Tiny CNN
(`MYLIGHT_EGO_LANE_CNN`) finds some RIGHT-only lanes (3/25, was 0/25) but fewer
LEFT lanes (9/70), so it is not the default. Association stays 242/246 with 3
wrong-lane greens. Red is never go; right-on-red is caution.

## Quickstart

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,models]"
.venv/bin/pytest -q

mylight inspect --input clip_or_frames/
mylight replay --input clip_or_frames/ --movement auto --output-dir replay_out/
mylight evaluate --records association_records.pkl
mylight benchmark --input frames/ --precision fp32
```

Trained weights and datasets are not included. `replay`, `evaluate` and `benchmark`
need the exported models under `training/artifacts/`.

## Documentation

- [Technical report](docs/report.md)
- [Data sources and licences](docs/data_and_licenses.md)
- [Phase 1 feasibility](docs/phase1_feasibility.md)
- [Detector and classifier model cards](docs/phase2_3_models.md)

## Licences and attribution

Code is MIT licensed. OpenLane-V2, Argoverse 2 sensor data and LISA Traffic Light are
CC BY-NC-SA 4.0; Bosch Small Traffic Lights is non-commercial. The MobileNetV3
backbones come from torchvision (BSD-3-Clause). ONNX Runtime is MIT licensed.
