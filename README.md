# MyLight

**Lane-aware traffic signal research, built for offline computer vision.**

A green light in the next lane is not necessarily your green light. MyLight explores how a perception system can distinguish signals, recognize painted turn arrows, and abstain when it cannot establish lane ownership.

**95.8% painted-arrow detection recall** · 83.0% correct direction recall on held-out CeyMo.

[Benchmark](#benchmark) · [Try the model](#run-locally) · [Technical report](docs/explicit_arrow_research.md)

![CeyMo full-image benchmark: 95.8% painted-arrow detection recall and 83.0% recall with correct direction](docs/figures/arrow_benchmark.svg)

## Demo

![Recorded intersection replay comparing any-green detection against lane-aware signal association](docs/figures/demo_side_by_side.gif)

*Earlier recorded intersection replay: an adjacent through lane has a green light while the left-turn lane faces a red arrow. The association demo is not the new arrow detector's benchmark.*

## Benchmark

The latest experiment trains a MobileNetV3-FPN localizer on road-marking annotations and combines it with a lightweight HOG/linear direction classifier. The ONNX localizer and NumPy-based direction head run offline on CPU.

| Held-out CeyMo · 788 images | Precision | Recall |
| --- | ---: | ---: |
| Painted arrow localization | 88.8% | **95.8%** (547/571) |
| Localization + correct direction | 81.9% | **83.0%** (474/571) |

Localization AP50: **96.4%**. IoU ≥ 0.5; checkpoint and thresholds selected on development data. See the [frozen benchmark](benchmarks/results/ceymo_full_frame_arrow.json) and [per-direction breakdown](docs/explicit_arrow_research.md#frozen-full-frame-results).

Earlier signal-association research reduced wrong-lane green classifications from 18 to 3 on 272 OpenLane-V2 queries. All 18 original conflicts came from one intersection, and the rule was revised after inspecting held-out failures, so that result is exploratory. [Full association report](docs/report.md).

## Architecture

- **Signal perception:** tiled detection → color/shape/direction classification → temporal tracking.
- **Lane evidence:** separate arrow localization → direction classification → observed lane-boundary check.
- **Association research:** score lane-to-signal evidence; abstain on ambiguity.

The explicit arrow experiment remains separate from the original signal-association pipeline. Explore the [detector](src/mylight/perception/detector_model.py), [marking evidence](src/mylight/perception/road_arrow.py), and [training](training/train_ceymo_arrow_detector.py).

## Run locally

Python 3.12 · ONNX Runtime · no GPU required for the saved-image inspector.

```bash
git clone https://github.com/rao305/MyLight.git
cd MyLight
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[road-arrow]"
mkdir -p models/arrow
curl -fL https://github.com/rao305/MyLight/releases/download/v0.1.0-artifacts/MyLight-explicit-arrow-onnx.tar.gz | tar -xz -C models/arrow
python benchmarks/replay_road_arrows.py --image saved-frame.jpg \
  --detector models/arrow/arrow-detector.onnx \
  --classifier models/arrow/arrow_linear.npz \
  --report models/arrow/arrow-results/report.json --output inspection
```

Supply a saved road image. Outputs: annotated JPEG and JSON; ownership is unknown without observed bounds.

## Project status

Offline prototype and benchmark complete. Left-turn and combined-arrow recall remain weaker; US lane-to-signal ownership and Raspberry Pi performance are unverified. **Not a driving aid or permission to proceed.**

[Recall investigation](docs/recall_investigation.md) · [Original model cards](docs/phase2_3_models.md) · [Data and licenses](docs/data_and_licenses.md) · [MIT license](LICENSE)

Road-marking data: [CeyMo](https://github.com/oshadajay/CeyMo), Jayasinghe et al. (WACV 2022).
