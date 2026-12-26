# MyLight

Offline lane-aware traffic signal recognition research prototype.

MyLight studies whether a vision system can identify the traffic signal that governs a
specific lane and intended movement, instead of reacting to any green light in view. The
motivating case is a dedicated left-turn arrow that stays red while the adjacent through
lanes turn green.

MyLight is a research prototype. It does not control a vehicle and must not be used to
decide whether to proceed through an intersection.

## Status

Phase 1 (data feasibility and baseline) is complete. Details are in
`docs/phase1_feasibility.md` and `docs/data_and_licenses.md`.

Held-out results on OpenLane-V2 subset A (272 scored ego-lane queries):

| Baseline (oracle boxes and colours) | Coverage | Correct / answered | Wrong-lane green |
| --- | --- | --- | --- |
| A: generic any-green | 272/272 | 254/272 | 18 |
| B: nearest/plausible heuristic | 165/272 | 160/165 | 0 |

The pretrained SSDLite detector finds few small traffic lights at full-frame 320 input
(recall 83/2,071 at IoU 0.5), so the end-to-end pipeline results are limited by detection.
Arrow direction is readable in native images only for heads wider than roughly 15 px.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,models]"
.venv/bin/pytest -q
```

## Reproducing Phase 1

Datasets are not included. After downloading them (see `docs/data_and_licenses.md`):

```bash
python training/build_split.py --olv2-root <olv2_info_ls> --av2-root <av2/val>
python training/audit_datasets.py
python benchmarks/run_phase1_baseline.py --olv2-root <olv2_info_ls> --av2-root <av2/val>
```

Development and inference run on CPU. Model training in later phases targets a CUDA GPU,
with CPU fallback for local tests, and edge inference uses ONNX Runtime on CPU and
Raspberry Pi 5.

## License

Code is released under the MIT License. Datasets used for evaluation keep their own
licenses; see `docs/data_and_licenses.md`.
