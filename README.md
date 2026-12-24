# MyLight

Offline lane-aware traffic signal recognition research prototype.

MyLight studies whether a vision system can identify the traffic signal that governs a
specific lane and intended movement, instead of reacting to any green light in view. The
motivating case is a dedicated left-turn arrow that stays red while the adjacent through
lanes turn green.

MyLight is a research prototype. It does not control a vehicle and must not be used to
decide whether to proceed through an intersection.

## Status

Phase 1 (data feasibility and baseline) is in progress. See `docs/` for the dataset audit
and baseline results.

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,models]"
.venv/bin/pytest -q
```

## License

Code is released under the MIT License. Datasets used for evaluation keep their own
licenses; see `docs/data_and_licenses.md`.
