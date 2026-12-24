# Raspberry Pi 5 bench replay

This folder runs the MyLight ONNX pipeline on a Raspberry Pi 5 (4 GB, 64-bit
Raspberry Pi OS Bookworm) for offline replays of recorded clips and for a
stationary bench soak test with Camera Module 3. It is not meant for use in a
moving vehicle.

**Status: not yet run on Pi hardware.** All latency and memory numbers in this
repository were measured on an x86-64 desktop CPU (see
`benchmarks/results/phase7_onnx_benchmark.json`). The scripts here are ready to
run, but there are no Pi 5 results until the steps below have been run on a
real board.

## 1. Install

```bash
git clone <this repo> mylight && cd mylight
bash deploy/pi/setup_pi.sh          # venv with onnxruntime + OpenCV, no PyTorch
source .venv-pi/bin/activate
```

## 2. Copy the models

The trained weights are not in git. From the machine that has
`training/artifacts/`:

```bash
rsync -av training/artifacts/onnx/*.onnx            pi@<pi>:mylight/models/onnx/
rsync -av training/artifacts/association/{association_config.json,hgb.pkl,mlp.npz,mlp_fp32.onnx} \
          pi@<pi>:mylight/models/association/
```

Needed: `detector_tiles4_736x832_{fp32,int8}.onnx`, `classifier_b8_96_{fp32,int8}.onnx`
and the association files. The weights inherit the non-commercial terms of
their training data (OpenLane-V2 / Argoverse 2 and LISA are CC BY-NC-SA 4.0,
Bosch is non-commercial).

## 3. Recorded-clip benchmark

```bash
python deploy/pi/run_bench_replay.py --input clip.mp4 --precision int8 --threads 4
python deploy/pi/run_bench_replay.py --input clip.mp4 --precision fp32 --threads 4
```

Each run writes `bench_results/bench_<time>.jsonl` (per-frame stage latency,
RSS and temperature samples) and `bench_<time>_summary.json` (p50/p95 per
stage, processed FPS, dropped frames, peak RSS, max SoC temperature).

## 4. 30-minute stationary soak

With a recorded clip on loop, paced like a 10 fps camera:

```bash
python deploy/pi/run_bench_replay.py --input frames_dir/ --loop --source-fps 10 \
    --soak-minutes 30 --precision int8
```

With Camera Module 3 on a fixed bench mount (picamera2):

```bash
python deploy/pi/run_bench_replay.py --camera --camera-size 2304x1296 --source-fps 10 \
    --soak-minutes 30 --precision int8
```

The producer feeds a bounded queue (`--queue-size`, default 4). When the
pipeline falls behind, the oldest frame is dropped and counted, so memory stays
bounded and the reported FPS is what the Pi actually processed. Temperature
comes from `/sys/class/thermal/thermal_zone0/temp`; use active cooling for the
soak and watch for throttling (`vcgencmd get_throttled`).

## What to record

Please keep the summary JSON from each run, plus the Pi model string, cooling
setup, OS version and `onnxruntime` version. Those files are the only source
for any Pi 5 numbers in the README.
