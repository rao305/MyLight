#!/usr/bin/env bash
# Set up MyLight bench replay on a Raspberry Pi 5 (64-bit Raspberry Pi OS Bookworm).
# Installs ONNX Runtime and OpenCV in a virtual environment. PyTorch is not needed.
#
# Usage (from the repository root on the Pi):
#   bash deploy/pi/setup_pi.sh
#   # then copy the exported models into ./models (see deploy/pi/README.md)
set -euo pipefail

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "warning: expected aarch64 (64-bit Raspberry Pi OS), found $(uname -m)" >&2
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip libatlas-base-dev
# picamera2 ships as an OS package; the venv can see it through system site packages.
sudo apt-get install -y python3-picamera2 || echo "python3-picamera2 not installed (camera bench disabled)"

python3 -m venv --system-site-packages .venv-pi
source .venv-pi/bin/activate
pip install --upgrade pip
pip install "onnxruntime>=1.18" opencv-python-headless numpy scipy scikit-learn threadpoolctl pillow pyyaml psutil
pip install --no-deps -e .

mkdir -p models/onnx models/association bench_results
python - <<'EOF'
import onnxruntime, cv2, numpy, sklearn
print("onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())
print("opencv", cv2.__version__, "numpy", numpy.__version__, "scikit-learn", sklearn.__version__)
EOF
echo "Setup done. Copy models into ./models, then run deploy/pi/run_bench_replay.py"
