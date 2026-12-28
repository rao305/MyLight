# MyLight: VZC offline adaptation pilot

**Research only. Not approved for driving or real-time alerts.**

250 official training images, 100 development images, 100 additional official-test images selected by frozen filename hash (offset 100). Filename and image hash overlap rejected. No independent location IDs verified; previous oracle study had seen test annotations. The image-level second test subset was not used during fitting/checkpoint selection.

Detector: original MobileNetV3 FPN weights fine-tuned for 600 steps; checkpoint selected on dev AP50; score threshold selected on dev F1 with precision floor 0.65. Color: existing MobileNetV3-Small representation frozen, only color head trained (300 steps), shape/arrow heads unchanged. Baseline score threshold 0.20, candidate 0.40. GPU RTX A5000, PyTorch 2.8 CUDA 12.8.

| Metric | Baseline | Adapted |
|---|---:|---:|
| Detection recall (dev-selected thresholds) | 33.7% (250/742) | 58.9% (437/742) |
| Detection precision (dev-selected thresholds) | 61.9% (250/404) | 64.5% (437/678) |
| Detection AP50 | 36.1% | 57.0% |
| Detection recall (fixed 0.4) | 21.3% (158/742) | 58.9% (437/742) |
| Detection precision (fixed 0.4) | 84.0% | 64.5% |
| Relevant-light detection recall | 56.1% (55/98) | 77.6% (76/98) |
| Color accuracy on true crops | 56.9% (165/290) | 82.8% (240/290) |
| Relevant light detected AND correct color | 29.5% (26/88) | 65.9% (58/88) |
| Matched red/yellow classified green (argmax) | 0 | 15 |

**Decision: do not promote.** More signals were detected and recognized, but 15 matched red/yellow boxes were classified as green versus zero in the baseline. This is crop-level argmax confusion, not a lane-level wrong-green count; neither temporal association nor end-to-end lane-specific decisions were evaluated in this pilot. The next research experiment must freeze a development-only calibration and evaluate on another unseen image-level test subset, including false-green rates, coverage, and historical-domain regressions. No threshold tuning on these test results.

Source: VZC Traffic Light Dataset, CC BY-NC 4.0, https://huggingface.co/datasets/vzc-research-chapter/vzc-traffic-light-dataset (pinned revision 083bc5d626a2fe660171ba8a84c848222a661f02); do not redistribute gated image data. No dataset images, raw labels, credentials, or model checkpoints are included in this report archive.

## Reproduction

Run from the compatible checkout used by PR #11 (commit `7983347aa0d1c3a4dec07c1eae07a3f6c9eb552e`). Install the model dependencies and use an available CUDA GPU. Supply the authorized data root containing the original train/test annotation JSONs and the three image folders with deterministic download manifests. Paths must be absolute.

```sh
PYTHONPATH=src:. python training/vzc_offline_pilot.py \
  --root /absolute/private/vzc-data \
  --weights /absolute/trusted/training/artifacts \
  --out /absolute/private/results --steps 600
```

The result JSON is `benchmarks/results/vzc_training_pilot.json`. The private checkpoints are not distributed.
