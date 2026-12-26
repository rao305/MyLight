# Recall investigation and next experiment

This is a research plan and diagnosis, not a new trained-model result. Original
metrics and old split manifests remain unchanged.

## Evidence from the current results

| Task | Evidence | Interpretation |
| --- | --- | --- |
| Signal-head detection | 1430/2071 recall (69.0%); under-16px width 345/574 (60.1%) | Tiny heads and dense scenes are important failure slices. |
| Detector validation threshold | At 0.40: P 71.7%, R 62.8%; at 0.15: P 38.5%, R 77.0% | Lowering the threshold alone buys recall by accepting many false positives. |
| Ego lane RF | LEFT 24/70; RIGHT 0/25 on separate expanded slice | Sparse independent turn-lane locations. |
| Ego lane ConvNeXt-Tiny | LEFT 9/70; RIGHT 3/25; expanded LEFT 0/31 | Larger CNN did not reliably generalize. |
| CNN calibration | CV ECE 0.029; held-out ECE 0.168 | Confidence did not generalize. |
| Association | 3/18 wrong-lane-green conflicts; all conflicts at one intersection; rule revised after held-out inspection | Prior comparison is exploratory, not an independent safety validation. |

Source: [technical report](report.md), committed Phase 2 and ego-lane JSON.
The missing-arrow error is distinct from the automatic ego-lane error. Improve
both and then evaluate the complete pipeline.

## Audit before the next GPU run

- Count independent intersections and location clusters per class (not only
  frames). The old pool has 32 LEFT segments and 10 RIGHT segments.
- Check topology labels against visual evidence, including a random sample and
  difficult cases. The existing label builder defaults to STRAIGHT when it
  finds no intersection connector; the absence of a connector is not proof of
  straight-only movement. Review those rows before relabeling or rebuilding a
  new dataset version. Do not silently alter historic benchmark ground truth.
- The old pack preparer could reuse positional JPEG filenames after rows changed.
  Rebuild from original files; do not trust an existing resized image cache
  when changing input resolution or adding segments.
- Use the new detector diagnostic to distinguish missing nearby candidates,
  low-scoring matched shapes, imprecise localization, and matching contention.
  It works on post-NMS proposals, not pre-NMS logits. Do not interpret it as a
  complete causal attribution.
- Keep genuinely unknown movement separate from known shared lanes in annotation
  review. Record missing evidence as unknown, not a guessed ground truth.

## Data expansion

Build a fresh, license-reviewed US intersection corpus. Candidate: BDD100K images
and lane annotations, with human-reviewed movement labels (the lane labels do
not provide this task's permitted-movement ground truth). Use independent
intersection/session groups, with both real daytime and night samples. Target at
least 100 independent training locations each for LEFT and RIGHT and a separate
test corpus covering 30 distinct locations per class where feasible. These are
collection targets, not available data or promised accuracy.

Both Waymo and DriveU have additional terms; Waymo explicitly prohibits use of
its data or derived models in vehicle operation, and DriveU requires registration
and restricts third-party disclosure. Any permitted work with those datasets must
remain research-only and comply with the terms. Do not upload restricted images
to a third-party GPU service without establishing permission. The Pi project
remains stationary-bench and offline-replay only.

Freeze the new test set before choosing models or thresholds. Leave the existing
held-out and expanded evaluation snapshots reproducible, but treat them as
exploratory because prior results have been inspected. Include conflict clips
from many different intersections and separately score automatically inferred
movement vs manually provided movement.

## Controlled model comparison

1. Reproduce the existing RF and ConvNeXt-Tiny on an audited original pack,
   including raw argmax and abstention-aware per-class recall.
2. Compare ConvNeXt-Tiny at 288x384 and 432x576 on identical train/CV rows.
3. Compare ConvNeXt-Small at matched resolution as a higher-capacity research
   reference. It is not an edge default. If it does not improve metrics, do not
   spend further GPU time on scaling.
4. Repeat with the expanded data on the same fixed split strategy. Compare
   balanced sampling and loss weights independently and record per-location
   performance. Measure whether high recall comes at an unacceptable precision
   or ambiguity-abstention cost.
5. Evaluate end-to-end on the new untouched test set with detector recall by
   size/day/night, classification errors, association failures, coverage and
   latency. If the larger model improves, explore distillation into the small
   CPU model and compare it to the original student.

Example commands (only once original data is available in the described layout):

```bash
python training/prepare_ego_lane_cnn.py --data-root /workspace/mylight-data   --new-segments 90 --size 432 576 --out /workspace/mylight-data/ego_lane_cnn_432
python training/train_ego_lane_cnn.py --pack /workspace/mylight-data/ego_lane_cnn_432   --out training/artifacts/ego_lane/cnt432 --backbone convnext_tiny --mode cv --bs 16
python training/train_ego_lane_cnn.py --pack /workspace/mylight-data/ego_lane_cnn_432   --out training/artifacts/ego_lane/cns432 --backbone convnext_small --mode cv --bs 8
python training/calibrate_ego_lane_cnn.py   training/artifacts/ego_lane/cnt432 training/artifacts/ego_lane/cns432
```

The pack preparer currently consumes prerequisite metadata and image paths
from earlier runs. Those files are not in git; restore them from the original
authorized workspace and verify absolute image paths before running. Use only
trusted artifacts. GPU spend requires owner approval.

Evaluate candidate models at minimum precision/abstention constraints as well
as mean F1; never choose a threshold by the new test set. A target such as
75% per-class dedicated-turn recall is a research target, not a guarantee.
The existing 69% detector recall and 12–34% turn recall are not sufficient to
support real driving use.

## Corrected-label experiment (development CV)

The [label audit](../benchmarks/results/ego_lane_strict_label_audit.json)
changed 853 unsupported straight labels to UNKNOWN. Both models were evaluated
on the same 4,604 frames, corrected labels and five frozen location folds.
The new ConvNeXt-Small was trained on corrected labels; the previous model's
out-of-fold logits were rescored without retraining. Raw argmax results:

| Metric | Original, rescored | Corrected training |
|---|---:|---:|
| LEFT recall | 63/364 (17.3%) | 89/364 (24.5%) |
| LEFT precision | 19.4% | 18.5% |
| RIGHT recall | 27/168 (16.1%) | 21/168 (12.5%) |
| RIGHT precision | 14.3% | 11.2% |
| UNKNOWN recall | 45.7% | 49.9% |
| Overall accuracy | 44.5% | 45.8% |

The paired location bootstrap intervals for changes in LEFT and RIGHT recall
both include zero (LEFT: −1.5 to +15.2 percentage points; RIGHT: −18.6 to
+2.6 points). There are only 19 LEFT and 8 RIGHT locations. Correcting labels
is necessary for data integrity but does not establish a reliable turn
predictor. Do not promote this model or reuse development CV as a held-out
claim. Independent, human-verified turn-lane locations remain a prerequisite.

[Full paired metrics and confusion matrices](../benchmarks/results/ego_lane_strict_paired_cv.json).
