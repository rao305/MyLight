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

## Mixed-domain detector: recovery of original-domain recall

The first BDD-only adaptation improved detection on BDD100K but lost 44 points
of night recall on historical LISA evaluation clips. The follow-up started from
the **original** checkpoint and sampled equal weights per domain and day/night
group (4,000 BDD train images and 1,801 LISA train images). The training run
used 4,000 steps; selection used only 300 BDD and 200 LISA development images,
with the best mean domain AP50 checkpoint at step 2,000. The evaluation uses
300 fresh BDD official-validation frames and 200 historical LISA test frames.
The BDD IDs/groups exclude previous pilot, development and evaluation groups;
this is not a verified geographic holdout. LISA is a two-clip regression check,
not a new independent test.

At the same 0.40 detection threshold and 0.50 IoU:

| Metric | Original | Mixed |
| --- | ---: | ---: |
| BDD recall | 194/1195 (16.2%) | 586/1195 (49.0%) |
| BDD precision | 57.7% | 62.0% |
| BDD AP50 | 0.1983 | 0.4820 |
| BDD daytime recall | 27.5% | 52.5% |
| BDD daytime precision | 78.9% | 65.2% |
| BDD nighttime recall | 4.9% | 45.5% |
| BDD nighttime precision | 22.8% | 58.7% |
| LISA recall | 337/384 (87.8%) | 337/384 (87.8%) |
| LISA precision | 76.9% | 82.4% |
| LISA AP50 | 0.8365 | 0.8405 |
| LISA nighttime recall | 89.4% | 89.9% |
| LISA nighttime precision | 72.4% | 81.6% |
| Pooled recall (micro, descriptive) | 531/1579 (33.6%) | 923/1579 (58.5%) |

Both development-selected thresholds were 0.45. At that threshold BDD recall
was 12.6% vs 39.7%, precision 61.0% vs 68.9%; LISA recall 87.2% vs 85.4%,
precision 81.5% vs 85.6%. Equal-weight mean domain development AP50 improved
from 0.4657 to 0.63265. These are detector-only metrics, not movement or signal
association accuracy. The new BDD evaluation includes different frames from
the first two experiments, so their recall numbers cannot be directly ranked.
The mixed model is an offline candidate, not an on-road replacement. BDD
daytime precision falls and BDD recall remains too low for driving reliance.

[Complete benchmark results](../benchmarks/results/mixed_domain_detector.json).

### Offline candidate export

The selected mixed checkpoint exported successfully to a static FP32 ONNX
graph (4 tiles, 736×832 pixels). A 32-frame recorded sample, with LEFT specified
manually, completed with both the original and candidate detector in the
existing pipeline. Original: 27 GREEN observations and 5 abstentions;
candidate: 31 GREEN observations and 1 abstention. Both had `go=false` on
every frame. The sample is a functional smoke test; no independently verified
frame-level governing-signal ground truth is available, so fewer abstentions
do not establish a more accurate or safer result. The CPU timings are
descriptive, not a controlled speed comparison. No Raspberry Pi test or
automatic lane promotion has been performed.

[Replay smoke report](../benchmarks/results/mixed_detector_replay_smoke.json).
The experimental detector is kept separate from the original artifact path.

## Stronger pretrained detector reference

Tested RF-DETR Large (rfdetr 1.8.3, published COCO weights) in full-frame and
640-pixel overlapping tile inference on the exact previous 500 development
frames. Neither mode met the development precision floor (65% on both BDD
and LISA). The full-frame variant had the better equal-domain mean F1.

On the previously evaluated 500-frame diagnostic set, at RF-DETR's
development-selected threshold of 0.30, BDD recall was 45.6% at 54.3%
precision; historical LISA recall was 49.2% at 49.5% precision. At a fixed
0.40 threshold, RF-DETR BDD recall was 35.1%, precision 65.4%; mixed MyLight
49.0%, precision 62.0%. RF-DETR's AP50 was 0.4249 on BDD and 0.4753 on LISA
versus mixed MyLight's 0.4820 and 0.8405. This does not establish an
advantage for the larger pretrained model.

Of RF-DETR's 650 missed BDD boxes at its selected threshold, 321 had a
nearby but poorly localized post-NMS prediction, 309 had a matching
candidate below the score threshold and 20 had no nearby candidate.
This diagnosis concerns the larger model's observed predictions; it does
not by itself prove the smaller detector has exactly the same error mix.
The model loading log warned about one missing keypoint mask and
query-layout metadata; treat this as an exploratory pretrained reference,
not an official RF-DETR performance claim.

The next mixed-model experiment starts from the previously selected mixed
checkpoint, increases official BDD training sample target to 6,000 frames,
keeps LISA train sequences and domain/time weights, uses 6,000 optimization
steps and BDD crop magnifications 0.85–1.8, versus previous 0.7–1.5, with
learning rate 8e-5. Development/evaluation exclude prior inspected BDD
IDs and prefixes, including the 48-frame pilot; LISA remains a historical
sequence regression check. This bundles training-data scale and crop-scale
changes, so the experiment can assess the combined recipe but not
attribute any improvement to zoom alone. The new evaluation does not
establish geographic independence.

[RF-DETR raw diagnostic](../benchmarks/results/rfdetr_large_diagnostic.json).

A second independent pretrained reference, torchvision Faster R-CNN
ResNet-50 FPN V2 (COCO weights), selected 640-pixel tiles and score threshold
0.60 on the same development frames. Neither full nor tiled mode met the
dual-domain precision floor. Diagnostic BDD recall was 44.3%, precision
58.7%, AP50 0.4223; LISA recall 58.9%, precision 45.9%, AP50 0.5080.
Of 666 missed BDD boxes, 334 were poorly localized, 236 had a suitable
candidate below threshold, and 96 had no nearby candidate. At fixed
threshold 0.40, BDD recall was 49.6%, but precision fell to 49.5%; the
mixed MyLight checkpoint had 49.0% recall at 62.0% precision. Both generic
COCO models show a domain-specific localization/confidence problem and
neither is an appropriate replacement. The point of the comparison is
diagnosis, not a claim of outperforming either architecture after task-specific
fine-tuning.

[Full Faster R-CNN diagnostic](../benchmarks/results/fasterrcnn_diagnostic.json).

## Qwen visual-evidence audit

Qwen3.5-9B (pinned revision c202236235762e1c871ad0ccb60c8ee5ba337b9a) was
asked to report only explicit ego-lane arrow/sign evidence. The sample
contains one middle frame per class/location from the corrected development
manifest, 47 frames total. It is not an independent test, and topology labels
and visually explicit labels are not interchangeable.

| Corrected topology label | Sample | VLM matching | VLM UNKNOWN | Other prediction |
| --- | ---: | ---: | ---: | ---: |
| LEFT | 19 | 3 | 9 | 7 STRAIGHT |
| RIGHT | 8 | 1 | 3 | 4 STRAIGHT |
| STRAIGHT | 10 | 1 | 8 | 1 LEFT |
| UNKNOWN | 10 | 10 | 10 | 0 |

Only four of 27 turn-labeled locations yielded matching *model-reported*
explicit markings. Twelve had no model-reported evidence and eleven had a
different reported marking. The model can be wrong; this is evidence of a
possible task/label mismatch, not a measured human label error or reliable
VLM ground truth. Review original frames and visible evidence manually.

The next data pass screens 300 BDD official-training frames, one per
image-ID prefix (240 daytime / 60 nighttime where available), for explicit
ego-lane turn markings. The result is a review queue, not a label set.
The queue cannot be used for training until evidence and real location
independence are established. Shared/ambiguous lanes remain unknown.

[Raw Qwen audit](../benchmarks/results/qwen_lane_visual_audit.json).

### Stage four: targeted crop and mixed-data warm start

The new run used 6,000 official BDD training images and 1,801 LISA training
images, 300 new BDD development and 300 new BDD evaluation images, plus the
historical LISA sequence regression set. 1,648 prior BDD inspected IDs and
their prefixes were excluded from evaluation. The 3,000-step checkpoint
won on mean-domain development AP50 (0.6562, previous mixed checkpoint
0.65425; 6,000-step checkpoint 0.64675).

At fixed confidence 0.40, IoU 0.50:

| Metric | Previous mixed | Stage four |
| --- | ---: | ---: |
| BDD recall | 647/1324 (48.9%) | 688/1324 (52.0%) |
| BDD precision | 62.9% | 63.9% |
| BDD night recall | 47.7% | 50.8% |
| BDD day recall | 50.1% | 53.1% |
| BDD AP50 | 0.4942 | 0.5105 |
| LISA recall | 337/384 (87.8%) | 343/384 (89.3%) |
| LISA precision | 82.4% | 82.1% |
| LISA night recall | 89.9% | 91.5% |
| LISA AP50 | 0.8405 | 0.8588 |

The development-selected operating points were 0.45 (previous) and 0.40
(candidate); BDD recall 40.3% to 52.0% and precision 70.8% to 63.9% on the
new evaluation. In particular, the candidate did not sustain the 65% BDD
precision floor on that evaluation, so a more aggressive threshold is not
unconditionally better. The paired fixed-threshold gains are modest and
the new BDD recall remains far below the project's high-recall ambition.
No model is promoted as a driving-relevant system.

[Full stage-four report](../benchmarks/results/mixed_detector_stage4.json).

The stage-four checkpoint exported to static FP32 ONNX and completed the same
32-frame manual-LEFT offline replay: 24 GREEN observations and 8 abstentions,
`go=false` on all 32. The prior mixed candidate had 31 GREEN and 1 abstention
on that sample. Without verified frame-level governing-signal truth this
change cannot be called an improvement in association quality. The detector
candidate remains isolated from the default artifacts. All 148 tests and
the repository lint check passed.

[Functional stage-four replay](../benchmarks/results/stage4_replay_smoke.json).

### BDD explicit-marking search

The training-only 300-frame screen produced 202 UNKNOWN, 48 STRAIGHT, 3
LEFT, 1 RIGHT, and 46 formatting failures. Every formatting failure started
with an unambiguous literal UNKNOWN, so no additional turn proposals were
recovered. Review of all four proposed dedicated turns found one clear
ego-lane left-arrow match, one arrow in an adjacent lane, one wrong-direction
arrow, and one partially obscured/ambiguous assignment. These observations are
not independent verified training labels; no location was established, and
all verified-movement fields remain null. The result confirms that blindly
pseudo-labeling random BDD images would introduce noise and scarcely increase
turn coverage.

[Screen summary](../benchmarks/results/bdd_lane_visual_screen.json).

## Explicit road-marking recognition feasibility

[CeyMo, the WACV 2022 road-marking dataset](https://github.com/oshadajay/CeyMo)
was downloaded from its original publisher. It supplies bounding-box
annotations for explicit road markings in Sri Lanka, not USA ego-lane
movement labels. The original test archive is retained intact. Five numeric
filename groups overlap the original train/test archives, so those groups
were removed from training. The remaining original training archive was
divided into development and training by numeric filename stem (seed 305).
No exact image hash overlaps between the resulting splits were found.
There is no independently verified geographic location mapping.

The experiment classifies known annotation crops (small context margin,
160×160 RGB); it does not find the arrow in a full frame, match it to the
ego lane, or infer permitted movement without explicit evidence.

| Test metric | HOG + linear SVM | Frozen ResNet50 + ridge |
| --- | ---: | ---: |
| Overall accuracy (1,218 annotated crops) | 95.6% | 89.0% |
| Macro F1 (6 classes) | 84.9% | 63.3% |
| Left-only recall (44 crops) | 81.8% | 22.7% |
| Right-only recall (92 crops) | 96.7% | 81.5% |
| Straight arrow recall (352 crops) | 95.7% | 88.1% |
| Straight-left recall (61 crops) | 83.6% | 73.8% |
| Straight-right recall (22 crops) | 31.8% | 18.2% |

The simple shape features were more suitable on this task than generic
ImageNet embeddings. The validation split had just three straight-right
crops, and the held-out combined-right recall is poor. A larger frozen
ResNet50 + SVM run was stopped before completion; no result is claimed.

HOG crop classification is a promising separate offline component, but not
a solution to lane ownership or arbitrary camera frames. The remaining
research gates are full-frame marking localization, rejection of backgrounds
and occlusions, matching to the correct lane, and a newly labeled,
location-disjoint US dataset. Do not integrate this into an on-road alert.

[Raw crop benchmark](../benchmarks/results/ceymo_arrow_crop.json).
