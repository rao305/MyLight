# Turn-lane data feasibility, December 25, 2026

This is an offline research investigation. None of the newly screened frames
was used to train, calibrate or independently evaluate MyLight.

## Matched capacity experiment

The A40 comparison used 4,604 frames, the same five grouped folds, 432 × 576
inputs, pretrained ConvNeXt backbones, 300 optimization steps/fold, batch size
16, and learning rate 1e-4. Raw argmax accuracy changed from 52.52% (Tiny) to
56.93% (Small). With each configuration's development-optimized calibration
and temporal window, LEFT recall changed from 13.74% to 19.78% and RIGHT from
16.07% to 11.31%. The corresponding precision was 16.23% to 24.41% and 27.84%
to 37.25%. These are out-of-fold development results, **not** an independent
held-out improvement. The larger model did not solve the turn-lane problem.

See [raw summary](../benchmarks/results/ego_lane_convnext_capacity_cv.json).
The original corpus has only 19 LEFT and 8 RIGHT location clusters in the
4,604-frame pack; 700-segment source metadata had no eligible unused dedicated
turn segments after excluding evaluation and nearby locations.

## New corpus feasibility

BDD100K permits educational and research use under its
[dataset license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst).
The [original dataset](https://bdd-data.berkeley.edu/) includes image labels,
boxes and scene/time/weather attributes, not verified ego-to-signal relations.
A pinned public [mirror](https://huggingface.co/datasets/dgural/bdd100k) supplied
10,000 image records. Filtering city streets with at least two non-occluded,
non-truncated light annotations, a readable color annotation and at least one
head ≥10 pixels wide yielded 3,429 candidates (1,522 daytime, 1,659 night,
248 dawn/dusk). Mixed red/green annotations are only a sampling signal, not
proof that competing lights govern nearby lanes.

All 48 selected images were downloaded and visually screened. Five warrant
further review, including one probable right-turn lane and one visible forward
arrow. The others lacked clear dedicated ego-turn evidence in this preliminary
screen. Neither multiple lights nor nearby arrow signs establish ego-lane
ownership. No verified movement, location cluster or split was assigned.
No images or model weights from this source are included in the repository.
Retain the dataset's license notices when acquiring or distributing data.

Reproduce the selection from the mirror's pinned samples.json:

```sh
python training/select_bdd_intersections.py samples.json --out candidates.json
python training/audit_intersection_pilot.py data/manifests/bdd100k_intersection_pilot.json
```

The [manifest](../data/manifests/bdd100k_intersection_pilot.json) includes
image IDs, content hashes and preliminary review notes. The audit rejects
duplicates, unverified split membership and a location appearing in multiple
splits. Its training-ready gate requires 100 verified training locations and
30 separate test locations for each dedicated turn; those are collection
targets, not achieved counts or a road-safety certification.

## Next source

OpenLane-V2 subset B provides separately annotated lane-to-traffic-element
topology on nuScenes scenes from Boston and Singapore. Boston is the more
directly relevant US domain. Its annotation download alone is ~7.7 GB and
requires appropriate nuScenes dataset terms. Start by checking an authorized
sample and location metadata, then audit dedicated turn counts before
downloading images or renting a GPU. Keep source and location provenance,
validate lane movement visually, and hold out entire intersections before
training. Do not substitute camera orientation, vehicle motion, or red/green
coincidence for governing-lane labels. 

## Detection-only external-domain check

The existing released FP32 ONNX detectors ran on all 48 frozen BDD frames
using the original thresholds, IoU ≥ 0.5, four CPU threads and all labeled
traffic-light boxes (including occluded boxes). Full-frame recall was 59/269
(21.9%) at 62.1% precision; tiled recall was 62/269 (23.0%) at 68.9% precision.
The source annotation conventions may differ from the original detector
training set. This small deliberately difficult sample is a domain-shift
diagnostic, not a broad BDD100K score. It confirms that improving only the
ego-lane classifier would leave severe detection misses in new settings.
See [results](../benchmarks/results/bdd100k_detection_pilot.json) and
[runner](../benchmarks/run_bdd_pilot_detection.py). Do not tune on these rows.

## Detector adaptation, first split-aware experiment

A second source, [BDD100K-enriched](https://huggingface.co/datasets/lance-format/BDD100K-enriched),
offers original train/validation split fields and pixel-space traffic-light
boxes. We sampled 1,200 official training frames (600 daytime and 600 night),
200 separate development frames, and 200 evaluation frames from the original
validation partition, avoiding duplicate image IDs/hashes and common ID
prefixes between the splits. Prefix separation is **not** geographic
independence. The data is noncommercial research-only and no images are
included in the repository.

Using the released MobileNetV3-Large FPN detector weights, we fine-tuned for
1,000 steps with 512-pixel crops, batch 12, learning rate 2e-4, RTX A5000.
The fixed 0.4 threshold comparison on 836 annotated boxes yielded:

| Metric | Original | Adapted |
| --- | ---: | ---: |
| Overall recall | 137/836 (16.39%) | 398/836 (47.61%) |
| Night recall | 23/416 (5.53%) | 180/416 (43.27%) |
| Overall precision | 59.31% | 63.38% |
| AP50 | 20.81% | 48.40% |

Each model's separately development-selected precision-aware threshold yielded
6.82% to 40.55% recall, with precision 87.69% to 69.33%. The matched 0.4
threshold is the clearer comparison because both recall and precision improved.
These are detector-only pilot results, not a complete intersection system.
The original-domain regression check and full geographic validation remain
outstanding. See [raw results](../benchmarks/results/bdd100k_adaptation_stage1.json)
and [dataset audit](../benchmarks/results/bdd100k_adaptation_data_audit.json).

A regression check on evenly spaced frames from the previously used LISA
dayClip8 and nightClip5 test sequences caught severe forgetting. At 0.4, 200
frames (384 boxes), the original model was 88.0% recall / 77.2% precision
versus the first adapted model's 62.8% recall / 41.8% precision. Night recall
fell from 89.4% to 45.2%. These clips are not fresh held-out locations and
were not used to adapt the model. The BDD-only checkpoint is therefore
**not a replacement** for the original detector. See
[LISA regression](../benchmarks/results/lisa_adaptation_stage1_regression.json).

The next detector experiment continued training from the first checkpoint
on 4,000 official BDD training images, with 300 new development frames and
300 new validation-partition evaluation frames (excluding the earlier pilot
and inspected validation IDs/prefixes). On 1,290 boxes at fixed 0.4:

| Metric | Stage 1 checkpoint | Stage 2 checkpoint |
| --- | ---: | ---: |
| Recall | 639/1290 (49.53%) | 766/1290 (59.38%) |
| Night recall | 329/672 (48.96%) | 420/672 (62.50%) |
| Precision | 67.91% | 68.21% |
| AP50 | 52.38% | 57.93% |

Both development-selected thresholds were 0.45; recall 41.86% to 51.40%
and precision 74.18% to 75.34%. See
[raw stage-two metrics](../benchmarks/results/bdd100k_adaptation_stage2.json).
The stronger BDD-only result remains a domain-adaptation research checkpoint,
not the default model. A mixed-domain run was queued to address forgetting.

## Ego-lane label audit

Every released development frame matched an original OpenLane-V2 annotation
(4,604/4,604), and legacy reconstruction matched every historic label.
853 STRAIGHT labels across 76 location clusters had no intersection connector
evidence; strict label reconstruction now treats them as UNKNOWN.
The revised class supports are 364 LEFT, 168 RIGHT, 1,549 STRAIGHT, 2,523 UNKNOWN.
This diagnoses label quality, not proven new model performance.
See [audit](../benchmarks/results/ego_lane_strict_label_audit.json).
