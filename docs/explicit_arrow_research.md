# Explicit road-arrow research

MyLight's earlier whole-image ego-lane model struggled with rare left and right
turns. This experiment separates three questions: can a model locate a painted
arrow, identify its direction, and distinguish it from an arrow in another
lane? The first two have labelled data; the third needs independent observed
lane geometry.

## Data and experiment

[CeyMo](https://github.com/oshadajay/CeyMo) provides road-marking annotations from
Sri Lanka. We use only the explicit arrow labels for the localization
experiment, and a separate six-class direction head (left, right, straight,
straight-left, straight-right, other). The held-out split is the original test
partition; five overlapping filename groups were excluded from training.
Validation groups are selected from the remaining training images with seed
305. Exact cross-split image duplicates are checked by hash. The split is
filename-group-disjoint, **not** proven geographically disjoint.

| Split | Images | Annotated arrows |
| --- | ---: | ---: |
| Train | 1,790 | 1,424 |
| Development | 296 | 261 |
| Held out | 788 | 571 |

The crop-level HOG/linear classifier achieved 95.6% accuracy on 1,218 labelled
crops (including other road markings). This is not whole-image recall. The
MobileNetV3-FPN localizer is evaluated on full images, at IoU ≥ 0.5.
Checkpoint selection uses development AP; detection and direction thresholds
are selected on development data only. The test set reports localization
precision, recall and AP separately from joint localization-and-direction
precision/recall. Direction errors are false positives and missed true classes.

The model outputs a road-marking observation, not driving intent. A conservative
experimental geometry module accepts human-labelled lane bounds for a saved
image. Missing bounds, adjacent or overlapping arrows, mixed directions,
insufficient scores and conflicting observations can cause abstention. Even a
correct marking does not establish which traffic signal governs a lane.

## Offline inspection

After training and exporting a separate ONNX localizer, run the image-only
inspector with the frozen training report and linear classifier artifact:

```sh
python benchmarks/replay_road_arrows.py --image saved-frame.jpg \
  --detector arrow-detector.onnx --classifier arrow_linear.npz \
  --report report.json --output inspection
```

The inspector writes an annotated JPEG and JSON. With no independently supplied
lane bounds, it reports unknown ownership. It has no audio, camera or vehicle
interface and never authorizes proceeding.

## Remaining independent evaluation

A US test collection must not be selected according to model predictions.
Collect or obtain appropriately licensed recorded footage from independent
intersections; partition by location and recording session before development.
Label each visible arrow's bounding polygon and direction, both observed lane
boundaries over its visible span, and whether the marking belongs to the
reference lane. Distinguish no visible arrow, ambiguous ownership, multiple
movements and unobservable geometry. Independently review disagreements.
Keep source, camera configuration, session and intersection provenance;
never use model proposals as verified labels.

Evaluate localization and direction separately, then ownership accuracy and
abstention/coverage on the untouched location groups. Report raw counts,
per-direction recall/precision, and performance on unmarked and adjacent-arrow
examples. Candidate source datasets must establish provenance and permitted use;
CeyMo alone does not validate US traffic geometry. A desktop or Pi replay is an
offline research demo, not a road-ready alert or substitute for driver attention.

## Frozen full-frame results

RTX A5000, 6,000 training steps, 1024 × 576 inference. Best development
checkpoint: step 6,000. The development-selected detection threshold is 0.35
and direction margin is 0.1; both development precision floors were met.
The original held-out 788 images contain 571 annotated arrows.

| Task | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Arrow localization | 88.8% | 95.8% (547/571) | 92.17% |
| Localization and correct direction | 81.87% | 83.01% (474/571) | 82.43% |

Localization AP50 is 96.42%. Joint direction results (IoU ≥ 0.5):

| Direction | Correct / labelled | Recall | Precision |
| --- | ---: | ---: | ---: |
| Left | 30/44 | 68.18% | 73.17% |
| Right | 84/92 | 91.30% | 75.00% |
| Straight | 306/352 | 86.93% | 83.61% |
| Straight-left | 47/61 | 77.05% | 92.16% |
| Straight-right | 7/22 | 31.82% | 77.78% |

The earlier crop classifier numbers do not represent the same task. In the
full-frame pipeline, left and combined-right arrows remain particularly weak.
These results validate research on painted markings in CeyMo, not automatic
reference lane or signal ownership in US traffic. See
[raw benchmark](../benchmarks/results/ceymo_full_frame_arrow.json) and
[data audit](../benchmarks/results/ceymo_full_frame_arrow_data_audit.json).

ONNX export passed the model checker and the offline image inspector correctly
reported four visible arrows on heldout-147.jpg (one left, two straight, one
right). No lane bounds were supplied, so ownership remained UNKNOWN.

A promising independent US source is Wu and Ranganathan's 2012
[California road marking dataset](https://www.ananth.in/RoadMarkingDetection.html),
described in their [paper](https://www.ananth.in/Everything_Else_files/Wu12ivs.pdf).
The source page returned HTTP 503 on both host variants at the time of this
experiment; access, exact annotation format, location grouping, and terms
remain unverified. It has not been included in these results.
