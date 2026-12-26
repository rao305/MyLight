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
