# MyLight: VZC-TLD relevance experiment

**Outcome:** positive controlled new-domain association experiment; not a
validated camera-only lane-specific signal chime or a replacement model.

## Source and method

VZC-TLD, by Trinci et al., [paper](https://doi.org/10.1109/TITS.2025.3626165),
[dataset](https://huggingface.co/datasets/vzc-research-chapter/vzc-traffic-light-dataset).
CC BY-NC 4.0. The authorized original COCO JSON files supplied 2,390 train
images (20,462 annotations) and 598 official test images (5,035 annotations);
train and test filenames are disjoint. The actual total is 25,497 annotation
records, distinct from the dataset card's 25,624 stated count. The supplied image
metadata does not include intersection IDs, so we cannot independently verify
that our deterministic image-hash development split is location-disjoint.

A small HGB relevance model was fitted on 1,878 official training images
(16,047 lights, 1,851 relevant). The remaining 512 train images (4,415 lights)
were reserved for development. No official test labels entered training or
threshold selection. Bounding boxes and colors were supplied from dataset
annotations, with no lane geometry, movement, images, or detector inference.
This measures relevance given known signal observations.

The initial fixed-threshold model raised development pair AP from 0.4291 to
0.6688 but raised wrong-green events from 5 to 6. A follow-on threshold search
using development only required no increase in wrong-green events, no loss in
coverage, relevance precision or relevance recall, and improved pair AP.
The selected thresholds were min_score=0.1, select=0.4, green_min_score=0.1.

## Official test result

| Metric | Original HGB | VZC-trained HGB |
| --- | ---: | ---: |
| Relevance average precision | 44.78% | 67.39% |
| Relevance precision | 361/908 (39.76%) | 371/595 (62.35%) |
| Relevance recall | 361/593 (60.88%) | 371/593 (62.56%) |
| Signal-state coverage | 410/507 (80.87%) | 478/507 (94.28%) |
| Correct signal-state answers | 400/507 (78.90%) | 467/507 (92.11%) |
| Accuracy among answered | 400/410 (97.56%) | 467/478 (97.70%) |
| Wrong-lane green events | 7 | 6 |

91 of 598 frames lack a single known agreed relevant color and are not
eligible for the query-color metric. All labeled lights are included in
pair relevance metrics. The generic any-green baseline made 45 wrong greens
on these scoreable queries, but the baseline doesn't abstain in this setting.
Wrong-lane green counts are not proof of safety.

## Regression

On the original OpenLane-V2 historical held-out cached detector/classifier
inputs, removing lane/movement information for both methods, the original
model had 89.87% pair recall vs 41.25% from the VZC candidate. The candidate's
query accuracy over all 272 scoreable records increased 89.34% to 93.75% and
wrong-green events fell from 3 to 0. The pair recall loss makes promotion
unjustified. A domain-balanced training follow-on with one common threshold
failed all joint development gates; no candidate mixed model was evaluated
on the historical tests. No more test tuning.

The alternative public BDD100K relevance annotation audit is also included:
exact globally reconstructed annotation IDs matched 537/537 validation
lights in 200 frames. Using annotated boxes/colors with no lane geometry,
the original HGB selected 119/162 relevant lights (73.46% recall) with zero
wrong green on 91 scoreable scenes, versus three for any-green. This is a
limited corroborating slice, not a road-use validation. The BDD training
annotation sources differ and were not accepted for training.

## Reproduction

Copy the benchmark scripts into an authorized checkout of MyLight compatible
with PR #11. Use original VZC JSON files downloaded under the dataset terms;
do not publish the raw dataset. Extract the original trusted MyLight
training-artifacts release for the baseline HGB. Example:

```sh
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python benchmarks/run_vzc_calibrated.py \
 --train /path/to/train_v1.json --test /path/to/test_v1.json \
 --artifacts /path/to/training/artifacts/association \
 --out /tmp/vzc_calibrated.json
```

Original checkpoint was serialized with sklearn 1.10.0; runs on 1.8.0 warned
about the version mismatch. Original aggregate results were previously
reproduced. The research checkpoint was retained privately and is not distributed in this repository. Load only trusted artifacts and use the same library version. The candidate is based on VZC-TLD and inherits its attribution and use constraints.
No new GPU spending. The dataset contains relevance annotations, not verified
ego-lane turn-direction classes. Independent image inference and a fresh
intersection-disjoint evaluation are required before considering a replacement.
The prototype must remain offline.
