# Lane association annotation reassessment — 2026-12-28

Offline research only. No road-use or safety validation.

## What is already available

The previous OpenLane-V2 subset A development pack is recovered from the
project's v0.1.0-artifacts release. It has 4,604 images; 364 LEFT images from
19 location clusters and 168 RIGHT images from 8 clusters. The earlier strict
topology audit corrected 853 unsupported STRAIGHT labels to UNKNOWN. A larger
ConvNeXt backbone and corrected-label training did not establish reliable
held-out turn recall. Additional labels on the same intersection do not create
additional independent intersections.

A new convenience sample comprised 20 development frames, five per historic
movement class, selecting distinct location clusters within each class and
excluding frozen validation and historical held-out rows. A single
AI-assisted visual review of the ten LEFT/RIGHT examples found one clearly
readable corresponding ego-lane arrow (LEFT); the other nine had no equally
clear arrow evidence. This is a qualitative screening result, not a
human-verified annotation or a representative recall estimate. No ground-truth
lane-to-signal relations were changed, and no images were uploaded to a
labeling provider.

## Reproduce cached association baseline and one candidate

The original scorer is HGB; the data are saved association records (including
detector/classifier outputs and topology-derived lane geometry), NOT a new
camera-only model run. A candidate used inverse-square-root log-frequency
weights in addition to the original mixed-color weighting, holding the
feature set and operating thresholds fixed. It was fitted on 48,344 pairs
generated from 65 training logs. The untouched-for-this-run development
validation chose whether to run historical regression; the previously
inspected historical held-out set is not an independent new benchmark.

| Split & metric | Original HGB | Log-balanced HGB |
| --- | ---: | ---: |
| Development correct / total | 256/289 (88.58%) | 257/289 (88.93%) |
| Historical correct / total | 242/272 (88.97%) | 243/272 (89.34%) |
| Historical coverage | 246/272 (90.44%) | 248/272 (91.18%) |
| Historical accuracy among answers | 242/246 (98.37%) | 243/248 (97.98%) |
| Historical wrong-lane GREEN | 3 | 3 |

The original pickle was made using scikit-learn 1.10.0; this rerun used 1.8.0
and emitted compatibility warnings, but reproduced the historical published
aggregate counts. No new images or labels were used in training. No GPU spend.
The small coverage gain and lower conditional accuracy do not justify
promoting the candidate. The three wrong-green events remain.

Run from the repository with existing trusted release artifacts extracted:

```sh
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python benchmarks/run_association_log_balance.py \
  --records /path/to/p4/association_records.pkl \
  --artifacts /path/to/training/artifacts/association \
  --out /tmp/log_balance_result.json
```

Use only trusted artifacts; pickle deserialization can execute code.

## Annotation workflow before any new training

Use locally hosted [CVAT](https://docs.cvat.ai/docs/administration/community/basics/installation/)
or an authorized private [Roboflow](https://docs.roboflow.com/datasets) project
only if dataset terms allow that processing. The source datasets are
noncommercial; do not send them to hosted auto-label or public projects
without verifying permissions and settings. Neither service was used for
this run; no authenticated annotation integration or local CVAT server was
available.

For human review of research footage, preserve original source IDs, dates,
intersection/log groups and existing split membership. Separate visible lane
marking directions, signal heads and attributes, and verified relation labels.
Record a relation only when reliable independent evidence links a specific
lane or permitted movement to a specific signal; otherwise mark UNKNOWN.
A color, horizontal position, vehicle direction or model prediction is not
ground truth. Use the same review standards for red/green disagreement,
shared lanes, poor visibility and conflicting signal indications.

Prioritize new training-only intersection locations, especially in US
turn-lane clips, and freeze entirely separate test locations before review
results are used for model selection. OpenLane-V2 subset B's Boston portion
is a candidate; its availability, permissions and relevant counts remain to
be verified. Evaluate independent location counts, conditional accuracy,
coverage, wrong-lane green predictions and turn-specific recall. Keep
all work offline. Never deploy a chime on the basis of these metrics.
