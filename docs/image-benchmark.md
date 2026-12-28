# MyLight VZC-TLD actual-image research evaluation

Offline still-image evaluation only: no chime, vehicle control or road-use
validation. VZC relevance labels do not provide ego-lane turn direction.
Source: [VZC-TLD](https://huggingface.co/datasets/vzc-research-chapter/vzc-traffic-light-dataset),
CC BY-NC 4.0; Trinci et al., DOI [10.1109/TITS.2025.3626165](https://doi.org/10.1109/TITS.2025.3626165).
Authorized images and labels were kept private; none included here.

The 100-image deterministic development subset is disjoint from VZC relevance
model training; it overlaps the development split previously used for
calibration. The 100-image official-test subset was selected by filename hash
before image inference. It was not used to choose detector or association
thresholds. Geographic independence cannot be audited from supplied metadata.

Original: released FP32 detector + classifier, no lane geometry or movement
input, existing HGB. Candidate: same detector with scale 1.5 and post-merge
threshold 0.25 (decode at 0.05), same classifier, VZC HGB; thresholds selected
on dev only (min=.1, select=.3, green=.3). Both used the same 100 test images.
Original test reference ran once after the config was frozen.

## Official-test images (100 of 598)

| Metric | Original | Calibrated candidate |
|---|---:|---:|
| All traffic-light detection recall | 217/850 (25.53%) | 367/850 (43.18%) |
| All traffic-light detection precision | 217/247 (87.85%) | 367/489 (75.05%) |
| Relevant-light detection recall | 54/98 (55.10%) | 68/98 (69.39%) |
| Full relevant-light selection recall | 34/98 (34.69%) | 38/98 (38.78%) |
| Full signal-state correct / scoreable | 46/85 (54.12%) | 43/85 (50.59%) |
| Wrong-lane green events | 1 | 1 |
| Color accuracy on matched known lights | 105/144 (72.92%) | 133/193 (68.91%) |

Pair metrics conditioned on existing detections are not full relevance recall.
The original detector's reported precision/recall use final score >=.4; its
pipeline includes any down-weighted tile candidates remaining after decoding.
The candidate filters merged scores >=.25. Both model configurations were
kept unchanged on test. Exact box matching uses one-to-one IoU >=0.5.

Even given labeled boxes, the classifier scored only 220/324 known colors
(67.9%) on these images; the original detector missed most lights. The
candidate finds more correct heads and more unrelated detections, and the
additional low-confidence/misclassified candidates undermine query-level
state accuracy. Do not promote it. The prior 92.1% result was from supplied
boxes and colors, NOT actual camera inference.

Next action: adapt detector and classifier to VZC train images, evaluate on
development only before selecting, and reserve a genuinely new official-test
image subset (the remaining 498 not yet run) or an independent corpus. Include
the prior domains as a regression check and quantify association precision,
recall, coverage, wrong-green events, and latency without operating a car.
No paid GPU used for this experiment.
