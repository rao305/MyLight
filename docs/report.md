# MyLight technical report

MyLight is an offline research prototype. It does not control a vehicle and its output
must not be used to decide whether to proceed through an intersection.

## Problem

A driver in a left-turn lane can face a red arrow while the adjacent through lanes have
a green ball. A recognizer that reacts to any green in view gets this wrong. MyLight
asks a narrower question: given the ego lane and its intended movement, which signal
head governs it, what state is it in, and is there enough evidence to answer at all?

## Data and provenance

| Dataset | Use | Licence |
| --- | --- | --- |
| OpenLane-V2 subset A (on Argoverse 2 sensor data) | lane topology, lane-to-signal links, held-out evaluation | CC BY-NC-SA 4.0 |
| Argoverse 2 sensor (front camera, 1550x2048, 2 Hz) | images | CC BY-NC-SA 4.0 |
| Bosch Small Traffic Lights | detector/classifier training, shape and direction labels | Bosch non-commercial licence |
| LISA Traffic Light | detector/classifier training, real temporal clips | CC BY-NC-SA 4.0 |

Splits are frozen and grouped (OpenLane-V2 by location cluster: 90 / 30 / 30 segments;
Bosch by bag; LISA by clip). Details: `docs/data_and_licenses.md`. No dataset files or
model weights are committed.

## Phase 1: feasibility

The held-out split has 272 scored ego-lane queries. Generic any-green (A) answers all
of them and gets 18 wrong-lane greens; a nearest/plausible heuristic (B) answers 165 with
0 wrong-lane greens using oracle boxes and colours. See `docs/phase1_feasibility.md`.

## Phases 2 and 3: detector and classifier

Model cards are in `docs/phase2_3_models.md`. Summary on the OpenLane-V2 held-out split:

- Detector (MobileNetV3-Large FPN with a centre-heatmap head, 2.86M parameters; tiled
  upper frame, 4 x 736x832):
  P 1430/1887 = 0.758, R 1430/2071 = 0.690, AP@0.5 0.723.
- Classifier (MobileNetV3-Small with colour, shape and direction heads, 1.08M parameters;
  96x96 crops): colour accuracy at coverage
  971/1003 = 0.968 on ground-truth crops, 1 red-as-green.
- OpenLane-V2 has no shape or arrow-direction labels; those heads are evaluated on Bosch
  and LISA only.

## Phase 4: association and governance

Each (ego query, candidate head) pair gets 47 features: box geometry in the image, colour,
shape and direction probabilities, the projected ego-lane stop point and direction
(camera extrinsic/intrinsic, pinhole), and frame context such as the number of heads and
colours in view. The lane features are optional, so the scorer still runs without map
geometry. Two scorers were trained on the train split: HistGradientBoosting (chosen on
val) and a small MLP that exports to ONNX.

The decision rule answers only when the top pair score clears `min_score`, treats every
pair above `select` as governing, abstains on conflicting colours among them, and
requires `green_min_score` before it says GREEN. Thresholds were tuned on val with a
utility of correct - 2 x wrong - 6 x wrong-lane green.

Held-out results, end to end (detector + classifier + association):

| Method | Coverage | Correct / answered | Wrong-lane green | Pair F1 | Pair AP |
| --- | --- | --- | --- | --- | --- |
| A_generic_any_green | 270/272 | 250/270 | 18 | 0.5687 | - |
| B_nearest_plausible | 162/272 | 150/162 | 3 | 0.3568 | - |
| C_mylight_learned | 246/272 | 242/246 | 3 | 0.8528 | 0.8709 |
| C_variant_mylight_mlp | 250/272 | 232/250 | 18 | 0.7715 | 0.8076 |
| C_variant_no_lane_geometry | 247/272 | 243/247 | 3 | 0.8584 | 0.8697 |
| C_variant_abstain_unknown_movement | 139/272 | 135/139 | 3 | 0.8528 | 0.8709 |
| C_at_val_coverage_of_A | 246/272 | 242/246 | 3 | 0.8528 | 0.8709 |
| C_at_val_coverage_of_B | 208/272 | 208/208 | 0 | 0.8528 | 0.8709 |

Oracle boxes with predicted colours:

| Method | Coverage | Correct / answered | Wrong-lane green | Pair F1 | Pair AP |
| --- | --- | --- | --- | --- | --- |
| A_generic_any_green | 272/272 | 254/272 | 18 | 0.5599 | - |
| B_nearest_plausible | 165/272 | 154/165 | 3 | 0.3548 | - |
| C_mylight_learned | 243/272 | 240/243 | 3 | 0.8304 | 0.8978 |
| C_variant_mylight_mlp | 246/272 | 224/246 | 18 | 0.7661 | 0.8522 |
| C_variant_no_lane_geometry | 243/272 | 240/243 | 3 | 0.8465 | 0.8912 |
| C_variant_abstain_unknown_movement | 137/272 | 134/137 | 3 | 0.8304 | 0.8978 |
| C_at_val_coverage_of_A | 244/272 | 241/244 | 3 | 0.8304 | 0.8978 |
| C_at_val_coverage_of_B | 197/272 | 197/197 | 0 | 0.8304 | 0.8978 |

Oracle boxes and colours:

| Method | Coverage | Correct / answered | Wrong-lane green | Pair F1 | Pair AP |
| --- | --- | --- | --- | --- | --- |
| A_generic_any_green | 272/272 | 254/272 | 18 | 0.53 | - |
| B_nearest_plausible | 165/272 | 160/165 | 0 | 0.3758 | - |
| C_mylight_learned | 240/272 | 240/240 | 0 | 0.8378 | 0.9242 |
| C_variant_mylight_mlp | 228/272 | 222/228 | 0 | 0.807 | 0.8908 |
| C_variant_no_lane_geometry | 240/272 | 240/240 | 0 | 0.8557 | 0.9164 |
| C_variant_abstain_unknown_movement | 134/272 | 134/134 | 0 | 0.8378 | 0.9242 |
| C_at_val_coverage_of_A | 241/272 | 241/241 | 0 | 0.8378 | 0.9242 |
| C_at_val_coverage_of_B | 205/272 | 205/205 | 0 | 0.8378 | 0.9242 |

### Caveats that matter

- **All 18 held-out conflict queries come from one intersection** (segment 10026, a left
  lane). Val has 0 conflict queries and train has 37, so the wrong-lane-green number rests
  on a single site and is not a general rate.
- **The Phase 4 rule was revised after looking at held-out failures.** The first run
  (select tuned on val to 0.9) gave end-to-end C 265/272 coverage, 244/265 correct and 18
  wrong-lane greens, the same as A. I then fixed `select` at 0.5 and up-weighted
  mixed-colour training frames x5. The revised numbers above are therefore optimistic.
  The first-run output was not kept in the repository.
- The 3 remaining wrong-lane greens end to end are at segment 10026, where the red arrow
  is too small or dark for the detector to find. The demo GIF shows them: MyLight says
  GREEN on frames 0 to 16 and abstains with a GREEN/RED conflict on frames 17 to 31.
- Lane geometry adds little here: the no-lane variant matches the full model.
- The MLP scorer does not suppress the conflict case (18 wrong-lane greens end to end).

## Phase 5: tracking and temporal state

A Hungarian tracker matches detections across frames on IoU, centre distance, size and
colour probabilities. A per-track estimator debounces colour and only reports flashing
after at least 3 ON onsets with periods between 0.6 and 1.7 s. A frame counts as OFF when
the classifier says so or the lamp brightness falls below half of the track's lit level.
It refuses to call steady or flashing when frames are more than 0.2 s apart.

**Controlled sequences** (built from real LISA held-out crops, 10 fps, 8 s, 1 Hz flash,
50% duty; final-state accuracy):

| Truth | clean | 15% drops | 30% drops | occlusion | glare/flicker | combined |
| --- | --- | --- | --- | --- | --- | --- |
| STEADY_GREEN | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| STEADY_RED | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| STEADY_YELLOW | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 | 11/11 |
| FLASHING_YELLOW | 11/11 | 11/11 | 9/11 | 9/11 | 11/11 | 11/11 |
| FLASHING_RED | 19/20 | 19/20 | 18/20 | 18/20 | 20/20 | 17/20 |

False flashing frames on steady sequences: 0 in every condition. Flashing was never
reported as steady green. Median flash detection latency (clean) 2.2 s. These are
synthetic sequences; real flashing signals are not labelled in any dataset used here.

**Real LISA clips** (no timestamps in the annotations; a nominal 15 fps is assumed, so
latencies are in frames):

| Clip | Frames | ID switches | Matched GT track frames | Smoothed colour errors | GT transitions found | Flashing frames |
| --- | --- | --- | --- | --- | --- | --- |
| dayClip8 | 1000 | 0 | 1661/1834 | 0/1661 | 0/0 | 0/1661 |
| nightClip5 | 454 | 3 | 736/835 | 1/736 | 1/2 | 0/736 |

**OpenLane-V2 at 2 Hz:** 298 tracks over 30 segments, mean length 6.33 frames. The
estimator reports `insufficient_rate` on every frame, which is the intended behaviour:
2 Hz cannot separate steady from flashing.

## Phase 6: CLI and app

`mylight inspect | replay | evaluate | benchmark` and a FastAPI app (`app/server.py`)
that browses replay outputs. Both were run on real held-out data. `evaluate` reproduces
the Phase 4 table.

## Phase 7: ONNX export and CPU profiling

Measured on an x86-64 desktop CPU (8 logical cores, ONNX Runtime 1.32.0, 4 threads).
Source: `benchmarks/results/phase7_onnx_benchmark.json`.

**PyTorch vs ONNX FP32 parity.** Detector over 16 held-out frames: max abs diff 0.0030 on
heatmap peaks and 0.00016 on regression, 15/15 detections matched at IoU 0.99. Classifier
over 2,071 held-out crops: max abs probability diff 1.4e-5, argmax agreement 1.0 on colour,
shape and direction. Association MLP over 1,461 held-out pairs: max abs diff 1.5e-6, and the
end-to-end query metrics are identical (coverage 250/272, 232/250 correct, 18 wrong-lane greens).

**INT8 accuracy on the held-out split.**

| Model | Variant | Size (MB) | Metric | Value |
| --- | --- | --- | --- | --- |
| Detector | FP32 | 11.45 | AP@0.5 | 0.723 |
| Detector | static INT8 (MinMax) | 3.36 | AP@0.5 | 0.660 |
| Detector | static INT8 (percentile) | 3.36 | AP@0.5 | 0.000 (no detections) |
| Detector | dynamic INT8 | 3.09 | AP@0.5 | 0.695 |
| Classifier | FP32 | 4.32 | colour accuracy at coverage | 971/1003 = 0.968 |
| Classifier | static INT8 (MinMax) | 1.42 | colour accuracy at coverage | 684/763 = 0.897 |
| Classifier | static INT8 (percentile) | 1.42 | colour accuracy at coverage | 846/886 = 0.955 |
| Classifier | dynamic INT8 | 1.25 | colour accuracy at coverage | 90/845 = 0.107 |

The best INT8 detector (dynamic, AP@0.5 0.695, -0.028) and the best INT8 classifier
(static percentile, 0.955, -0.013) both drop by more than the allowed 0.01, so the "int8"
pipeline keeps the FP32 detector and classifier. The exported
`*_int8.onnx` pipeline files are therefore FP32 copies. On this x86 CPU static INT8 is also
slower than FP32 for the detector (batch of 4 tiles: 103.3 vs 82.1 ms p50), and dynamic INT8
is much slower (1466.7 ms). Classifier batch of 8: FP32 1.47 ms, static percentile 2.26 ms,
dynamic 33.12 ms p50.

**Full pipeline per frame** (145 measured held-out frames after 5 warm-up frames, decode excluded):

| Stage (p50 / p95 ms) | FP32 | "INT8" (FP32 fallback) |
| --- | --- | --- |
| Preprocess | 23.66 / 26.89 | 23.81 / 25.62 |
| Detection | 85.60 / 97.72 | 88.15 / 103.07 |
| Classification | 0.00 / 2.73 | 0.00 / 3.85 |
| Temporal | 0.03 / 2.90 | 0.03 / 2.82 |
| Association | 0.04 / 4.62 | 0.04 / 4.59 |
| Total | 112.69 / 131.85 | 118.21 / 136.18 |
| FPS (1000 / mean total) | 8.7 | 8.4 |
| Peak RSS (MB) | 7658.4 | 7658.4 |

Classification is 0.00 ms at p50 because at least half of the frames have no detected head to
classify. Peak RSS above is the value recorded in the result file, but it looks wrong: re-running
`mylight benchmark` on the same 150 held-out frames measured 711.5 MB (FP32) and 709.9 MB
("int8"), with the same latency (FP32 total p50 112.76 ms, 8.7 FPS). Treat about 710 MB as
the pipeline's peak memory on this machine.
The small FP32 vs INT8 latency difference is run-to-run noise on the same models.

**Raspberry Pi 5:** not measured. `deploy/pi/` has the setup script, a bench replay runner
with a bounded queue and a 30-minute soak procedure, ready to run once a Pi 5 is available.

## Automatic ego-lane and movement inference

`mylight replay --movement auto` estimates the ego lane and the movement it permits
from the frame itself. The estimator (`src/mylight/association/ego_lane.py`) crops the
lower 45% of the frame, resizes it to 320x160, and measures painted lane markings.
Those markings, left-turn pocket paint cues, and the layout of detected signal heads
form an 835-feature vector.

The earlier model was trained only on the frozen 90-segment train split (1095 queries,
95 LEFT-only). That model recalled 6/70 LEFT queries on the frozen 272-query held-out
split, with precision 6/35. Additional official OpenLane-V2 subset_A train segments
were added only when their trajectories stay at least 150 m from every frozen held-out
trajectory. Segments reserved for an expanded evaluation slice were also kept at least
150 m from the expanded training segments and from the frozen train and val segments.
The expanded training set has 2942 queries: LEFT 364, RIGHT 168, STRAIGHT 1376,
UNKNOWN 1034. A class-balanced random forest replaced the gradient-boosting model
because it had the better LEFT precision on location-clustered GroupKFold CV of that
training set. Per-class thresholds (`LEFT` 0.30, `STRAIGHT` 0.40, `RIGHT` 0.50) were
chosen from those CV predictions only. The frozen held-out split was not used for
training or threshold selection.

Train CV after the expansion: LEFT precision 61/264 = 0.231, recall 61/364 = 0.168.
RIGHT was never predicted correctly on CV. A CPU fine-tune of MobileNetV3-Small on
the road crop overfit and did not improve LEFT on the held-out location groups, so it
was not used. No RunPod GPU was started.

Held-out result on the original 272 scored queries:

| Ego-lane metric | Before (6/70 LEFT) | After |
| --- | --- | --- |
| Coverage | 122/272 | 154/272 |
| Accuracy at coverage | 61/122 | 93/154 |
| Accuracy, abstention counts as wrong | 122/272 | 150/272 |
| Known-movement queries answered | 76/165 | 104/165 |
| Abstention on known-movement queries | 89/165 | 61/165 |
| Abstention on ambiguous/shared queries | 61/107 | 57/107 |
| LEFT precision / recall | 6/35 / 6/70 | 24/33 / 24/70 |
| STRAIGHT precision / recall | 55/87 / 55/95 | 69/121 / 69/95 |
| CPU latency p50 / p95 (ms) | 16.07 / 31.80 | 51.40 / 56.25 |

Confusion matrix after the expansion, rows = true, columns = predicted
(LEFT, STRAIGHT, RIGHT, UNKNOWN):

| True \ Predicted | LEFT | STRAIGHT | RIGHT | UNKNOWN |
| --- | --- | --- | --- | --- |
| LEFT (70) | 24 | 10 | 0 | 36 |
| STRAIGHT (95) | 1 | 69 | 0 | 25 |
| RIGHT (0) | 0 | 0 | 0 | 0 |
| UNKNOWN (107) | 8 | 42 | 0 | 57 |

The original held-out split has no RIGHT-only queries. The expanded location-disjoint
eval slice has 210 scored queries: LEFT 31, RIGHT 25, STRAIGHT 100, UNKNOWN 54.
LEFT precision 19/23, recall 19/31. STRAIGHT precision 66/79, recall 66/100.
RIGHT recall 0/25 (9 predicted STRAIGHT, 16 UNKNOWN). Shared/ambiguous abstention
was 51/54.

End-to-end association on the original 272 queries:

| Method | Coverage | Correct / answered | Wrong-lane green |
| --- | --- | --- | --- |
| A: any-green (ignores movement) | 270/272 | 250/270 | 18 |
| B: nearest/plausible, explicit movement | 162/272 | 150/162 | 3 |
| B: nearest/plausible, auto movement | 150/272 | 143/150 | 3 |
| MyLight, explicit movement | 246/272 | 242/246 | 3 |
| MyLight, `--movement auto` | 246/272 | 242/246 | 3 |

On the expanded slice, without map lane geometry, MyLight explicit movement answered
188/210 with 155 correct and 17 wrong-lane greens; auto movement answered 187/210
with 154 correct and 17 wrong-lane greens.

Safety flags (`src/mylight/association/safety.py`) mark `go` false on red, flashing
red, and flashing yellow. A red right-turn query is flagged
`right_on_red_stop_then_proceed_only_if_permitted` and is not turned into GREEN.
Conflicting governing heads still abstain. Heads narrower than 15 px stay unreadable
in the classifier. There are no U-turn labels in these OpenLane-V2 queries.

Limitations: LEFT recall improved but is still 24/70 on the frozen held-out split,
and dedicated RIGHT lanes are not recognized. Lane-bound lines are coarse. A single
frame cannot reveal driver intent in a shared lane. Replay smooths probabilities over
the last 5 frames; the evaluation scores each frame independently.

## Visual CNN ego-lane classifier (optional)

A whole-frame CNN was trained to see if pixels alone could beat the hand-built lane
features, mostly to get RIGHT-only lanes, which the random forest never predicts.
The code is in `src/mylight/association/ego_lane_model.py` and `training/*_ego_lane_cnn.py`.

**Data.** The training pool has 4604 labelled frames from 248 segments in 115
location clusters: LEFT 364 frames from 32 segments, RIGHT 168 from 10, STRAIGHT 2402
from 187, UNKNOWN 1670 from 120. It combines the frozen train and val splits, the
official subset_A train segments added earlier, and 90 more official train segments.
Every pool segment is at least 150 m from the frozen held-out split (closest 163 m)
and from the expanded eval slice (closest 159 m). Every location-disjoint LEFT or
RIGHT segment in subset_A train was already in the pool, so the new segments add
only STRAIGHT and shared-lane frames. Frames are resized whole to 288x384.

**Training.** One RunPod RTX 4090 ran for 35 minutes. The balance went from
$10.3833 to $9.8810, so the spend was $0.50. The pod was terminated and the account
shows `pods: []` and `networkVolumes: []`. Imbalance was handled with
class-balanced sampling, class-weighted cross-entropy with 0.05 label smoothing,
and a horizontal flip that swaps LEFT and RIGHT. Augmentation also included
photometric and geometric jitter and a low-light mix: darkening gamma, a warm or
cool cast, glare blobs and sensor noise.

The configuration, temperature, per-class thresholds and smoothing window were
chosen only from out-of-fold predictions of 5-fold location-clustered CV inside the
pool. The objective was mean F1 over LEFT, STRAIGHT, RIGHT and UNKNOWN.

| CV config (pool, out-of-fold) | LEFT tp/pred | RIGHT tp/pred | STRAIGHT tp/pred | ECE before / after T |
| --- | --- | --- | --- | --- |
| MobileNetV3-Large, flip | 39/115 | 9/33 | 1630/2362 | 0.091 / 0.065 |
| MobileNetV3-Large, no flip | 0/0 | 15/83 | 1684/2642 | 0.135 / 0.036 |
| ConvNeXt-Tiny, flip (chosen) | 15/101 | 32/44 | 1582/2185 | 0.088 / 0.029 |
| ResNet50, flip | 0/0 | 18/67 | 1706/2460 | 0.102 / 0.037 |
| MobileNetV3-Large, flip, 5 epochs | 31/155 | 30/81 | 1311/2063 | 0.092 / 0.056 |

Support in the pool: LEFT 364, RIGHT 168, STRAIGHT 2402. A 432x576 input run was
stopped before it finished to keep the pod short. Without the flip, LEFT disappears,
so the flip was kept. The chosen ConvNeXt-Tiny settings are temperature 1.387,
thresholds LEFT 0.30, STRAIGHT 0.45 and RIGHT 0.40, and a 3-frame causal mean.
On the same kind of CV, the random forest recalled LEFT 61/364 against the CNN's
15/364. For that reason the CNN is opt-in (`MYLIGHT_EGO_LANE_CNN=.../ego_lane_cnn.onnx`)
and the random forest stays the default.

ONNX export (static 1x3x384x288, FP32, 111 MB): the largest logit difference from
PyTorch on 31 frames was 1.3e-6, and the argmax agreed on 31/31. CPU latency on
this machine with 2 threads is p50 95.7 ms and p95 106.0 ms, against 51.4 / 56.3 ms
for the random forest.

**Held-out, evaluated once** (frozen 272 queries; CNN with 3-frame smoothing):

| Metric | Random forest (fcc1736) | CNN |
| --- | --- | --- |
| Coverage | 154/272 | 130/272 |
| Known-movement accuracy at coverage | 93/104 | 66/99 |
| Ambiguous/shared abstention | 57/107 | 76/107 |
| LEFT precision / recall | 24/33 / 24/70 | 9/9 / 9/70 |
| STRAIGHT precision / recall | 69/121 / 69/95 | 57/121 / 57/95 |
| Mean / median calibrated confidence, correct LEFT | n/a | 0.465 / 0.420 |
| Top-label ECE | n/a | 0.168 |
| MyLight `--movement auto` (correct/answered, wrong-lane green) | 242/246, 3 | 242/246, 3 |

Single-frame CNN results without smoothing: LEFT 7/8 correct of 70, STRAIGHT 56/123
correct of 95, ECE 0.191.

On the expanded eval slice, CNN RIGHT went from 0/25 to 3/25 (precision 3/4,
mean confidence 0.41). LEFT was 0/31, against 19/31 for the random forest, and
STRAIGHT was 79/100 (precision 79/133). End-to-end without map lanes stayed at
155/188 with 17 wrong-lane greens.

Calibration fit on CV (ECE 0.029) did not carry over to held-out (0.168): the model
is less accurate at new locations than at CV locations. Correct LEFT and RIGHT
answers come with confidence around 0.4-0.5, not high, and that is the honest
reading of these probabilities.

**Night.** None of the Argoverse 2 frames used here are night. The darkest held-out
frame has a mean luma of 101, so real-night ego-lane numbers do not exist. Real-night
signal results come from LISA nightClip5. Tiled detection recall is 762/864 with
precision 0.743. Colour classification on ground-truth crops is 864/864. Tracking
covers 736/835 track frames. In a synthetic low-light stress test on the held-out
frames (darkening, warm cast, glare and noise), the CNN gave:

| Held-out, CNN | Day | Low-light 0.6 | Low-light 1.0 |
| --- | --- | --- | --- |
| Coverage | 130/272 | 168/272 | 146/272 |
| LEFT tp / predicted | 9/9 | 11/14 | 12/15 |
| STRAIGHT tp / predicted | 57/121 | 69/154 | 68/131 |
| Ambiguous abstention | 76/107 | 51/107 | 72/107 |

Darkening did not collapse the CNN, but it answered more often and with lower
STRAIGHT precision. This is synthetic, not a measurement on real night driving.

**Limitations.** RIGHT-only training data is 168 frames from 10 segments, and LEFT
is 364 frames from 32 segments. Across unseen intersections that is not enough for
a single-frame CNN to separate turn pockets from shared lanes. Better ego-lane
recall likely needs more turn-lane locations, map priors or multi-camera input.

## What is not shown

- No Raspberry Pi 5 result. `deploy/pi/` is ready to run but has not been run on a Pi.
- No right-turn, U-turn or flashing ground truth in OpenLane-V2; flashing is tested only on
  controlled sequences.
- OpenLane-V2 runs at 2 Hz, too slow for temporal reasoning on its own.
- The detector misses small, dark or distant heads, which is where the remaining
  wrong-lane greens come from.
