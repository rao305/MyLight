# Phases 2 and 3: traffic-light detector and multi-head classifier

All numbers below come from benchmarks/results/phase2_detection.json and
benchmarks/results/phase3_classification.json, measured on this machine's CPU
with ONNX Runtime (4 threads). Training logs are kept in training/artifacts/,
which is not committed.

## Models and licences

* Detector: torchvision `mobilenet_v3_large` backbone with a top-down FPN and a
  stride-4 centre-heatmap head (heatmap, log box size, sub-cell offset), one
  class (traffic light). 2.863M parameters. torchvision code and ImageNet
  weights are BSD-3-Clause.
* Classifier: torchvision `mobilenet_v3_small` backbone with three linear
  heads for colour (red, yellow, green, off, unknown), shape (circle, arrow,
  other) and arrow direction (left, right, straight, U-turn, other, unknown).
  1.078M parameters. Inputs are crops cut from the original-resolution frame
  with 15% context and letterboxed to 96x96. BSD-3-Clause.
* Horizontal flips during classifier training swap LEFT and RIGHT labels.
* Abstention: a head returns UNKNOWN below its confidence threshold, and shape
  and direction return UNKNOWN for crops narrower than 15 px.

The datasets are non-commercial (OpenLane-V2 and Argoverse 2 CC BY-NC-SA 4.0,
Bosch non-commercial, LISA CC BY-NC-SA 4.0), so the trained weights inherit
those terms. See docs/data_and_licenses.md.

## Splits

| Dataset | Grouping | Train | Val | Test / held-out |
| --- | --- | --- | --- | --- |
| OpenLane-V2 subset A | location clusters (segments within 150 m) | 90 segments, 2,886 frames | 30 segments, 960 frames | 30 segments, 960 frames, 2,071 lights |
| Bosch | recording bag | 5 bags, 4,228 frames | 1 bag, 347 frames | 1 bag, 518 frames, 1,149 lights |
| LISA | video clip | 10 clips, 7,783 frames | 2 clips, 989 frames | 2 clips (dayClip8, nightClip5), 1,454 frames, 2,827 lights |

The OpenLane-V2 held-out split is the frozen Phase 1 split. Thresholds were
chosen on val only: detector score thresholds by max F1 per mode, classifier
confidence thresholds by a target val accuracy.

## Training

Both models were trained on one RunPod NVIDIA A40. The detector ran 5,240
steps (24.7 min); the best checkpoint is the last one (val subset AP@0.5
0.658). The classifier ran 5,600 steps (15.2 min); the best checkpoint is step
4,000 (val mean macro F1 0.750). Total RunPod spend was $0.28 (balance
$10.6721 to $10.3874). The pod was terminated right after the checkpoints and
logs were downloaded, and no pods or network volumes remain.

## Phase 2: detection (OpenLane-V2 held-out, IoU 0.5)

Phase 1 baseline (COCO SSDLite320, full frame): recall 83/2,071 = 0.040,
precision 83/1,150 = 0.072.

| Mode | Score thr | Precision | Recall | F1 | AP@0.5 | CPU p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| full_frame (800x1024) | 0.35 | 1268/1699 = 0.746 | 1268/2071 = 0.612 | 0.673 | 0.647 | 40.7 / 76.0 |
| tiled_upper (4 tiles 736x832) | 0.40 | 1430/1887 = 0.758 | 1430/2071 = 0.690 | 0.723 | 0.723 | 119.7 / 163.6 |

Latency is per frame over 957 timed held-out frames.

By ground-truth box width (P / R / AP@0.5, with tp/gt recall counts):

| Mode | <16 px (574 gt) | 16-32 px (775 gt) | >=32 px (722 gt) |
| --- | --- | --- | --- |
| full_frame | 0.571 / 270/574 = 0.470 / 0.457 | 0.728 / 471/775 = 0.608 / 0.652 | 0.910 / 527/722 = 0.730 / 0.808 |
| tiled_upper | 0.670 / 345/574 = 0.601 / 0.630 | 0.728 / 560/775 = 0.723 / 0.732 | 0.871 / 525/722 = 0.727 / 0.788 |

Recall by the Phase 1 shorter-side bins, for comparison with Phase 1 (0/685,
6/806, 77/580): full_frame 308/685, 512/806, 448/580; tiled_upper 406/685,
591/806, 433/580.

Tiling mainly helps small lights (<16 px and 16-32 px) and costs about 3x the
CPU time. On large lights the two modes are close, and full_frame is slightly
more precise.

Other held-out sets (whole-frame tiling for Bosch and LISA, thresholds from
OpenLane-V2 val):

| Set | full_frame P / R / AP@0.5 | tiled_upper P / R / AP@0.5 |
| --- | --- | --- |
| Bosch test bag | 571/939 = 0.608 / 571/1149 = 0.497 / 0.463 | 800/1112 = 0.719 / 800/1149 = 0.696 / 0.693 |
| LISA test clips | 2430/2987 = 0.814 / 2430/2827 = 0.860 / 0.822 | 2512/3056 = 0.822 / 2512/2827 = 0.889 / 0.858 |
| LISA dayClip8 | 1716/2007 = 0.855 / 1716/1963 = 0.874 / 0.832 | 1750/2030 = 0.862 / 1750/1963 = 0.892 / 0.859 |
| LISA nightClip5 | 714/980 = 0.729 / 714/864 = 0.826 / 0.789 | 762/1026 = 0.743 / 762/864 = 0.882 / 0.853 |

Bosch lights are mostly under 16 px wide (877 of 1,149), and Bosch dark frames
are harder: tiled_upper recall 135/254 there, against 665/895 on bright frames.

## Phase 3: classification

Thresholds from val: colour 0.63, shape 0.30, direction 0.47. ONNX (batch 8)
matches PyTorch on 547 val crops: max probability difference 8.8e-6, argmax
agreement 1.0 on all three heads. ONNX latency for a batch of 8 crops: p50
1.48 ms, p95 1.59 ms.

Two crop sources are reported. GT crops are cut from ground-truth boxes.
Detector crops are tiled_upper detections matched to ground truth at IoU 0.5,
so they only cover lights the detector found.

### Colour

| Crops | Set | Known-colour crops | Abstention | Accuracy at coverage | Red / Yellow / Green F1 | Red as green |
| --- | --- | --- | --- | --- | --- | --- |
| GT | OpenLane-V2 held-out | 1,060 | 57/1060 = 0.054 | 971/1003 = 0.968 | 0.925 / 0.791 / 0.963 | 1 |
| GT | Bosch test | 1,079 | 28/1079 = 0.026 | 920/1051 = 0.875 | 0.882 / 0.322 / 0.961 | 1 |
| GT | LISA test | 2,827 | 3/2827 = 0.001 | 2824/2824 = 1.000 | 1.000 / 1.000 / 0.999 | 0 |
| Detector | OpenLane-V2 held-out | 887 | 71/887 = 0.080 | 794/816 = 0.973 | 0.927 / 0.825 / 0.944 | 1 |
| Detector | Bosch test | 800 | 18/800 = 0.023 | 750/782 = 0.959 | 0.958 / 0.606 / 0.982 | 1 |
| Detector | LISA test | 2,511 | 0/2511 = 0.000 | 2510/2511 = 1.000 | 1.000 / 0.992 / 1.000 | 0 |

F1 for each class counts abstentions as errors. On OpenLane-V2 GT crops the
model also read 4 green lights as red. Yellow is the weak colour: on
OpenLane-V2, 27 of 78 yellow lights were read as red, and on Bosch yellow
precision is 14/69 because 55 red lights were read as yellow. Bosch OFF is
also weak (precision 25/88, recall 25/37). LISA dayClip8 colour accuracy at
coverage is 1960/1960 and nightClip5 is 864/864 on GT crops.

Colour confusion matrices (rows ground truth RED, YELLOW, GREEN, OFF, UNKNOWN;
columns predicted RED, YELLOW, GREEN, OFF, UNKNOWN) are in the results file.
For OpenLane-V2 GT crops: red [264, 0, 1, 0, 11], yellow [27, 51, 0, 0, 0],
green [4, 0, 656, 0, 46], unknown [27, 0, 29, 3, 952].

### Shape and direction (Bosch and LISA only; OpenLane-V2 has no shape labels)

| Crops | Set | Shape abstention | Shape accuracy at coverage | Circle / Arrow F1 | GT arrows | Direction abstention | Direction accuracy at coverage | Wrong direction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GT | Bosch test | 764/1042 = 0.733 | 264/278 | 0.332 / 0.598 | 229 | 130/229 = 0.568 | 99/99 | 0 |
| GT | LISA test | 588/2827 = 0.208 | 2234/2239 | 0.837 / 0.993 | 738 | 15/738 = 0.020 | 722/723 | 1 |
| Detector | Bosch test | 538/789 = 0.682 | 242/251 | 0.405 / 0.617 | 200 | 112/200 = 0.560 | 86/88 | 2 |
| Detector | LISA test | 507/2511 = 0.202 | 1998/2004 | 0.838 / 0.995 | 679 | 9/679 = 0.013 | 670/670 | 0 |

Shape abstentions are all "too_small" (crop width under 15 px). Bosch test
lights are mostly small, which is why Bosch shape recall is low (circle
163/813 on GT crops). When the shape and direction heads answer, they are
almost always right, but they abstain on the small heads.

Direction by arrow width on GT crops: Bosch <15 px 0/122 answered, 15-30 px
78/78 correct, >=30 px 21/21 correct. LISA <15 px 0/6 answered, 15-30 px
58/59 correct, >=30 px 664/664 correct.

Circles given a direction: Bosch GT 6, Bosch detector 3, LISA GT 0, LISA
detector 2.

## Limitations

* Every held-out arrow is a LEFT arrow. Right, straight, U-turn and combined
  arrows are absent from the held-out sets, so direction accuracy for them is
  not measured. There are no flashing labels, so flashing is not evaluated.
* Detector crops exclude lights the detector missed, so detector-crop numbers
  are conditioned on a correct detection.
* The OpenLane-V2 held-out set has no dark frames, so night detection there is
  not measured; LISA nightClip5 and Bosch dark frames are the night checks.
* No Raspberry Pi measurements were made.
