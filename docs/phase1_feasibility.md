# Phase 1: data feasibility and baseline

All numbers below come from benchmarks/results/phase1_dataset_audit.json and
benchmarks/results/phase1_baseline.json. Phase 1 ran on CPU only, with no GPU
spend.

## Data used

* OpenLane-V2 subset A, official val split: 150 segments, 4,806 annotated
  frames, 15,157 traffic-light boxes, with Argoverse 2 ring_front_center images
  (1550x2048) read from the local copy. 2,585 frames contain at least one
  traffic light. There are 20,984 lane-to-traffic-light topology links.
* Bosch Small Traffic Lights: label files for all splits, plus the 5,093
  training images (1280x720).
* LISA Traffic Light: validation split of an unofficial public re-export,
  1,454 frames (1280x960).
* DTLD: not downloaded because it requires a registration form.

See docs/data_and_licenses.md for access and licence details.

## Class distributions

OpenLane-V2 traffic-light colour attribute (all 15,157 boxes): unknown 7,946,
green 4,117, red 2,842, yellow 252. There are no arrow, shape or flashing
labels. Yellow is rare (1.7%).

Bosch training labels (10,756 boxes): Green 5,207, Red 3,057, RedLeft 1,092,
off 726, Yellow 444, GreenLeft 178, GreenStraight 20, GreenRight 13,
RedStraight 9, RedRight 5, GreenStraightRight 3, RedStraightLeft 1,
GreenStraightLeft 1. Arrow boxes are 1,322 of 10,756 (12.3%), and they are
dominated by left arrows. Right, straight, U-turn and combined arrows are very
rare, and there are no flashing labels.

LISA validation labels (2,827 boxes): stop 1,203, go 813, stopLeft 530,
goLeft 208, warning 73. Only left arrows appear.

Missing or underrepresented: U-turn arrows, right and straight arrows, combined
arrows, flashing indications, and any arrow-direction labels on OpenLane-V2.

## Native box sizes (pixels, p10 / p25 / p50 / p75 / p90)

| Set | Width | Height | Area |
| --- | --- | --- | --- |
| OpenLane-V2, all traffic lights | 10.3 / 14.2 / 21.2 / 33.8 / 54.9 | 16.1 / 23.7 / 36.4 / 58.3 / 96.4 | 202 / 356 / 768 / 1,847 / 4,584 |
| Bosch train, circular | 4.5 / 5.8 / 8.2 / 12.9 / 21.0 | 9.0 / 12.1 / 18.0 / 28.8 / 45.5 | 41 / 70 / 143 / 366 / 946 |
| Bosch train, arrow | 6.1 / 8.7 / 12.5 / 18.8 / 25.1 | 13.3 / 19.4 / 28.5 / 41.4 / 56.6 | 83 / 167 / 356 / 782 / 1,410 |
| LISA val, circular or unspecified | 10 / 13 / 23 / 39 / 39 | 18 / 25 / 36 / 54 / 63 | 189 / 324 / 768 / 2,106 / 2,457 |
| LISA val, left arrow | 30 / 39 / 45 / 48 / 54 | 45 / 54 / 63 / 75 / 85 | 1,350 / 2,219 / 2,814 / 3,417 / 4,374 |

OpenLane-V2 does not label shape, so circular and arrow heads cannot be
separated there.

## Arrow resolvability gate

Contact sheet: /workspace/mylight-brief/phase1_arrow_resolvability.png. It has
29 real crops (19 Bosch, 10 OpenLane-V2), each shown at native resolution next
to a 4x nearest-neighbour zoom, labelled with dataset, class and native box
size. The crops are not committed because the dataset licences restrict
redistribution.

What the sheet and the survey crops show:

* Bosch (1280x720): RedLeft at 5x8, 7x18 and 9x22 px is a coloured blob with no
  readable direction. At 11x24 and 13x31 px the arrow is faint and ambiguous.
  From about 16x38 px the left arrow is readable, and at 20x50 and 26x57 px it
  is clear. GreenLeft is ambiguous at 12x23 px and readable at 18x35 px.
  GreenRight is readable at 15x38 px and clear at 25x43 px. GreenStraight is
  unreadable at 8x14 px, faint at 12x29 px and clear at 25x57 px.
* OpenLane-V2 (1550x2048): a red left arrow at 34x71 px, a green straight arrow
  at 28x79 px and a horizontal green left arrow at 122x32 px are readable.
  Heads around 10x30 to 17x49 px on left-turn lanes do not show a readable
  shape.

Verdict: arrow direction can be resolved in the native imagery, but only for
heads that are large enough. In Bosch, arrows become illegible below roughly
10 px box width and ambiguous between about 10 and 15 px; they are generally
readable from about 15 to 16 px width upward. In Bosch training labels, 428 of
1,322 arrow boxes (32.4%) are under 10 px wide and 865 of 1,322 (65.4%) are
under 16 px wide. So the gate passes conditionally: usable arrow evidence
exists, but most annotated arrows are too small at native resolution. Phase 2
and 3 should crop from original-resolution frames, consider higher-resolution
capture for distant signals, and report direction accuracy by box size.

## Frozen split

data/manifests/openlane_v2_subset_a_val_split.json. Segments in the same city
whose ego trajectories come within 150 m are grouped into location clusters,
and whole clusters go to one split, so no log or nearby location crosses
splits. Seed 20261224.

| Split | Segments (logs) | Location clusters | Frames | Traffic lights |
| --- | --- | --- | --- | --- |
| train | 90 | 59 | 2,886 | 10,743 |
| val | 30 | 20 | 960 | 2,343 |
| heldout | 30 | 20 | 960 | 2,071 |

The held-out split was only used for the final evaluation. The detector score
threshold was chosen on val.

## Baselines

* Detector: torchvision SSDLite320 MobileNetV3-Large pretrained on COCO
  (BSD-3-Clause), full frame.
* Colour: HSV hue votes in the brightest third of the crop.
* Baseline A, generic any-green: GREEN for the intended movement if any vehicle
  signal in the frame is green.
* Baseline B, nearest/plausible heuristic: leftmost signal for LEFT, rightmost
  for RIGHT, closest to the image centre for STRAIGHT; abstains when the
  movement is unknown or no readable vehicle signal exists.

Ego-lane queries come from the topology: the traffic lights linked to the lane
the ego vehicle is in. The intended movement is inferred from the heading
change of that lane's intersection connectors, and is UNKNOWN when the lane
allows more than one movement. A query is scored only when its governing lights
have one consistent known colour. Held-out: 960 frames, 289 with an ego-lane
query, 272 scored (174 green, 84 red, 14 yellow ground truth); 165 of the
scored queries have a known movement (95 straight, 70 left).

### Detection (held-out, IoU 0.5, score threshold 0.2 from val)

Precision 83 / 1,150 = 0.072, recall 83 / 2,071 = 0.040. Recall by ground-truth
shorter side: under 16 px 0/685, 16-32 px 6/806, 32 px and above 77/580. On
val, lowering the threshold to 0.05 raises recall to 327/2,343 but produces
121,102 false positives. Full-frame SSDLite at 320 input loses small lights and
produces many overlapping low-confidence boxes.

### Colour (held-out ground-truth crops with known colour)

731 / 1,060 correct (0.690), macro F1 0.533. Red: precision 119/179, recall
119/276. Yellow: precision 19/138, recall 19/78. Green: precision 593/612,
recall 593/706. Red is often read as yellow (104 cases).

### Lane association (held-out, 272 scored queries)

| Inputs | Baseline | Answered | Coverage | Correct / answered | Wrong-lane green |
| --- | --- | --- | --- | --- | --- |
| Oracle boxes and colours | A any-green | 272/272 | 1.000 | 254/272 | 18 |
| Oracle boxes and colours | B heuristic | 165/272 | 0.607 | 160/165 | 0 |
| Oracle, known movement only | A any-green | 165/165 | 1.000 | 147/165 | 18 |
| Oracle, known movement only | B heuristic | 165/165 | 1.000 | 160/165 | 0 |
| Detector and HSV colour | A any-green | 73/272 | 0.268 | 59/73 | 8 |
| Detector and HSV colour | B heuristic | 46/272 | 0.169 | 20/46 | 4 |

18 scored queries have a non-green ego-lane signal while another lane's signal
is green. With oracle inputs, Baseline A turns all 18 into wrong-lane green
answers, and Baseline B turns none of them into wrong-lane green answers at the
same coverage on known-movement queries. With detector inputs both baselines
abstain often and the comparison is dominated by missed detections.

### CPU latency (held-out, 4 threads, desktop Linux x86 CPU)

Detector full frame: p50 94.3 ms, p95 112.0 ms. Colour on detection crops per
frame: p50 0.01 ms, p95 1.4 ms. Association: p50 0.01 ms, p95 0.02 ms. Full
baseline pipeline: p50 94.5 ms, p95 112.6 ms. No Raspberry Pi hardware was
used; Pi measurements are left for the deploy/pi package in later phases.

## Limitations

* The intended movement is inferred from lane geometry, not from a driver
  selection, and OpenLane-V2 has no arrow labels, so arrow-based association is
  not evaluated yet.
* Movement inference marked no held-out query as RIGHT.
* Bosch and LISA are not part of the association evaluation because they have
  no lane labels.

## Open decisions before Phase 2

* Whether to register for DTLD (directional pictograms and relevance labels).
* Whether OpenLane-V2 plus Bosch is enough for arrow direction and flashing, or
  whether US intersection footage should be collected and labelled.
* Phase 2 detection needs a detector trained for small lights, probably with
  tiled or cropped inputs. Training on a CUDA GPU would need a short approved
  GPU run; CPU training is possible for small smoke tests only.
