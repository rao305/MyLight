# Data sources, licences and model provenance

Checked on 24 December 2026. Raw data is kept outside the repository under
/workspace/mylight-data and in the read-only Argoverse 2 copy under
/workspace/edgemine-av/data/av2. Nothing from these datasets is committed.

## Datasets

| Dataset | Access | What was obtained | Licence |
| --- | --- | --- | --- |
| OpenLane-V2 subset A (Map Element Bucket annotations) | Public, no registration. Mirror on Hugging Face (AlayaNeW/OpenDriveLab___OpenLane-V2), file raw/OpenLane-V2_subset_A_info-ls.tar (252 MB). Zenodo was not involved. | Annotations for 1,000 segments (700 train, 150 val, 150 test), 32,099 frames. The 150 official val segments map one-to-one to the 150 Argoverse 2 val logs already on this machine, and all 4,806 annotated val frames have a local ring_front_center image. The sample archive (313 MB, 2 train segments with images) was also downloaded. | Dataset: CC BY-NC-SA 4.0, plus the Argoverse 2 and nuScenes terms. Code: Apache-2.0. |
| Argoverse 2 sensor (images) | Already present locally from earlier work; used read-only. | 150 val logs, ring_front_center, 1550x2048. | CC BY-NC-SA 4.0 (Argoverse 2 terms). |
| Bosch Small Traffic Lights | Zenodo record 12706046 returned HTTP 403 to this machine. The original Bosch download host linked from github.com/bosch-ros-pkg/bstld (label_files/README.md) served the files without registration. | Label YAML files from GitHub (train 5,093 frames, test 8,334, additional 215) and the training images dataset_train_rgb (4 split parts, 6.1 GB compressed, 5,093 PNG images at 1280x720). Test images were not downloaded. | Non-commercial licence from Robert Bosch LLC (CC BY-NC-SA style terms, "non-commercial use only"). |
| LISA Traffic Light | Official Kaggle listing requires a Kaggle account to download, so it was not used directly. An unofficial public Hugging Face re-export (dronefreak/LISA-Traffic-Lights, YOLO box annotations) was downloadable without login. | Validation split only: 1,454 frames (dayClip8 1,000, nightClip5 454) at 1280x960. | CC BY-NC-SA 4.0. |
| DriveU Traffic Light Dataset (DTLD) | Registration form required (name, email, organisation, acceptance of terms). Not submitted. | Nothing downloaded. | Research and teaching only; commercial use and disclosure to third parties prohibited; publication of image parts allowed only with people and licence plates made unrecognisable. |

Notes:

* All four usable datasets are non-commercial. They are fine for a research
  prototype, but trained weights and published crops inherit those terms.
* The contact sheet with dataset crops is kept outside the repository
  (/workspace/mylight-brief/phase1_arrow_resolvability.png) because the dataset
  licences restrict redistribution.
* DTLD is recorded in 11 German cities. German signals are mostly vertical
  three-lamp heads, use a red-yellow transition phase, and place arrow masks on
  the lamps; US signals add flashing yellow arrows and doghouse heads. DTLD has
  pictogram, relevancy and track attributes, which would help arrow and
  relevance work, but only if Rohit registers.

## Annotation coverage relevant to MyLight

* OpenLane-V2 traffic lights carry only a colour attribute (unknown, red,
  green, yellow). There is no arrow-direction, shape or flashing label. It does
  provide lane segments and lane-to-traffic-element topology (topology_lste),
  which is the only public lane-to-signal supervision found.
* Bosch labels include arrow classes (RedLeft, GreenLeft, GreenRight,
  GreenStraight, RedRight, RedStraight and a few combined arrows) in the
  training set. The Bosch test labels only use Green, Red, Yellow and off.
* LISA labels include left-arrow states (goLeft, stopLeft, warningLeft) and
  goForward, but no right-arrow class.

## Detectors and classifiers

| Component | Code licence | Weights licence | Notes |
| --- | --- | --- | --- |
| torchvision SSDLite320 MobileNetV3-Large (COCO) | BSD-3-Clause | Distributed with torchvision under its BSD licence; torchvision notes some unrelated weights (SWAG) are CC BY-NC 4.0, which does not apply here | Used for the Phase 1 baseline. COCO class 10 is traffic light. |
| torchvision Faster R-CNN MobileNetV3-Large 320 FPN (COCO) | BSD-3-Clause | Same as above | Heavier alternative. |
| torchvision MobileNetV3-Small | BSD-3-Clause | ImageNet weights under torchvision BSD licence | Planned colour/shape/direction classifier backbone. |
| YOLOX-Nano / YOLOX-Tiny (Megvii) | Apache-2.0 | Apache-2.0 | Good small-object candidate for Phase 2. |
| RT-DETR (lyuwenyu) | Apache-2.0 | Apache-2.0 | Larger; check CPU latency before choosing. |
| NanoDet-Plus | Apache-2.0 | Apache-2.0 | Lightweight anchor-free detector. |
| ONNX Runtime | MIT | n/a | CPU inference on desktop and Raspberry Pi 5. |
| Ultralytics YOLO | AGPL-3.0 | AGPL-3.0 | Not used, because the project licence is MIT. |

Recommendation: keep SSDLite320 MobileNetV3-Large for the baseline, evaluate
YOLOX-Nano/Tiny or NanoDet-Plus for Phase 2 detection if SSDLite misses too many
small heads, and use MobileNetV3-Small with separate colour, shape and
direction heads for Phase 3. All of these are permissive.

## Compute

Phase 1 ran on CPU only, with no GPU spend. Later training is planned on a CUDA
GPU, with CPU fallback for local tests and inference, and ONNX Runtime CPU on
desktop and Raspberry Pi 5 for edge inference.
