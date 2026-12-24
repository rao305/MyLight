"""Build Phase 2/3 split manifests and the training package.

Writes (tracked in git):
  data/manifests/bosch_split.json   recording-bag-disjoint train/val/test
  data/manifests/lisa_split.json    clip-disjoint train/val/test

Writes (not tracked, under --pack-dir):
  images/...                  training frames (OpenLane-V2 train + val split,
                              Bosch train bags as JPEG, LISA train clips)
  det_train.json, det_val.json  detector box annotations per frame
  cls_train.pkl, cls_val.pkl    classifier crops with 30% context and labels

The OpenLane-V2 held-out split, the Bosch test bag and the LISA test clips are
never written to the package.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter

import cv2
import numpy as np

from mylight.datasets import bosch_frames, lisa_frames, olv2_frames, resolve_lisa

CROP_CONTEXT = 0.3
MIN_BOX_W = 3.0


def context_crop(img: np.ndarray, box: list[float]) -> tuple[np.ndarray, list[float]]:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * CROP_CONTEXT, (y2 - y1) * CROP_CONTEXT
    cx1, cy1 = int(max(0, np.floor(x1 - px))), int(max(0, np.floor(y1 - py)))
    cx2, cy2 = int(min(w, np.ceil(x2 + px))), int(min(h, np.ceil(y2 + py)))
    return img[cy1:cy2, cx1:cx2].copy(), [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def split_summary(frames: list[dict]) -> dict:
    groups = Counter(f["group"] for f in frames)
    return {"groups": dict(sorted(groups.items())), "frames": len(frames)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--olv2-manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--bosch-dir", default="/workspace/mylight-data/bosch")
    ap.add_argument(
        "--lisa-roots",
        nargs="+",
        default=["/workspace/mylight-data/lisa/raw", "/workspace/mylight-data/lisa_train"],
    )
    ap.add_argument("--pack-dir", default="/workspace/mylight-data/p23_pack")
    ap.add_argument(
        "--lisa-det-stride",
        type=int,
        default=3,
        help="keep every n-th LISA train frame for detection",
    )
    ap.add_argument("--manifests-only", action="store_true")
    args = ap.parse_args()

    bosch = bosch_frames(args.bosch_dir)
    lisa = lisa_frames(args.lisa_roots)

    manifest_common = {
        "seed": None,
        "note": "whole recordings are assigned to one split; no frame crosses splits",
    }
    json.dump(
        {
            "dataset": "Bosch Small Traffic Lights, training release (5,093 frames, 1280x720)",
            "grouping": "recording bag",
            **manifest_common,
            "splits": {s: split_summary(bosch.get(s, [])) for s in ("train", "val", "test")},
            "boxes": {
                s: sum(len(f["boxes"]) for f in bosch.get(s, [])) for s in ("train", "val", "test")
            },
        },
        open("data/manifests/bosch_split.json", "w"),
        indent=1,
    )
    json.dump(
        {
            "dataset": (
                "LISA Traffic Light, public YOLO box export (dronefreak/LISA-Traffic-Lights), "
                "train and val clips, 1280x960"
            ),
            "grouping": "video clip",
            **manifest_common,
            "splits": {s: split_summary(lisa.get(s, [])) for s in ("train", "val", "test")},
            "boxes": {
                s: sum(len(f["yolo"]) for f in lisa.get(s, [])) for s in ("train", "val", "test")
            },
        },
        open("data/manifests/lisa_split.json", "w"),
        indent=1,
    )
    print(
        "manifests written",
        {s: len(v) for s, v in bosch.items()},
        {s: len(v) for s, v in lisa.items()},
    )
    if args.manifests_only:
        return

    os.makedirs(os.path.join(args.pack_dir, "images"), exist_ok=True)
    for split in ("train", "val"):
        frames = olv2_frames(args.olv2_manifest, split, args.olv2_root, args.av2_root)
        frames += bosch.get(split, [])
        frames += lisa.get(split, [])
        det, crops = [], []
        for k, f in enumerate(frames):
            img = cv2.imread(f["src"])
            if img is None:
                continue
            h, w = img.shape[:2]
            if f["source"] == "lisa":
                resolve_lisa(f, w, h)
            for box, lab in zip(f["boxes"], f["labels"], strict=True):
                if box[2] - box[0] < MIN_BOX_W:
                    continue
                crop, rel_box = context_crop(img, box)
                crops.append(
                    {
                        "crop": cv2.imencode(".png", crop)[1].tobytes(),
                        "box": rel_box,
                        "label": lab,
                        "source": f["source"],
                        "group": f["group"],
                        "frame": f["rel"],
                    }
                )
            keep_det = split == "train" and not (
                f["source"] == "lisa"
                and int(os.path.splitext(f["rel"])[0].split("--")[-1]) % args.lisa_det_stride
            )
            if split == "val":
                keep_det = f["source"] == "olv2"
            if keep_det:
                dst = os.path.join(args.pack_dir, "images", f["rel"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst):
                    if f["src"].endswith(".jpg"):
                        os.link(f["src"], dst)
                    else:
                        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
                det.append(
                    {"path": f["rel"], "w": w, "h": h, "boxes": f["boxes"], "source": f["source"]}
                )
            if k % 1000 == 0:
                print(split, k, len(frames), flush=True)
        json.dump(det, open(os.path.join(args.pack_dir, f"det_{split}.json"), "w"))
        pickle.dump(crops, open(os.path.join(args.pack_dir, f"cls_{split}.pkl"), "wb"))
        print(
            split, "det frames", len(det), "crops", len(crops), Counter(c["source"] for c in crops)
        )


if __name__ == "__main__":
    main()
