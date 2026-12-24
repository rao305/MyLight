"""Readers for the OpenLane-V2, Bosch and LISA traffic-light annotations.

Each reader returns frame dicts with ``src`` (image path), ``rel`` (package
path), ``boxes`` (xyxy pixels), ``labels`` (colour/shape/direction indices,
see :mod:`mylight.perception.labels`), ``source`` and ``group`` (the
recording, used to keep splits sequence-disjoint).

Split assignment for Bosch (recording bag) and LISA (video clip) is fixed here
and recorded in data/manifests/bosch_split.json and lisa_split.json.
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import yaml

from mylight.perception.labels import bosch_label, lisa_label, openlane_v2_label

BOSCH_SPLIT = {
    "test": ["2017-02-03-11-44-56_los_altos_mountain_view_traffic_lights_bag"],
    "val": ["2015-05-29-15-29-39_arastradero_traffic_light_loop_bag"],
}
LISA_SPLIT = {"test": ["dayClip8", "nightClip5"], "val": ["dayClip4", "nightClip1"]}


def olv2_frames(manifest: str, split: str, olv2_root: str, av2_root: str) -> list[dict]:
    m = json.load(open(manifest))
    out = []
    for seg in m["segments"]:
        if seg["split"] != split:
            continue
        for ts in seg["timestamps"]:
            info = json.load(
                open(os.path.join(olv2_root, "val", seg["segment_id"], "info", f"{ts}-ls.json"))
            )
            boxes, labels = [], []
            for t in info["annotation"]["traffic_element"]:
                if t["category"] != 1:
                    continue
                (x1, y1), (x2, y2) = t["points"]
                boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
                labels.append(openlane_v2_label(t["attribute"]).indices())
            img = os.path.join(
                av2_root, seg["av2_log_id"], "sensors", "cameras", "ring_front_center", f"{ts}.jpg"
            )
            out.append(
                {
                    "src": img,
                    "rel": f"olv2/{seg['segment_id']}_{ts}.jpg",
                    "boxes": boxes,
                    "labels": labels,
                    "source": "olv2",
                    "group": seg["segment_id"],
                }
            )
    return out


def bosch_frames(bosch_dir: str) -> dict[str, list[dict]]:
    data = yaml.load(open(os.path.join(bosch_dir, "train.yaml")), Loader=yaml.CSafeLoader)
    by_split = defaultdict(list)
    for f in data:
        bag = f["path"].split("/")[-2]
        split = next((s for s, bags in BOSCH_SPLIT.items() if bag in bags), "train")
        boxes, labels = [], []
        for b in f["boxes"]:
            boxes.append([b["x_min"], b["y_min"], b["x_max"], b["y_max"]])
            labels.append(bosch_label(b["label"]).indices())
        stem = os.path.splitext(os.path.basename(f["path"]))[0]
        by_split[split].append(
            {
                "src": os.path.join(bosch_dir, "extracted", f["path"]),
                "rel": f"bosch/{bag}/{stem}.jpg",
                "boxes": boxes,
                "labels": labels,
                "source": "bosch",
                "group": bag,
            }
        )
    return by_split


def lisa_frames(roots: list[str]) -> dict[str, list[dict]]:
    by_split = defaultdict(list)
    seen = set()
    for root in roots:
        for img in sorted(
            glob.glob(os.path.join(root, "data", "images", "*", "*", "*.jpg"))
        ) + sorted(glob.glob(os.path.join(root, "images", "*", "*", "*.jpg"))):
            stem = os.path.splitext(os.path.basename(img))[0]
            if stem in seen:
                continue
            parts = img.split(os.sep)
            lab = os.path.join(*parts[:-4], "labels", parts[-3], parts[-2], stem + ".txt")
            lab = os.sep + lab if img.startswith(os.sep) else lab
            if not os.path.exists(lab):
                continue
            seen.add(stem)
            clip = stem.split("--")[0]
            split = next((s for s, clips in LISA_SPLIT.items() if clip in clips), "train")
            rows = [line.split() for line in open(lab) if line.strip()]
            by_split[split].append(
                {
                    "src": img,
                    "rel": f"lisa/{stem}.jpg",
                    "yolo": rows,
                    "source": "lisa",
                    "group": clip,
                }
            )
    return by_split


def resolve_lisa(frame: dict, w: int, h: int) -> None:
    boxes, labels = [], []
    for r in frame.pop("yolo"):
        c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        labels.append(lisa_label(c).indices())
    frame["boxes"], frame["labels"] = boxes, labels
