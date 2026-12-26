"""Dataset audit for the Phase 1 feasibility gate.

Reads the downloaded annotations and writes class distributions and native
bounding-box size percentiles to benchmarks/results/phase1_dataset_audit.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np
import yaml

OLV2_ATTRIBUTE = {
    0: "unknown",
    1: "red",
    2: "green",
    3: "yellow",
    4: "go_straight",
    5: "turn_left",
    6: "turn_right",
    7: "no_left_turn",
    8: "no_right_turn",
    9: "u_turn",
    10: "no_u_turn",
    11: "slight_left",
    12: "slight_right",
}

LISA_CLASSES = ["go", "goForward", "goLeft", "stop", "stopLeft", "warning", "warningLeft"]


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=float)
    out = {"count": int(arr.size)}
    for p in (10, 25, 50, 75, 90):
        out[f"p{p}"] = round(float(np.percentile(arr, p)), 2)
    out["min"] = round(float(arr.min()), 2)
    out["max"] = round(float(arr.max()), 2)
    return out


def size_summary(boxes: list[tuple[float, float]]) -> dict:
    return {
        "width_px": percentiles([w for w, _ in boxes]),
        "height_px": percentiles([h for _, h in boxes]),
        "area_px2": percentiles([w * h for w, h in boxes]),
        "shorter_side_px": percentiles([min(w, h) for w, h in boxes]),
    }


def audit_openlane(olv2_root: str, av2_root: str, split_manifest: str) -> dict:
    manifest = json.load(open(split_manifest))
    split_of = {s["segment_id"]: s["split"] for s in manifest["segments"]}
    result: dict = {"splits": {}}
    attr_all = Counter()
    cat_all = Counter()
    boxes_all: list[tuple[float, float]] = []
    frames_all = 0
    frames_with_tl = 0
    links_all = 0
    aspect = []
    for split in ("train", "val", "heldout"):
        attrs = Counter()
        boxes = []
        frames = 0
        segments = [s for s, v in split_of.items() if v == split]
        for seg in segments:
            for f in sorted(glob.glob(os.path.join(olv2_root, "val", seg, "info", "*-ls.json"))):
                d = json.load(open(f))
                a = d["annotation"]
                frames += 1
                frames_all += 1
                tes = a["traffic_element"]
                tl_idx = []
                has_tl = False
                for i, t in enumerate(tes):
                    cat_all["traffic_light" if t["category"] == 1 else "road_sign"] += 1
                    if t["category"] != 1:
                        continue
                    has_tl = True
                    tl_idx.append(i)
                    name = OLV2_ATTRIBUTE[t["attribute"]]
                    attrs[name] += 1
                    attr_all[name] += 1
                    (x1, y1), (x2, y2) = t["points"]
                    w, h = abs(x2 - x1), abs(y2 - y1)
                    boxes.append((w, h))
                    boxes_all.append((w, h))
                    if w > 0:
                        aspect.append(h / w)
                frames_with_tl += has_tl
                topo = a["topology_lste"]
                links_all += sum(1 for row in topo for i in tl_idx if i < len(row) and row[i] == 1)
        result["splits"][split] = {
            "segments": len(segments),
            "location_clusters": len(
                {s["location_cluster"] for s in manifest["segments"] if s["split"] == split}
            ),
            "frames": frames,
            "traffic_lights": sum(attrs.values()),
            "traffic_light_attributes": dict(sorted(attrs.items())),
            "box_sizes": size_summary(boxes),
        }
    result["all"] = {
        "frames": frames_all,
        "frames_with_traffic_light": frames_with_tl,
        "traffic_elements_by_category": dict(cat_all),
        "traffic_light_attributes": dict(sorted(attr_all.items())),
        "box_sizes": size_summary(boxes_all),
        "height_over_width_ratio": percentiles(aspect),
        "lane_to_traffic_light_topology_links": links_all,
        "arrow_direction_labels": "none (attributes encode unknown, red, green, yellow)",
        "flashing_labels": "none",
    }
    return result


def bosch_shape(label: str) -> str:
    low = label.lower()
    if low == "off":
        return "off"
    if any(k in low for k in ("left", "right", "straight")):
        return "arrow"
    return "circular"


def audit_bosch(bosch_dir: str, image_root: str | None) -> dict:
    from PIL import Image

    out: dict = {}
    for name in ("train", "test", "additional_train"):
        path = os.path.join(bosch_dir, f"{name}.yaml")
        frames = yaml.safe_load(open(path))
        labels = Counter()
        shapes: dict[str, list[tuple[float, float]]] = {"circular": [], "arrow": [], "off": []}
        occluded = 0
        seqs = Counter()
        resolutions = Counter()
        missing = 0
        for fr in frames:
            seqs[os.path.dirname(fr["path"])] += 1
            if image_root:
                img = os.path.join(image_root, fr["path"].lstrip("./"))
                if os.path.exists(img):
                    resolutions[Image.open(img).size] += 1
                else:
                    missing += 1
            for b in fr["boxes"]:
                labels[b["label"]] += 1
                occluded += bool(b.get("occluded"))
                w = float(b["x_max"]) - float(b["x_min"])
                h = float(b["y_max"]) - float(b["y_min"])
                shapes[bosch_shape(b["label"])].append((w, h))
        out[name] = {
            "frames": len(frames),
            "frames_without_labels": sum(1 for fr in frames if not fr["boxes"]),
            "boxes": sum(labels.values()),
            "labels": dict(sorted(labels.items(), key=lambda kv: -kv[1])),
            "occluded_boxes": occluded,
            "recording_dirs": dict(seqs),
            "box_sizes_by_shape": {k: size_summary(v) for k, v in shapes.items()},
        }
        if image_root:
            out[name]["image_resolutions"] = {f"{w}x{h}": n for (w, h), n in resolutions.items()}
            out[name]["images_missing"] = missing
    return out


def audit_lisa(lisa_root: str) -> dict:
    from PIL import Image

    labels = Counter()
    sizes: dict[str, list[tuple[float, float]]] = {"circular_or_unspecified": [], "left_arrow": []}
    seqs = Counter()
    resolutions = Counter()
    images = sorted(glob.glob(os.path.join(lisa_root, "images", "val", "*", "*.jpg")))
    for img in images:
        stem = os.path.splitext(os.path.basename(img))[0]
        seqs[stem.split("--")[0]] += 1
        w_img, h_img = Image.open(img).size
        resolutions[(w_img, h_img)] += 1
        shard = os.path.basename(os.path.dirname(img))
        lab = os.path.join(lisa_root, "labels", "val", shard, stem + ".txt")
        if not os.path.exists(lab):
            continue
        for line in open(lab):
            p = line.split()
            if not p:
                continue
            cls = LISA_CLASSES[int(p[0])]
            labels[cls] += 1
            key = "left_arrow" if "Left" in cls else "circular_or_unspecified"
            sizes[key].append((float(p[3]) * w_img, float(p[4]) * h_img))
    return {
        "subset": "validation split, unofficial YOLO box export on Hugging Face",
        "frames": len(images),
        "sequences": dict(seqs),
        "image_resolutions": {f"{w}x{h}": n for (w, h), n in resolutions.items()},
        "labels": dict(sorted(labels.items(), key=lambda kv: -kv[1])),
        "box_sizes_by_shape": {k: size_summary(v) for k, v in sizes.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--bosch-dir", default="/workspace/mylight-data/bosch")
    ap.add_argument("--bosch-images", default=None)
    ap.add_argument("--lisa-root", default="/workspace/mylight-data/lisa/raw")
    ap.add_argument("--split", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--out", default="benchmarks/results/phase1_dataset_audit.json")
    args = ap.parse_args()

    result = {
        "openlane_v2_subset_a_val": audit_openlane(args.olv2_root, args.av2_root, args.split),
        "bosch_small_traffic_lights": audit_bosch(args.bosch_dir, args.bosch_images),
        "lisa_traffic_light": audit_lisa(args.lisa_root),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1)[:200])


if __name__ == "__main__":
    main()
