"""Render the Phase 1 arrow-resolvability contact sheet.

Each tile shows a signal crop at native resolution (1x, nearest neighbour) next
to the same crop enlarged 4x, labelled with dataset, annotated class and native
box size. Crops come from the downloaded datasets and are not committed because
the dataset licenses restrict redistribution.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import yaml

CELL_W, CELL_H = 480, 380
ZOOM = 4


def crop_around(img, cx, cy, w, h, context=0.25):
    half_w = w * (0.5 + context) + 2
    half_h = h * (0.5 + context) + 2
    x1, y1 = int(round(cx - half_w)), int(round(cy - half_h))
    x2, y2 = int(round(cx + half_w)), int(round(cy + half_h))
    H, W = img.shape[:2]
    pad = cv2.copyMakeBorder(img, H, H, W, W, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    return pad[y1 + H : y2 + H, x1 + W : x2 + W]


def fit(img, max_w, max_h, scale):
    h, w = img.shape[:2]
    s = min(scale, max_w / w, max_h / h)
    if s == 1:
        return img.copy()
    interp = cv2.INTER_NEAREST if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=interp)


def paste_center(canvas, img, x0, y0, w, h):
    ih, iw = img.shape[:2]
    y = y0 + (h - ih) // 2
    x = x0 + (w - iw) // 2
    canvas[y : y + ih, x : x + iw] = img


def tile(crop, lines):
    t = np.full((CELL_H, CELL_W, 3), 24, np.uint8)
    native = fit(crop, 96, 320, 1)
    zoom = fit(crop, 372, 320, ZOOM)
    paste_center(t, native, 4, 54, 96, 320)
    paste_center(t, zoom, 104, 54, 372, 320)
    cv2.putText(t, "1x", (6, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    factor = zoom.shape[0] / crop.shape[0]
    shown = "4x" if factor > 3.8 else f"{factor:.1f}x (fit)"
    cv2.putText(t, shown, (106, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    for i, line in enumerate(lines):
        cv2.putText(t, line, (5, 15 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.rectangle(t, (0, 0), (CELL_W - 1, CELL_H - 1), (90, 90, 90), 1)
    return t


def bosch_samples(bosch_dir, picks):
    frames = yaml.safe_load(open(os.path.join(bosch_dir, "train.yaml")))
    pool = []
    for fr in frames:
        for b in fr["boxes"]:
            pool.append((fr["path"], b))
    out = []
    for label, target_w in picks:
        cands = [(p, b) for p, b in pool if b["label"] == label]
        p, b = min(cands, key=lambda pb: abs((pb[1]["x_max"] - pb[1]["x_min"]) - target_w))
        img = cv2.imread(os.path.join(bosch_dir, "extracted", p.lstrip("./")))
        w, h = b["x_max"] - b["x_min"], b["y_max"] - b["y_min"]
        c = crop_around(img, (b["x_min"] + b["x_max"]) / 2, (b["y_min"] + b["y_max"]) / 2, w, h)
        out.append((c, ["Bosch TL", f"{label}", f"{w:.0f}x{h:.0f} px"]))
    return out


def olv2_samples(olv2_root, av2_root, picks):
    mapping = {}
    for seg_dir in os.listdir(os.path.join(olv2_root, "val")):
        f = sorted(os.listdir(os.path.join(olv2_root, "val", seg_dir, "info")))[0]
        d = json.load(open(os.path.join(olv2_root, "val", seg_dir, "info", f)))
        mapping[seg_dir] = d["meta_data"]["source_id"]
    names = {0: "unknown", 1: "red", 2: "green", 3: "yellow"}
    out = []
    for seg, ts, tl_id, visual in picks:
        d = json.load(open(os.path.join(olv2_root, "val", seg, "info", f"{ts}-ls.json")))
        t = [t for t in d["annotation"]["traffic_element"] if t["id"] == tl_id][0]
        (x1, y1), (x2, y2) = t["points"]
        w, h = abs(x2 - x1), abs(y2 - y1)
        img = cv2.imread(
            os.path.join(
                av2_root, mapping[seg], "sensors", "cameras", "ring_front_center", f"{ts}.jpg"
            )
        )
        c = crop_around(img, (x1 + x2) / 2, (y1 + y2) / 2, w, h)
        out.append(
            (c, ["OpenLane-V2 A", f"{names[t['attribute']]} / {visual}", f"{w:.0f}x{h:.0f} px"])
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bosch-dir", default="/workspace/mylight-data/bosch")
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--av2-root", default="/workspace/edgemine-av/data/av2/val")
    ap.add_argument("--samples", default="training/contact_sheet_samples.json")
    ap.add_argument("--out", default="/workspace/mylight-brief/phase1_arrow_resolvability.png")
    ap.add_argument("--cols", type=int, default=6)
    args = ap.parse_args()

    spec = json.load(open(args.samples))
    samples = bosch_samples(args.bosch_dir, spec["bosch"]) + olv2_samples(
        args.olv2_root, args.av2_root, spec["openlane_v2"]
    )
    tiles = [tile(c, lines) for c, lines in samples]
    cols = args.cols
    while len(tiles) % cols:
        tiles.append(np.full((CELL_H, CELL_W, 3), 24, np.uint8))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    header = np.full((34, sheet.shape[1], 3), 24, np.uint8)
    cv2.putText(
        header,
        "Phase 1 arrow resolvability: native 1x crop (left) and 4x nearest-neighbour zoom (right)",
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    cv2.imwrite(args.out, np.vstack([header, sheet]))
    print(args.out, len(tiles))


if __name__ == "__main__":
    main()
