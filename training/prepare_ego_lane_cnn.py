"""Build the image pack for the visual ego-lane classifier.

The training pool is every labelled ego-lane frame that is allowed for
training:

* the frozen OpenLane-V2 train and val splits (location-cluster disjoint from
  the frozen held-out split by construction),
* official subset_A train segments already pulled for the expanded training set,
* additional official subset_A train segments pulled here for more diverse
  STRAIGHT and shared-lane frames.

Every official segment is checked to be at least 150 m from every frozen
held-out trajectory and from every segment of the expanded evaluation slice.
Segments are grouped into location clusters by linking any two pool segments
whose trajectories pass within 150 m of each other; cross-validation folds are
built from these clusters, so no location appears on both sides of a fold.

Frames are resized to 288x384 (W x H, the ring_front_center aspect ratio) and
stored as JPEG so the pack is small enough to upload to a GPU pod.

Usage:
    python training/prepare_ego_lane_cnn.py --new-segments 90
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import random
import tarfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from mylight.association.ego_lane_model import INPUT_H, INPUT_W, resize_frame
from mylight.association.ego_query import build_ego_query

DEFAULT_DATA = "/workspace/mylight-data"
S3 = "https://s3.amazonaws.com/argoverse/datasets/av2/sensor/train"
MIN_DIST_M = 150.0


def min_dist(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min())


def fetch(job):
    url, dst = job
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    err = ""
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            if len(data) > 1000:
                with open(dst, "wb") as f:
                    f.write(data)
                return "ok"
        except Exception as e:  # noqa: BLE001 - retry any transport error
            err = str(e)
    return "fail:" + err


def write_pack_image(row: dict, output: str, size: tuple[int, int]) -> str:
    """Always regenerate a crop from its source; never reuse positional JPEGs.

    When the manifest changes, row 00001 can refer to another intersection.
    Reusing an earlier output silently attaches new labels to old pixels.
    """
    img = cv2.imread(row["image"])
    if img is None:
        raise ValueError(f"unreadable source image: {row['image']}")
    if not cv2.imwrite(output, resize_frame(img, size), [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write image {output}")
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-segments", type=int, default=90)
    ap.add_argument("--data-root", default=DEFAULT_DATA)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, default=[INPUT_W, INPUT_H], metavar=("W", "H"))
    args = ap.parse_args()
    DATA = args.data_root
    EGO = f"{DATA}/ego_lane"
    args.out = args.out or f"{DATA}/ego_lane_cnn"

    manifest = json.load(open("data/manifests/openlane_v2_subset_a_val_split.json"))
    split_of = {str(s["segment_id"]): s["split"] for s in manifest["segments"]}
    val_geo = {str(g["segment"]): g for g in json.load(open(f"{DATA}/olv2_val_seg_geo.json"))}
    held_geo = [g for s, g in val_geo.items() if split_of[s] == "heldout"]
    off_geo = {r["segment_id"]: r for r in json.load(open(f"{EGO}/official_train_geo.json"))}
    off_lab = {r["segment_id"]: r for r in json.load(open(f"{EGO}/official_train_labels.json"))}
    extra_split = json.load(open(f"{EGO}/extra_split.json"))
    eval_slice = list(extra_split["eval"])

    def d_held(xy, city):
        ds = [min_dist(xy, g["pts"]) for g in held_geo if g["city"] == city]
        return min(ds) if ds else 1e9

    def d_eval(xy, city):
        ds = [min_dist(xy, off_geo[e]["xy"]) for e in eval_slice if off_geo[e]["city"] == city]
        return min(ds) if ds else 1e9

    rows = []
    # Frozen train and val records (images already on disk).
    with open(f"{DATA}/p4/association_records.pkl", "rb") as f:
        frozen = pickle.load(f)
    for r in frozen:
        if r["split"] not in ("train", "val"):
            continue
        rows.append(
            {
                "source": "frozen_" + r["split"],
                "segment_id": "v" + str(r["segment_id"]),
                "timestamp": str(r["timestamp"]),
                "image": r["image"],
                "movement": r["movement"],
                "gt_color": r["gt_color"],
            }
        )
    # Official train segments pulled earlier.
    with open(f"{EGO}/extra_records.pkl", "rb") as f:
        extra = pickle.load(f)
    for r in extra:
        if r["split"] != "extra_train":
            continue
        rows.append(
            {
                "source": "official_train",
                "segment_id": "t" + r["segment_id"],
                "timestamp": str(r["timestamp"]),
                "image": r["image"],
                "movement": r["movement"],
                "gt_color": r["gt_color"],
            }
        )
    have = {r["segment_id"][1:] for r in rows if r["source"] == "official_train"}

    # New official train segments: far from held-out and the evaluation slice.
    cand = []
    for s, g in off_geo.items():
        if s in have or s in eval_slice:
            continue
        c = off_lab[s]["counts"]
        if not (c.get("STRAIGHT", 0) + c.get("UNKNOWN", 0) + c.get("LEFT", 0) + c.get("RIGHT", 0)):
            continue
        if d_held(g["xy"], g["city"]) < MIN_DIST_M or d_eval(g["xy"], g["city"]) < MIN_DIST_M:
            continue
        cand.append(s)
    by_city = defaultdict(list)
    for s in sorted(cand):
        by_city[off_geo[s]["city"]].append(s)
    rng = random.Random(args.seed)
    for v in by_city.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < args.new_segments and any(by_city.values()):
        for city in sorted(by_city):
            if by_city[city] and len(picked) < args.new_segments:
                picked.append(by_city[city].pop())
    print(
        "new candidates",
        len(cand),
        "picked",
        len(picked),
        Counter(off_geo[s]["city"] for s in picked),
    )

    jobs, new_rows = [], []
    for s in picked:
        lab = off_lab[s]
        for f in sorted(glob.glob(f"{DATA}/olv2_info_ls/train/{s}/info/*-ls.json")):
            info = json.load(open(f))
            q = build_ego_query(info["annotation"])
            if q is None:
                continue
            ts = str(info["timestamp"])
            dst = f"{EGO}/extra_images/{s}/{ts}.jpg"
            jobs.append((f"{S3}/{lab['log']}/sensors/cameras/ring_front_center/{ts}.jpg", dst))
            new_rows.append(
                {
                    "source": "official_train_new",
                    "segment_id": "t" + s,
                    "timestamp": ts,
                    "image": dst,
                    "movement": q.movement,
                    "gt_color": q.gt_color,
                }
            )
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(fetch, jobs))
    print("downloads", Counter(x if not x.startswith("fail") else "fail" for x in res))
    ok = {dst for (_, dst), x in zip(jobs, res, strict=True) if not x.startswith("fail")}
    rows += [r for r in new_rows if r["image"] in ok]

    # Geometry for every pool segment, and the disjointness audit.
    geo = {}
    for r in rows:
        sid = r["segment_id"]
        if sid in geo:
            continue
        if sid[0] == "v":
            g = val_geo[sid[1:]]
            geo[sid] = (g["city"], g["pts"])
        else:
            g = off_geo[sid[1:]]
            geo[sid] = (g["city"], g["xy"])
    audit = {}
    for sid, (city, xy) in geo.items():
        audit[sid] = {"d_heldout_m": d_held(xy, city), "d_eval_slice_m": d_eval(xy, city)}
    worst_held = min(a["d_heldout_m"] for a in audit.values())
    worst_eval = min(a["d_eval_slice_m"] for a in audit.values())
    print(f"min distance to held-out {worst_held:.0f} m, to eval slice {worst_eval:.0f} m")
    assert worst_held >= MIN_DIST_M and worst_eval >= MIN_DIST_M, "pool leaks into evaluation"

    # 150 m location clusters over the pool (union-find).
    segs = sorted(geo)
    parent = {s: s for s in segs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    frozen_cluster = {str(s["segment_id"]): s["location_cluster"] for s in manifest["segments"]}
    first = {}
    for s in segs:
        if s[0] == "v":
            c = frozen_cluster[s[1:]]
            if c in first:
                parent[find(s)] = find(first[c])
            else:
                first[c] = s
    for i, a in enumerate(segs):
        for b in segs[i + 1 :]:
            if geo[a][0] != geo[b][0] or find(a) == find(b):
                continue
            if min_dist(geo[a][1], geo[b][1]) < MIN_DIST_M:
                parent[find(b)] = find(a)
    cluster = {s: find(s) for s in segs}

    os.makedirs(f"{args.out}/images", exist_ok=True)
    rows.sort(key=lambda r: (r["segment_id"], r["timestamp"]))

    def write(i_r):
        i, r = i_r
        dst = f"{args.out}/images/{i:05d}.jpg"
        return write_pack_image(r, dst, tuple(args.size))

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(write, enumerate(rows)))
    pack = []
    for i, r in enumerate(rows):
        pack.append(
            {
                "file": f"images/{i:05d}.jpg",
                "segment_id": r["segment_id"],
                "timestamp": r["timestamp"],
                "source": r["source"],
                "movement": r["movement"],
                "cluster": cluster[r["segment_id"]],
            }
        )
    seg_cls = defaultdict(set)
    for p in pack:
        seg_cls[p["movement"]].add(p["segment_id"])
    summary = {
        "input_size_wh": list(args.size),
        "frames": len(pack),
        "segments": len({p["segment_id"] for p in pack}),
        "location_clusters": len({p["cluster"] for p in pack}),
        "frames_per_class": dict(Counter(p["movement"] for p in pack)),
        "segments_per_class": {k: len(v) for k, v in seg_cls.items()},
        "frames_per_source": dict(Counter(p["source"] for p in pack)),
        "new_segments_pulled": len(picked),
        "min_distance_to_heldout_m": round(worst_held, 1),
        "min_distance_to_eval_slice_m": round(worst_eval, 1),
        "note": "Pool excludes the frozen held-out split and the expanded evaluation slice; "
        "every pool segment is at least 150 m from both.",
    }
    json.dump({"summary": summary, "rows": pack}, open(f"{args.out}/pack.json", "w"))
    with tarfile.open(f"{args.out}.tar", "w") as tf:
        tf.add(f"{args.out}/pack.json", arcname="pack/pack.json")
        for row in pack:
            tf.add(f"{args.out}/{row['file']}", arcname=f"pack/{row['file']}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
