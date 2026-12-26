"""Build the frozen intersection-disjoint split for OpenLane-V2 subset A (val).

OpenLane-V2 segment ids map to Argoverse 2 logs. Several logs were recorded on
the same streets, so segments are grouped into location clusters: two segments in
the same city belong to one cluster when any pair of ego poses is closer than
--radius metres in city coordinates. Whole clusters are assigned to train,
val or heldout, which keeps logs and nearby intersections from crossing splits.

Usage:
    python training/build_split.py --olv2-root /workspace/mylight-data/olv2_info_ls \
        --av2-root /workspace/edgemine-av/data/av2/val
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re

import numpy as np


def segment_geometry(olv2_root: str, av2_root: str) -> list[dict]:
    rows = []
    for seg_dir in sorted(glob.glob(os.path.join(olv2_root, "val", "*"))):
        seg = os.path.basename(seg_dir)
        infos = sorted(glob.glob(os.path.join(seg_dir, "info", "*-ls.json")))
        if not infos:
            continue
        first = json.load(open(infos[0]))
        log = first["meta_data"]["source_id"]
        base = os.path.join(av2_root, log, "map")
        sim = json.load(open(glob.glob(os.path.join(base, "*img_Sim2_city.json"))[0]))
        archive = glob.glob(os.path.join(base, "log_map_archive*"))[0]
        city = re.search(r"____([A-Z]+)_city", archive).group(1)
        rot = np.array(sim["R"]).reshape(2, 2)
        trans = np.array(sim["t"])
        scale = sim["s"]
        pts = []
        timestamps = []
        for f in infos:
            d = json.load(open(f))
            p = np.array(d["pose"]["translation"][:2])
            pts.append((p * scale) @ rot.T + trans)
            timestamps.append(str(d["timestamp"]))
        rows.append(
            {
                "segment_id": seg,
                "av2_log_id": log,
                "city": city,
                "timestamps": timestamps,
                "city_xy": np.array(pts),
            }
        )
    return rows


def cluster_segments(rows: list[dict], radius: float) -> list[int]:
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["city"] != rows[j]["city"]:
                continue
            a, b = rows[i]["city_xy"], rows[j]["city_xy"]
            d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min()
            if d < radius:
                parent[find(i)] = find(j)
    roots = {}
    labels = []
    for i in range(len(rows)):
        r = find(i)
        roots.setdefault(r, len(roots))
        labels.append(roots[r])
    return labels


def assign_clusters(rows: list[dict], labels: list[int], seed: int, fractions: dict) -> dict:
    clusters: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        clusters.setdefault(c, []).append(i)
    order = sorted(clusters)
    random.Random(seed).shuffle(order)
    total = len(rows)
    targets = {k: v * total for k, v in fractions.items()}
    counts = dict.fromkeys(fractions, 0)
    assignment = {}
    # Largest clusters first keeps the proportions close to the targets.
    for c in sorted(order, key=lambda c: -len(clusters[c])):
        split = max(fractions, key=lambda k: (targets[k] - counts[k]) / targets[k])
        assignment[c] = split
        counts[split] += len(clusters[c])
    return assignment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--olv2-root", required=True)
    ap.add_argument("--av2-root", required=True)
    ap.add_argument("--radius", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="data/manifests/openlane_v2_subset_a_val_split.json")
    args = ap.parse_args()

    rows = segment_geometry(args.olv2_root, args.av2_root)
    labels = cluster_segments(rows, args.radius)
    fractions = {"train": 0.6, "val": 0.2, "heldout": 0.2}
    assignment = assign_clusters(rows, labels, args.seed, fractions)

    segments = []
    for i, r in enumerate(rows):
        segments.append(
            {
                "segment_id": r["segment_id"],
                "av2_log_id": r["av2_log_id"],
                "city": r["city"],
                "location_cluster": f"{r['city']}_{labels[i]:03d}",
                "split": assignment[labels[i]],
                "frames": len(r["timestamps"]),
                "timestamps": r["timestamps"],
            }
        )
    manifest = {
        "dataset": "OpenLane-V2 subset_A (Map Element Bucket annotations), official val split",
        "images": "Argoverse 2 sensor ring_front_center, 1550x2048",
        "grouping": (
            "location clusters: segments in the same city whose ego trajectories come within "
            f"{args.radius:g} m (city coordinates) are grouped and kept in one split"
        ),
        "cluster_radius_m": args.radius,
        "seed": args.seed,
        "target_fractions": fractions,
        "segments": segments,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(manifest, fh, indent=1)
    for split in fractions:
        segs = [s for s in segments if s["split"] == split]
        print(
            split,
            "segments",
            len(segs),
            "clusters",
            len({s["location_cluster"] for s in segs}),
            "frames",
            sum(s["frames"] for s in segs),
        )


if __name__ == "__main__":
    main()
