"""Write a --lane-context JSON for one OpenLane-V2 segment.

For every frame with an ego-lane query, projects the ego lane and the intended
connector into the front camera (see mylight.association.features) and stores
the pixel x coordinates keyed by image file name. Lane-to-signal topology is not
written.

Usage:
    python examples/make_lane_context.py --segment 10026 --movement LEFT --out lane.json
"""

from __future__ import annotations

import argparse
import json
import os

from mylight.association.ego_query import build_ego_query
from mylight.association.features import lane_context_from_query


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True)
    ap.add_argument("--movement", default="LEFT")
    ap.add_argument("--olv2-root", default="/workspace/mylight-data/olv2_info_ls")
    ap.add_argument("--manifest", default="data/manifests/openlane_v2_subset_a_val_split.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.load(open(args.manifest))
    seg = next(s for s in manifest["segments"] if s["segment_id"] == args.segment)
    out = {}
    for ts in seg["timestamps"]:
        path = os.path.join(args.olv2_root, "val", args.segment, "info", f"{ts}-ls.json")
        info = json.load(open(path))
        q = build_ego_query(info["annotation"])
        if q is None:
            continue
        lane = lane_context_from_query(q, info["sensor"]["ring_front_center"], args.movement)
        if lane.has_lane:
            out[f"{ts}.jpg"] = vars(lane)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(out)} frames with lane geometry -> {args.out}")


if __name__ == "__main__":
    main()
