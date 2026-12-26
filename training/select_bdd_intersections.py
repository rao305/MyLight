"""Screen BDD100K image metadata for possible intersection annotations.

This does not infer ego-lane movement or label an intersection. The result is
a deterministic review queue, not an independently verified train/test set.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def tag(row: dict, key: str) -> str:
    return (row.get(key) or {}).get("label", "unknown")


def select(samples: list[dict], seed: int = 305) -> dict:
    candidates = []
    for row in samples:
        if tag(row, "scene") != "city street":
            continue
        lights = [
            d
            for d in (row.get("detections") or {}).get("detections", [])
            if d.get("label") == "traffic light"
            and not d.get("occluded")
            and not d.get("truncated")
        ]
        colors = {d.get("trafficLightColor") for d in lights} & {"G", "R", "Y"}
        width = row.get("metadata", {}).get("width", 1280)
        if len(lights) < 2 or not colors or max(d["bounding_box"][2] * width for d in lights) < 10:
            continue
        candidates.append(
            {
                "path": row["filepath"],
                "time": tag(row, "timeofday"),
                "weather": tag(row, "weather"),
                "colors": sorted(colors),
                "n_lights": len(lights),
                "status": "unreviewed",
            }
        )
    random.Random(seed).shuffle(candidates)
    selected = []
    for time, n in [("daytime", 32), ("night", 16)]:
        pool = [r for r in candidates if r["time"] == time]
        mixed = [r for r in pool if {"G", "R"} <= set(r["colors"])]
        single = [r for r in pool if {"G", "R"} - set(r["colors"])]
        selected += mixed[: n // 2] + single[: n - n // 2]
    for i, row in enumerate(selected):
        row["id"] = f"bdd{i:03d}"
    return {
        "metadata_rows": len(samples),
        "eligible": len(candidates),
        "eligible_by_time": dict(Counter(r["time"] for r in candidates)),
        "selected": selected,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("metadata", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = select(json.loads(args.metadata.read_text())["samples"])
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
