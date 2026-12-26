"""Audit a research-only intersection manifest; refuse unreviewed training data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MOVEMENTS = {"LEFT", "RIGHT", "STRAIGHT", "SHARED", "UNKNOWN"}
SPLITS = {"train", "val", "heldout"}


def audit(rows: list[dict]) -> dict:
    ids = set()
    hashes = set()
    groups: dict[str, str] = {}
    accepted = Counter()
    sites: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        if row["id"] in ids or row["image_sha256"] in hashes:
            raise ValueError("Duplicate frame identity or image")
        ids.add(row["id"])
        hashes.add(row["image_sha256"])
        movement = row.get("verified_movement")
        group = row.get("location_cluster")
        split = row.get("split")
        if movement is None:
            if split is not None:
                raise ValueError("Unverified row assigned to a split")
            continue
        if (
            movement not in MOVEMENTS
            or not group
            or split not in SPLITS
            or not row.get("evidence")
            or not row.get("reviewer_verified")
        ):
            raise ValueError("Verified label requires evidence, reviewer, location and split")
        if group in groups and groups[group] != split:
            raise ValueError("Location cluster leaks across splits")
        groups[group] = split
        accepted[(split, movement)] += 1
        sites.setdefault((split, movement), set()).add(group)
    return {
        "candidates": len(rows),
        "review_status": dict(Counter(r["status"] for r in rows)),
        "verified_labels": sum(accepted.values()),
        "eligible_by_split_movement": {
            f"{s}/{m}": {"frames": n, "locations": len(sites[s, m])}
            for (s, m), n in sorted(accepted.items())
        },
        "training_ready": all(
            len(sites.get(("train", m), set())) >= 100
            and len(sites.get(("heldout", m), set())) >= 30
            for m in ("LEFT", "RIGHT")
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = audit(json.loads(args.manifest.read_text())["selected"])
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
