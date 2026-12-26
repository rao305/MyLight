"""Select BDD100K train/development/holdout frames from local enriched parquet.

The official train split is used for fitting; the official validation split is
divided by image-ID prefix into development and untouched pilot evaluation.
This is a split-aware domain-adaptation pilot, not geographic independence or a
score for the full BDD benchmark. Never use it for live driving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

COLUMNS = [
    "image_id",
    "split",
    "width",
    "height",
    "scene",
    "timeofday",
    "ann_categories",
    "ann_bboxes",
    "is_duplicate",
]


def pick(rows: list[dict], excluded: set[str], seed: int, per_split: dict) -> list[dict]:
    rng = random.Random(seed)
    seen = set()
    buckets: dict[tuple[str, str], list] = {}
    for r in rows:
        ident = r["image_id"]
        if (
            ident in seen
            or ident in excluded
            or r["is_duplicate"]
            or r["scene"] != "city street"
            or r["timeofday"] not in ("night", "daytime")
            or r["width"] != 1280
            or r["height"] != 720
        ):
            continue
        seen.add(ident)
        if r["split"] == "train":
            group = "train"
        elif r["split"] in ("val", "validation"):
            # Prefix may group related clips. It is not a proven location ID.
            v = hashlib.sha256(ident.split("-")[0].encode()).digest()[0] % 2
            group = "dev" if v == 0 else "heldout"
        else:
            continue
        boxes = []
        for category, box in zip(r["ann_categories"], r["ann_bboxes"], strict=True):
            if category != "traffic light":
                continue
            x1, y1, x2, y2 = map(float, box)
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(r["width"], x2), min(r["height"], y2)
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                boxes.append([x1, y1, x2, y2])
        r = {**r, "boxes": boxes, "group": group}
        buckets.setdefault((group, r["timeofday"]), []).append(r)
    selected = []
    for (group, _tod), pool in sorted(buckets.items()):
        rng.shuffle(pool)
        count = per_split[group] // 2
        positives = [r for r in pool if r["boxes"]]
        negatives = [r for r in pool if not r["boxes"]]
        selected += positives[: int(count * 0.85)] + negatives[: count - int(count * 0.85)]
    return selected


def main() -> None:
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--parquet", nargs="+", type=Path, required=True)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=1200)
    p.add_argument("--dev", type=int, default=200)
    p.add_argument("--heldout", type=int, default=200)
    a = p.parse_args()
    old = json.loads(a.exclude.read_text())["selected"]
    excluded = {Path(r["path"]).stem for r in old}
    excluded_prefixes = {r["image_id"].split("-")[0] for r in old if "image_id" in r}
    # Only metadata is read for sampling; read image row groups for selected IDs.
    rows = []
    for path in sorted(a.parquet):
        tab = pq.read_table(path, columns=COLUMNS)
        rows.extend(
            {**r, "shard": path.name}
            for r in tab.to_pylist()
            if r["split"] == "train" or r["image_id"].split("-")[0] not in excluded_prefixes
        )
    selected = pick(
        rows,
        excluded,
        305,
        {
            "train": a.train,
            "dev": a.dev,
            "heldout": a.heldout,
        },
    )
    counts = Counter((r["group"], r["timeofday"]) for r in selected)
    print("Selected", counts, flush=True)
    if any(counts[g, t] < 20 for g in ("train", "dev", "heldout") for t in ("daytime", "night")):
        raise ValueError("Insufficient split coverage")
    images = a.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    by_id = {r["image_id"]: r for r in selected}
    hashes = set()
    entries = {"train": [], "dev": [], "heldout": []}
    for path in sorted(a.parquet):
        pf = pq.ParquetFile(path)
        for i in range(pf.num_row_groups):
            id_table = pf.read_row_group(i, columns=["image_id"])
            ids = id_table["image_id"].to_pylist()
            needed = {
                j
                for j, ident in enumerate(ids)
                if ident in by_id and by_id[ident]["shard"] == path.name
            }
            if not needed:
                continue
            table = pf.read_row_group(i, columns=["image_bytes"])
            for j in sorted(needed):
                ident = ids[j]
                r = by_id[ident]
                data = table["image_bytes"][j].as_py()["bytes"]
                sha = hashlib.sha256(data).hexdigest()
                if sha in hashes:
                    continue
                hashes.add(sha)
                name = ident + ".jpg"
                (images / name).write_bytes(data)
                entries[r["group"]].append(
                    {
                        "path": name,
                        "source": "bdd",
                        "image_id": ident,
                        "source_split": r["split"],
                        "timeofday": r["timeofday"],
                        "boxes": r["boxes"],
                        "sha256": sha,
                        "shard": path.name,
                    }
                )
    ids = {g: {r["image_id"] for r in rs} for g, rs in entries.items()}
    assert not ids["train"] & ids["dev"] and not ids["train"] & ids["heldout"]
    assert not ids["dev"] & ids["heldout"]
    for group, rs in entries.items():
        (a.out / f"{group}.json").write_text(json.dumps(rs, indent=2))
    print("Verified image counts", {g: len(rs) for g, rs in entries.items()}, flush=True)


if __name__ == "__main__":
    main()
