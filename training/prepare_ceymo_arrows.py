"""Prepare the original CeyMo road-marking corpus for offline arrow localization."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ARROWS = {
    "LA": "left_arrow",
    "RA": "right_arrow",
    "SA": "straight_arrow",
    "SLA": "straight_left_arrow",
    "SRA": "straight_right_arrow",
}


def group_id(name):
    return re.sub(r"[A-Za-z]+$", "", Path(name).stem)


def annotation_names(path):
    with zipfile.ZipFile(path) as z:
        return sorted(n for n in z.namelist() if "/bbox_annotations/" in n and n.endswith(".xml"))


def prepare(archives: Path, out: Path):
    train, test = archives / "train.zip", archives / "test.zip"
    train_names, test_names = annotation_names(train), annotation_names(test)
    overlap = {group_id(n) for n in train_names} & {group_id(n) for n in test_names}
    train_names = [n for n in train_names if group_id(n) not in overlap]
    groups = sorted({group_id(n) for n in train_names})
    random.Random(305).shuffle(groups)
    val_groups = set(groups[: round(len(groups) * 0.15)])
    dev_names = [n for n in train_names if group_id(n) in val_groups]
    train_names = [n for n in train_names if group_id(n) not in val_groups]
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen = {}
    counts = {}
    for split, archive, names in (
        ("train", train, train_names),
        ("dev", train, dev_names),
        ("heldout", test, test_names),
    ):
        rows = []
        with zipfile.ZipFile(archive) as z:
            for name in names:
                xml = ET.fromstring(z.read(name))
                raw = z.read(name.split("/")[0] + "/images/" + xml.findtext("filename"))
                sha = hashlib.sha256(raw).hexdigest()
                if sha in seen and seen[sha] != split:
                    raise ValueError("Duplicate image across splits")
                seen[sha] = split
                dest = split + "-" + Path(xml.findtext("filename")).name
                (out / "images" / dest).write_bytes(raw)
                width, height = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
                boxes, labels = [], []
                for obj in xml.findall("object"):
                    cat = ARROWS.get(obj.findtext("name"))
                    if cat is None:
                        continue
                    b = obj.find("bndbox")
                    x1, y1, x2, y2 = [
                        float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
                    if min(box[2] - box[0], box[3] - box[1]) < 5:
                        continue
                    boxes.append(box)
                    labels.append(cat)
                rows.append(
                    {
                        "path": dest,
                        "source": "ceymo",
                        "group": group_id(name),
                        "boxes": boxes,
                        "labels": labels,
                        "sha256": sha,
                        "scenario": xml.findtext("category"),
                    }
                )
        (out / f"{split}.json").write_text(json.dumps(rows, indent=2))
        counts[split] = {"images": len(rows), "arrows": sum(len(r["boxes"]) for r in rows)}
    report = {
        "source": "Original CeyMo publisher archives",
        "excluded_filename_groups": sorted(overlap),
        "split_scope": "grouped by numeric filename stem; not verified geographic independence",
        "counts": counts,
        "archives_sha256": {
            p.name: hashlib.file_digest(p.open("rb"), "sha256").hexdigest() for p in (train, test)
        },
    }
    (out / "data_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    prepare(a.archives, a.out)
