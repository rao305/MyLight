"""Create a mixed BDD/LISA research pack without training on LISA eval clips."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from mylight.datasets import lisa_frames, resolve_lisa


def evenly_spaced(rows, n):
    return [rows[i] for i in np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bdd-pack", type=Path, required=True)
    p.add_argument("--lisa-train", required=True)
    p.add_argument("--lisa-test", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "images").mkdir(exist_ok=True)
    train = lisa_frames([a.lisa_train])
    test = lisa_frames([a.lisa_test])
    for g, source in (("train", train["train"]), ("dev", train["val"]), ("heldout", test["test"])):
        rows = json.loads((a.bdd_pack / f"{g}.json").read_text())
        for r in rows:
            name = "bdd-" + r["path"]
            shutil.copyfile(a.bdd_pack / "images" / r["path"], a.out / "images" / name)
            r["path"] = name
            r["domain"] = "bdd"
        clips = defaultdict(list)
        for r in source:
            clips[r["group"]].append(r)
        for clip, seq in sorted(clips.items()):
            for r in evenly_spaced(seq, 200 if g == "train" else 100):
                image = cv2.imread(r["src"])
                h, w = image.shape[:2]
                resolve_lisa(r, w, h)
                name = "lisa-" + Path(r["rel"]).name
                shutil.copyfile(r["src"], a.out / "images" / name)
                rows.append(
                    {
                        "path": name,
                        "source": "lisa",
                        "domain": "lisa",
                        "group": clip,
                        "timeofday": "night" if clip.startswith("night") else "daytime",
                        "boxes": r["boxes"],
                        "source_split": g,
                    }
                )
        (a.out / f"{g}.json").write_text(json.dumps(rows))
        print(g, len(rows), "LISA", sum(r["domain"] == "lisa" for r in rows), flush=True)


if __name__ == "__main__":
    main()
