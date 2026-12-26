"""Restore exactly the prior mixed-domain evaluation frames from verified sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--parquet", type=Path, nargs="+", required=True)
    p.add_argument("--lisa", type=Path, nargs="+", required=True)
    a = p.parse_args()
    rows = sum([json.loads((a.pack / f"{g}.json").read_text()) for g in ("dev", "heldout")], [])
    dest = a.pack / "images"
    dest.mkdir(exist_ok=True)
    bdd = {r["image_id"]: r for r in rows if r["domain"] == "bdd"}
    for path in a.parquet:
        f = pq.ParquetFile(path)
        for i in range(f.num_row_groups):
            ids = f.read_row_group(i, columns=["image_id"])["image_id"].to_pylist()
            need = {
                j: bdd[x] for j, x in enumerate(ids) if x in bdd and bdd[x]["shard"] == path.name
            }
            if not need:
                continue
            data = f.read_row_group(i, columns=["image_bytes"])
            for j, r in need.items():
                img = data["image_bytes"][j].as_py()["bytes"]
                assert hashlib.sha256(img).hexdigest() == r["sha256"], r["path"]
                (dest / r["path"]).write_bytes(img)
    lisa = {r["path"].removeprefix("lisa-"): r for r in rows if r["domain"] == "lisa"}
    for path in a.lisa:
        with tarfile.open(path, "r|*") as t:
            for m in t:
                if m.isfile() and Path(m.name).name in lisa and "/images/" in m.name:
                    target = dest / lisa[Path(m.name).name]["path"]
                    if not target.exists():
                        target.write_bytes(t.extractfile(m).read())
    missing = [r["path"] for r in rows if not (dest / r["path"]).is_file()]
    assert not missing, missing[:10]
    print("Restored exact", len(rows), "frames; BDD hashes verified", flush=True)


if __name__ == "__main__":
    main()
