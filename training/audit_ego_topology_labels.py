"""Recompute released development pack labels from original lane annotations.

Only rows with a matching original annotation are considered. The old pack is
immutable. A strict new manifest may abstain where connectors are absent, while
the historical labels and fold mapping remain available for paired evaluation.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

from mylight.association.ego_query import build_ego_query


def audit(pack: dict, info_tar: Path) -> dict:
    rows = pack["rows"]
    wanted = {
        ("train" if r["segment_id"][0] == "t" else "val", r["segment_id"][1:], r["timestamp"]): r
        for r in rows
    }
    transitions = Counter()
    legacy = Counter()
    changes = []
    matched = 0
    with tarfile.open(info_tar) as f:
        for m in f:
            p = m.name.split("/")
            if len(p) != 4 or p[2] != "info" or not p[-1].endswith("-ls.json"):
                continue
            k = (p[0], p[1], p[-1][:-8])
            r = wanted.get(k)
            if r is None:
                continue
            j = json.load(f.extractfile(m))
            q = build_ego_query(j["annotation"])
            old = build_ego_query(j["annotation"], legacy_missing_connector_straight=True)
            a = r["movement"]
            b = q.movement if q else "NO_QUERY"
            c = old.movement if old else "NO_QUERY"
            transitions[a, b] += 1
            legacy[a, c] += 1
            matched += 1
            if a != b:
                changes.append(
                    {
                        "segment_id": r["segment_id"],
                        "timestamp": r["timestamp"],
                        "cluster": r["cluster"],
                        "recorded": a,
                        "recomputed": b,
                        "legacy_recomputed": c,
                        "source": r["source"],
                    }
                )
    return {
        "pack_frames": len(rows),
        "matched": matched,
        "legacy_transitions": {f"{a}->{b}": n for (a, b), n in legacy.items()},
        "strict_transitions": {f"{a}->{b}": n for (a, b), n in transitions.items()},
        "changed": changes,
    }


def corrected_pack(pack: dict, audit_result: dict, original_oof: Path) -> tuple[dict, dict]:
    rows = pack["rows"]
    if audit_result["matched"] != len(rows):
        raise ValueError("Source annotation coverage is incomplete")
    if any(a.split("->")[0] != a.split("->")[1] for a in audit_result["legacy_transitions"]):
        raise ValueError("Historic reconstruction mismatch")
    changes = {(r["segment_id"], r["timestamp"]): r["recomputed"] for r in audit_result["changed"]}
    fold_map = {}
    with np.load(original_oof, allow_pickle=False) as d:
        keys = list(zip(d["segment"], d["timestamp"], strict=True))
        if keys != [(r["segment_id"], r["timestamp"]) for r in rows]:
            raise ValueError("Original fold predictions do not align to the released pack")
        for row, fold in zip(rows, d["folds"], strict=True):
            c = row["cluster"]
            if fold_map.setdefault(c, int(fold)) != int(fold):
                raise ValueError("Original fold map splits a location")
    revised = []
    for row in rows:
        key = (row["segment_id"], row["timestamp"])
        movement = changes.get(key, row["movement"])
        if movement not in ("LEFT", "RIGHT", "STRAIGHT", "UNKNOWN"):
            raise ValueError(f"Unexpected label {movement}")
        revised.append({**row, "legacy_movement": row["movement"], "movement": movement})
    summary = {**pack["summary"], "frames_per_class": dict(Counter(r["movement"] for r in revised))}
    summary["note"] = "Strict movement labels; missing connector is unknown; original folds frozen."
    summary["segments_per_class"] = {
        y: len({r["segment_id"] for r in revised if r["movement"] == y})
        for y in summary["frames_per_class"]
    }
    return {"summary": summary, "rows": revised}, fold_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack-tar", type=Path, required=True)
    p.add_argument("--info-tar", type=Path, required=True)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with tarfile.open(a.pack_tar) as f:
        pack = json.load(f.extractfile("pack/pack.json"))
    result = audit(pack, a.info_tar)
    new, folds = corrected_pack(pack, result, a.oof)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "label_audit.json").write_text(json.dumps(result, indent=2))
    (a.out / "pack.json").write_text(json.dumps(new))
    (a.out / "fold_map.json").write_text(json.dumps(folds))
    print("Revised classes", new["summary"]["frames_per_class"])


if __name__ == "__main__":
    main()
