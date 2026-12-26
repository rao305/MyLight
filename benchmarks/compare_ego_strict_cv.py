"""Paired OOF comparison with corrected labels and fixed location folds.

The earlier model's predictions are rescored against the new strict label
definition (not against a different test set). LEFT and RIGHT ground truth
identities are unchanged. Bootstrap by location to estimate uncertainty, not
by adjacent frames. No independent holdout or on-road claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CLASSES = ("LEFT", "STRAIGHT", "RIGHT", "UNKNOWN")


def confusion(y, pred):
    m = np.zeros((4, 4), dtype=int)
    np.add.at(m, (y, pred), 1)
    return m


def metrics(y, pred):
    matrix = confusion(y, pred)
    result = {}
    for i, name in enumerate(CLASSES):
        tp = int(matrix[i, i])
        support = int(matrix[i].sum())
        predicted = int(matrix[:, i].sum())
        result[name] = {
            "tp": tp,
            "support": support,
            "predicted": predicted,
            "recall": tp / support if support else None,
            "precision": tp / predicted if predicted else None,
        }
    return {
        "accuracy": float(np.mean(y == pred)),
        "per_class": result,
        "confusion": matrix.tolist(),
    }


def group_bootstrap(y, before, after, cluster, cls, draws=2000):
    # Bootstrap only clusters with examples from the specified class.
    unique = sorted(set(cluster[y == cls]))
    if len(unique) < 2:
        return None
    counts = np.array(
        [
            [
                np.sum((y == cls) & (cluster == c)),
                np.sum((y == cls) & (cluster == c) & (before == cls)),
                np.sum((y == cls) & (cluster == c) & (after == cls)),
            ]
            for c in unique
        ]
    )
    rng = np.random.default_rng(305)
    totals = counts[rng.integers(len(counts), size=(draws, len(counts)))].sum(axis=1)
    delta = (totals[:, 2] - totals[:, 1]) / totals[:, 0]
    return {
        "locations": len(unique),
        "delta_recall_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = json.loads(a.pack.read_text())["rows"]
    with (
        np.load(a.original, allow_pickle=False) as old,
        np.load(a.strict, allow_pickle=False) as new,
    ):
        for col in ("segment", "timestamp", "folds"):
            if not np.array_equal(old[col], new[col]):
                raise ValueError(f"Unaligned {col}")
        if list(zip(new["segment"], new["timestamp"], strict=True)) != [
            (r["segment_id"], r["timestamp"]) for r in rows
        ]:
            raise ValueError("Unaligned pack rows")
        y = np.array([CLASSES.index(r["movement"]) for r in rows])
        if not np.array_equal(y, new["y"]):
            raise ValueError("Strict labels mismatch")
        for cls in (0, 2):
            assert np.array_equal(old["y"] == cls, new["y"] == cls)
        before = old["logits"].argmax(axis=1)
        after = new["logits"].argmax(axis=1)
        clusters = np.array([r["cluster"] for r in rows])
        result = {
            "scope": "Paired development OOF, corrected labels, same location folds; not holdout",
            "frames": len(rows),
            "baseline_original_model_rescored": metrics(y, before),
            "strict_model": metrics(y, after),
            "turn_recall_uncertainty": {
                CLASSES[i]: group_bootstrap(y, before, after, clusters, i) for i in (0, 2)
            },
        }
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
