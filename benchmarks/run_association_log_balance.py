"""Offline exploratory regression using existing cached association records.

No image inference, additional ground truth, or on-road validation. Only load
trusted original MyLight release artifacts; both pickle files contain Python
objects. Choose the candidate on development validation, not historical test.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from mylight.association.evaluate import MODES, record_features, run_learned, score_records, utility
from mylight.association.learned import DecisionThresholds, HGBPairScorer


def run(records, baseline, thresholds):
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    counts = Counter(r["log_id"] for r in train)
    xs, ys, ws = [], [], []
    for record in train:
        mixed = len({g["gt_color"] for g in record["gt"]} & {"RED", "GREEN", "YELLOW"}) > 1
        for mode in MODES:
            for lane in (True, False):
                _, x, y = record_features(record, mode, lane)
                if len(x):
                    xs.append(x)
                    ys.append(y)
                    ws.append(np.full(len(y), (5.0 if mixed else 1.0) /
                                       np.sqrt(counts[record["log_id"]])))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    w /= w.mean()
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=.05, max_leaf_nodes=31,
        l2_regularization=1., early_stopping=False, random_state=0,
    ).fit(x, y, sample_weight=w)
    candidate = HGBPairScorer(model)

    def evaluate(rows, scorer):
        return run_learned(score_records(rows, "end_to_end", scorer), thresholds)

    result = {
        "experiment": "inverse-square-root log-frequency weight; unchanged labels and thresholds",
        "sklearn": sklearn.__version__,
        "training_logs": len(counts), "training_pairs": len(y),
        "validation": {
            "original": evaluate(val, baseline),
            "log_balanced": evaluate(val, candidate),
        },
    }
    old = result["validation"]["original"]["query"]
    new = result["validation"]["log_balanced"]["query"]
    passed = utility(new) > utility(old) and (
        new["wrong_lane_green_events"] <= old["wrong_lane_green_events"]
    )
    result["validation_gate_passed"] = passed
    if passed:
        held = [r for r in records if r["split"] == "heldout"]
        result["historical_regression"] = {
            "original": evaluate(held, baseline),
            "log_balanced": evaluate(held, candidate),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.records.open("rb") as f:
        records = pickle.load(f)
    config = json.loads((args.artifacts / "association_config.json").read_text())
    thresholds = DecisionThresholds(**config["thresholds_by_scorer"]["hgb"])
    baseline = HGBPairScorer.load(str(args.artifacts / "hgb.pkl"))
    result = run(records, baseline, thresholds)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Development gate:", result["validation_gate_passed"])


if __name__ == "__main__":
    main()
