"""Mixed-domain offline follow-on; uses existing cached records and VZC boxes.

Both historical test sets have been observed as baselines. A follow-on result is
exploratory, even though fitting and threshold selection use train/development.
Never replace the shipped model on the strength of this benchmark.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from run_vzc_relevance import load_records, split_train, summary

from mylight.association.evaluate import record_features, run_learned, score_records
from mylight.association.learned import DecisionThresholds, HGBPairScorer


def matrix(rows, modes):
    xs, ys, ws = [], [], []
    for row in rows:
        for mode in modes:
            _, x, y = record_features(row, mode, False)
            if len(y):
                xs.append(x)
                ys.append(y)
                ws.append(np.full(len(y), 2.0 if len({g["gt_color"] for g in row["gt"]}
                                                   - {"UNKNOWN"}) > 1 else 1.0))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    vtrain, vdev = split_train(load_records(args.train))
    with args.records.open("rb") as f:
        records = pickle.load(f)
    original = [dict(r, movement="UNKNOWN", lane={"UNKNOWN": {}}) for r in records]
    otrain = [r for r in original if r["split"] == "train"]
    odev = [r for r in original if r["split"] == "val"]
    a = matrix(otrain, ("oracle_gt", "oracle_boxes_classifier", "end_to_end"))
    b = matrix(vtrain, ("oracle_gt",))
    x, y = np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
    w = np.concatenate([a[2] / a[2].sum(), b[2] / b[2].sum()])
    w /= w.mean()
    model = HGBPairScorer(HistGradientBoostingClassifier(
        max_iter=250, learning_rate=.05, max_leaf_nodes=31,
        l2_regularization=2., random_state=0, early_stopping=False,
    ).fit(x, y, sample_weight=w))
    cfg = json.loads((args.artifacts / "association_config.json").read_text())
    oldth = DecisionThresholds(**cfg["thresholds_by_scorer"]["hgb"])
    old = HGBPairScorer.load(str(args.artifacts / "hgb.pkl"))
    sets = {"openlane": (odev, "end_to_end"), "vzc": (vdev, "oracle_gt")}
    bases = {k: run_learned(score_records(rows, mode, old, False), oldth)
             for k, (rows, mode) in sets.items()}
    scores = {k: score_records(rows, mode, model, False) for k, (rows, mode) in sets.items()}
    feasible = []
    for select in (.05, .1, .15, .2, .25, .3, .35, .4, .45, .5):
        for minimum in (.1, .2, .3):
            for green in (.1, .2, .3, .4, .5, .6, .7, .8):
                th = DecisionThresholds(minimum, select, max(minimum, green))
                res = {k: run_learned(scored, th) for k, scored in scores.items()}
                eligible = True
                for k in sets:
                    base, cand = bases[k], res[k]
                    bp, cp = base["pair"], cand["pair"]
                    bq, cq = base["query"], cand["query"]
                    if (cp["recall"]["value"] < bp["recall"]["value"] - .02
                        or cp["precision"]["value"] < bp["precision"]["value"] - .02
                        or cq["coverage"]["num"] < bq["coverage"]["num"]
                        or cq["wrong_lane_green_events"] > bq["wrong_lane_green_events"]):
                        eligible = False
                        break
                if eligible and res["vzc"]["pair"]["average_precision"] > bases["vzc"]["pair"]["average_precision"]:
                    rank = (sum(r["query"]["correct_over_all_queries"]["value"] for r in res.values()),
                            sum(r["pair"]["f1"] for r in res.values()))
                    feasible.append((rank, th, res))
    result = {"scope": __doc__, "development_baselines": bases,
              "feasible_configurations": len(feasible),
              "training_pairs": {"openlane": len(a[1]), "vzc": len(b[1])}}
    if feasible:
        _, th, res = max(feasible, key=lambda v: v[0])
        result["selected_thresholds"] = vars(th)
        result["development_candidate"] = res
        tests = {"openlane": ([r for r in original if r["split"] == "heldout"], "end_to_end"),
                 "vzc": (load_records(args.test), "oracle_gt")}
        result["historical_test"] = {}
        for k, (rows, mode) in tests.items():
            result["historical_test"][k] = {
                "original": run_learned(score_records(rows, mode, old, False), oldth),
                "candidate": run_learned(score_records(rows, mode, model, False), th),
            }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Mixed-domain development gates:", len(feasible), result.get("selected_thresholds"))
    if feasible:
        model.save(str(args.out.with_name("vzc_mixed_research.pkl")))


if __name__ == "__main__":
    main()
