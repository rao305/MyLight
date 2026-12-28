"""One additional offline VZC candidate, calibrated using official train only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_vzc_relevance import evaluate, fit, load_records, split_train, summary

from mylight.association.evaluate import run_learned, score_records
from mylight.association.learned import DecisionThresholds, HGBPairScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    all_train = load_records(args.train)
    train, dev = split_train(all_train)
    cfg = json.loads((args.artifacts / "association_config.json").read_text())
    old = HGBPairScorer.load(str(args.artifacts / "hgb.pkl"))
    old_th = DecisionThresholds(**cfg["thresholds_by_scorer"]["hgb"])
    old_dev = evaluate(dev, old, old_th)
    model = fit(train)
    scored = score_records(dev, "oracle_gt", model, use_lane=False)
    feasible = []
    q0, p0 = old_dev["query"], old_dev["pair"]
    for select in (.15, .2, .25, .3, .35, .4, .45, .5):
        for minimum in (.1, .2, .3):
            for green in (.1, .2, .3, .4, .5, .6, .7, .8):
                th = DecisionThresholds(minimum, select, max(minimum, green))
                res = run_learned(scored, th)
                q, p = res["query"], res["pair"]
                if (q["wrong_lane_green_events"] <= q0["wrong_lane_green_events"]
                    and q["coverage"]["num"] >= q0["coverage"]["num"]
                    and p["recall"]["value"] >= p0["recall"]["value"]
                    and p["precision"]["value"] >= p0["precision"]["value"]
                    and p["average_precision"] > p0["average_precision"]):
                    # Max correct total, break ties on fewer wrong greens, then pair F1.
                    rank = (q["correct_over_all_queries"]["num"],
                            -q["wrong_lane_green_events"], p["f1"])
                    feasible.append((rank, th, res))
    result = {"scope": "oracle boxes/colors; no movement/lane geometry; exploratory offline only",
              "sources": "VZC-TLD CC BY-NC 4.0, DOI 10.1109/TITS.2025.3626165",
              "development_original": old_dev, "feasible_configurations": len(feasible),
              "train": summary(train), "development": summary(dev)}
    if feasible:
        _, th, res = max(feasible, key=lambda x: x[0])
        result["thresholds"] = vars(th)
        result["development_candidate"] = res
        test = load_records(args.test)
        assert not ({r["segment_id"] for r in all_train} & {r["segment_id"] for r in test})
        result["test_set"] = summary(test)
        result["test_original"] = evaluate(test, old, old_th)
        result["test_candidate"] = evaluate(test, model, th)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Feasible development configurations:", len(feasible), "thresholds:", result.get("thresholds"), flush=True)


if __name__ == "__main__":
    main()
