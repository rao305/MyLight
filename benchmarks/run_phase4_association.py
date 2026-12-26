"""Phase 4 held-out evaluation of lane-to-signal association.

Compares, on identical held-out ego-lane queries of the frozen location-disjoint
OpenLane-V2 split:

* A. generic any-green baseline,
* B. nearest/plausible heuristic baseline,
* C. MyLight learned association (scorer and thresholds chosen on val),

for three input modes: ground-truth boxes with ground-truth colours, ground-truth
boxes with classifier outputs, and Phase 2 detections with classifier outputs.
C is also reported at the operating points whose val coverage matches A and B,
without lane geometry, and with abstention on unknown/shared movements.

Usage:
    python benchmarks/run_phase4_association.py
"""

from __future__ import annotations

import argparse
import json
import pickle

from mylight.association.evaluate import (
    MODES,
    run_baseline,
    run_learned,
    score_records,
    threshold_for_coverage,
)
from mylight.association.learned import load_association


def compact(res: dict) -> dict:
    q, p = res["query"], res["pair"]
    return {
        "coverage": q["coverage"],
        "accuracy_at_coverage": q["accuracy_at_coverage"],
        "wrong_lane_green_events": q["wrong_lane_green_events"],
        "pair_f1": p["f1"],
        "pair_ap": p.get("average_precision"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/workspace/mylight-data/p4/association_records.pkl")
    ap.add_argument("--artifacts", default="training/artifacts/association")
    ap.add_argument("--out", default="benchmarks/results/phase4_association.json")
    args = ap.parse_args()
    with open(args.records, "rb") as f:
        records = pickle.load(f)
    held = [r for r in records if r["split"] == "heldout"]
    val = [r for r in records if r["split"] == "val"]
    train_summary = json.load(open(f"{args.artifacts}/summary.json"))
    chosen = load_association(args.artifacts)
    other_kind = "mlp" if chosen.name.endswith("hgb") else "hgb"
    other = load_association(args.artifacts, other_kind)

    out = {
        "dataset": "OpenLane-V2 subset_A val split (Argoverse 2 ring_front_center), frozen "
        "location-cluster-disjoint split",
        "query": "ego lane from lane topology; label = traffic lights linked to the ego lane in "
        "topology_lste; movement from the lane's intersection connectors (UNKNOWN when the "
        "lane permits more than one movement). Only queries whose governing lights show one "
        "known colour are scored.",
        "records": {"train": 0, "val": len(val), "heldout": len(held)},
        "wrong_lane_green_definition": "method answered GREEN for the ego lane while the "
        "governing lights were not green",
        "pair_definition": "pair = (ego-lane query, candidate light); positive when the light "
        "governs the ego lane. End-to-end candidates are detections; a detection is positive "
        "when it matches (IoU >= 0.5) a governing light.",
        "methods": {
            "A_generic_any_green": "GREEN if any readable light in the frame is green",
            "B_nearest_plausible": "matching arrow, else leftmost/rightmost/centre light; "
            "abstains on unknown movement",
            "C_mylight_learned": f"{chosen.name}: pair scorer + multi-signal decision rule, "
            "thresholds tuned on val",
        },
        "chosen_scorer": train_summary["chosen_scorer"],
        "thresholds": {
            "chosen": vars(chosen.thresholds),
            other.name: vars(other.thresholds),
        },
        "training_summary": train_summary,
        "modes": {},
    }
    out["records"]["train"] = train_summary["train_records"]
    for mode in MODES:
        res = {}
        res["A_generic_any_green"] = run_baseline(held, mode, "A")
        res["B_nearest_plausible"] = run_baseline(held, mode, "B")
        s_c = score_records(held, mode, chosen.scorer)
        res["C_mylight_learned"] = run_learned(s_c, chosen.thresholds)
        res[f"C_variant_{other.name}"] = run_learned(
            score_records(held, mode, other.scorer), other.thresholds
        )
        res["C_variant_no_lane_geometry"] = run_learned(
            score_records(held, mode, chosen.scorer, use_lane=False), chosen.thresholds
        )
        res["C_variant_abstain_unknown_movement"] = run_learned(
            s_c, chosen.thresholds, abstain_unknown_movement=True
        )
        # Coverage-matched operating points, chosen on val.
        s_val = score_records(val, mode, chosen.scorer)
        matched = {}
        for base in ("A", "B"):
            target = run_baseline(val, mode, base)["query"]["coverage"]["value"] or 0.0
            th = threshold_for_coverage(s_val, chosen.thresholds, target)
            r = run_learned(s_c, th)
            matched[base] = {"val_target_coverage": target, "thresholds": vars(th)}
            res[f"C_at_val_coverage_of_{base}"] = r
        res["coverage_matching"] = matched
        out["modes"][mode] = res

    verdict = {}
    for mode in MODES:
        m = out["modes"][mode]
        c = m["C_mylight_learned"]["query"]
        row = {}
        for base_key in ("A_generic_any_green", "B_nearest_plausible"):
            bq = m[base_key]["query"]
            row[base_key] = {
                "baseline_coverage": bq["coverage"]["value"],
                "mylight_coverage": c["coverage"]["value"],
                "baseline_wrong_lane_green": bq["wrong_lane_green_events"],
                "mylight_wrong_lane_green": c["wrong_lane_green_events"],
                "baseline_accuracy_at_coverage": bq["accuracy_at_coverage"]["value"],
                "mylight_accuracy_at_coverage": c["accuracy_at_coverage"]["value"],
                "fewer_or_equal_wrong_green_at_ge_coverage": (
                    c["wrong_lane_green_events"] <= bq["wrong_lane_green_events"]
                    and (c["coverage"]["value"] or 0) >= (bq["coverage"]["value"] or 0)
                ),
            }
        verdict[mode] = row
    out["verdict"] = verdict
    out["summary_table"] = {
        mode: {k: compact(v) for k, v in out["modes"][mode].items() if k != "coverage_matching"}
        for mode in MODES
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["summary_table"], indent=1))


if __name__ == "__main__":
    main()
