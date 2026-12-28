"""Select a research-only candidate on the 100-image development pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mylight.association.evaluate import run_learned, score_records
from mylight.association.learned import DecisionThresholds, HGBPairScorer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    p=args.results
    original=json.loads((p/"vzc_image_dev.json").read_text())
    b=original["modes"]["end_to_end"]["original"]
    q0=b["query"]
    r0=b["full_relevance_recall"]["num"]
    scorer=HGBPairScorer.load(str(args.candidate))
    feasible=[]
    for name in ("vzc_image_dev", "vzc_image_dev_native03", "vzc_image_dev_scale15_025"):
        config=json.loads((p/(name+".json")).read_text())
        if config["detector"]["overall"]["precision"]<.75:
            continue
        records=json.loads((p/(name+"_records.json")).read_text())
        scored=score_records(records,"end_to_end",scorer,False)
        for select in (.1,.2,.3,.4,.5):
            for minimum in (.1,.2,.3,.4):
                for green in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
                    th=DecisionThresholds(minimum,select,max(minimum,green))
                    res=run_learned(scored,th)
                    q=res["query"]; pair=res["pair"]
                    if (q["wrong_lane_green_events"]<=q0["wrong_lane_green_events"]
                        and pair["tp"]>r0
                        and q["correct_over_all_queries"]["num"]>q0["correct_over_all_queries"]["num"]
                        and pair["precision"]["value"]>=b["pair"]["precision"]["value"]):
                        rank=(q["correct_over_all_queries"]["num"],pair["tp"],-q["wrong_lane_green_events"],pair["f1"])
                        feasible.append((rank,name,th,res))
    out={"selection_scope":"development-only; require more correct queries and relevant lights, no increased wrong greens, >=75% detector precision, and no decrease in pair precision",
         "feasible":len(feasible)}
    if feasible:
        _,name,th,res=max(feasible,key=lambda x:x[0])
        cfg=json.loads((p/(name+".json")).read_text())
        out.update({"selected_configuration":name,
                    "scale":cfg.get("scale",1.0),"detector_threshold":cfg["detector_threshold"],
                    "sweep_decode":cfg.get("sweep_decode",False),"thresholds":vars(th),
                    "selected_dev_metrics":res})
    args.out.write_text(json.dumps(out,indent=2)+"\n")
    print({k:v for k,v in out.items() if k!="selected_dev_metrics"})

if __name__=="__main__":
    main()
