"""Offline development-only detector scale and score-threshold diagnostic."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from run_vzc_relevance import load_records

from mylight.perception.det_metrics import DetectionAccumulator, match_by_score
from mylight.perception.detector import SignalHeadDetector, onnx_backend


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.images/"download_manifest.json").read_text())
    assert manifest["split"]=="dev", "Only dev images for diagnostic selection."
    records={r["segment_id"]:r for r in load_records(a.labels)}
    detector=SignalHeadDetector(onnx_backend(str(a.artifact),4),"tiled_upper",.05)
    thrs=(.05,.10,.15,.20,.25,.30,.35,.40)
    output={"scope":"exploratory dev-only detector sweep; no classifier or vehicle output",
            "frames":len(manifest["files"]),"configurations":{}}
    for scale in (1.,1.5,2.):
        accum={t:DetectionAccumulator() for t in thrs}
        relevant=defaultdict(int)
        relevant_n=0
        timings=[]
        for i, item in enumerate(manifest["files"]):
            name=item["file_name"]
            row=records[name]
            img=cv2.imread(str(a.images/name))
            assert img is not None
            gt=np.asarray([g["box"] for g in row["gt"]],dtype=float).reshape(-1,4)
            is_rel=np.asarray([g["label"] for g in row["gt"]],dtype=bool)
            relevant_n+=int(is_rel.sum())
            start=time.perf_counter()
            if scale!=1.:
                img=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
            boxes,scores=detector.detect_arrays(img)
            boxes=boxes/scale
            timings.append((time.perf_counter()-start)*1000)
            for t in thrs:
                keep=scores>=t
                m=accum[t].add(boxes[keep],scores[keep],gt)
                relevant[t]+=int(is_rel[m[m>=0]].sum())
            if (i+1)%25==0: print(scale,i+1,flush=True)
        output["configurations"][str(scale)]={"detector_p50_ms":float(np.median(timings)),
            "thresholds":{str(t):{"detection":accum[t].summary(t)["overall"],
                                    "relevant_box_recall":{"num":relevant[t],"den":relevant_n,
                                          "value":relevant[t]/relevant_n}}
                          for t in thrs}}
        a.out.write_text(json.dumps(output,indent=2)+"\n")
    print("Complete",flush=True)

if __name__=="__main__":
    main()
