"""Offline VZC research adaptation; no driving interface or chime."""
import argparse, hashlib, json, random, time
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from training.train_detector import SCALE_RANGE, UPPER_BIAS, CropDataset, collate
from training.train_classifier import CropSet, cut
from mylight.perception.detector import SignalHeadDetector
from mylight.perception.det_metrics import DetectionAccumulator, match_by_score
from mylight.perception.detector_model import SignalHeadNet, detection_loss, torch_backend
from mylight.perception.classifier_model import MultiHeadSignalNet, class_weights
from mylight.perception.classifier import letterbox, to_input
from mylight.perception.labels import IGNORE

SCALE_RANGE["vzc"]=(0.8,2.0)
UPPER_BIAS["vzc"]=1.0
COLOR={1:2,2:1,3:0} # green, yellow, red; unknown is not a positive label

def load_rows(root, split, offset, count):
    dir_name={"train":"train","dev":"dev","test":"test-fresh"}[split]
    source="test" if split=="test" else "train"
    data=json.loads((root/f"{source}_v1.json").read_text())
    m=json.loads((root/f"MyLight-VZC-{dir_name}-images/download_manifest.json").read_text())
    assert m["split"]==("test" if split=="test" else split) and m.get("offset",0)==offset
    image_rows=data["images"]
    if split!="test":
        image_rows=[r for r in image_rows if (int(hashlib.sha256(r["file_name"].encode()).hexdigest()[:8],16)%5==0)==(split=="dev")]
    image_rows.sort(key=lambda r: hashlib.sha256(("mylight-image-pilot-v1:"+r["file_name"]).encode()).hexdigest())
    image_rows=image_rows[offset:offset+count]
    assert [x["file_name"] for x in m["files"]]==[x["file_name"] for x in image_rows]
    anns=defaultdict(list)
    for a in data["annotations"]: anns[a["image_id"]].append(a)
    rows=[]
    for r in image_rows:
        boxes=[]; labels=[]; relevance=[]
        for a in anns[r["id"]]:
            x,y,w,h=a["bbox"]
            if w<=0 or h<=0: continue
            boxes.append([x,y,x+w,y+h]); labels.append(COLOR.get(a["category_id"]%4,IGNORE)); relevance.append(a["category_id"]>=4)
        fn=root/f"MyLight-VZC-{dir_name}-images"/r["file_name"]
        assert fn.is_file()
        rows.append({"path":str(fn),"name":r["file_name"],"source":"vzc","boxes":boxes,"labels":labels,"relevance":relevance,"sha256":hashlib.sha256(fn.read_bytes()).hexdigest()})
    return rows

def color_items(rows):
    out=[]
    for r in rows:
        img=cv2.imread(r["path"])
        if img is None: raise ValueError(r["path"])
        for box,y in zip(r["boxes"],r["labels"]):
            if y!=IGNORE: out.append({"img":cut(img,box,None),"box":[0,0,1,1],"label":[y,IGNORE,IGNORE]})
    # CropSet pads the box itself; instead store exact pre-cut crop canvases below
    return out

def crop_arrays(rows):
    imgs=[]; lab=[]
    for r in rows:
        img=cv2.imread(r["path"])
        if img is None: raise ValueError(r["path"])
        for box,y in zip(r["boxes"],r["labels"]):
            if y==IGNORE: continue
            imgs.append(to_input(letterbox(cut(img,box,None))))
            lab.append(y)
    return torch.from_numpy(np.stack(imgs)),torch.tensor(lab)

@torch.no_grad()
def color_eval(net, arrays):
    net.eval()
    x,y=arrays
    p=torch.cat([net(a.cuda())[0].argmax(1).cpu() for a in x.split(128)])
    counts={str(c):{"correct":int(((p==c)&(y==c)).sum()),"total":int((y==c).sum())} for c in range(3)}
    return {"correct":int((p==y).sum()),"total":len(y),"acc":float((p==y).float().mean()),"per_color":counts}

def detector_eval(net,rows):
    det=SignalHeadDetector(torch_backend(net,"cuda"),score_threshold=.05)
    acc=DetectionAccumulator(iou_thr=.5)
    predictions=[]
    for r in rows:
        img=cv2.imread(r["path"]); assert img is not None
        box,score=det.detect_arrays(img)
        gt=np.asarray(r["boxes"],np.float32).reshape(-1,4)
        acc.add(box,score,gt)
        predictions.append((box,score))
    return acc,predictions

def choose(acc):
    metrics=[(t,acc.summary(t)["overall"]) for t in (.1,.15,.2,.25,.3,.35,.4,.5,.6,.7)]
    valid=[x for x in metrics if (x[1]["precision"] or 0)>=.65]
    return max(valid or metrics,key=lambda x:x[1]["f1"] or 0)

@torch.no_grad()
def joint_metrics(net,rows,preds,t):
    net.eval()
    totals=Counter()
    for r,(b,s) in zip(rows,preds):
        gt=np.asarray(r["boxes"],np.float32).reshape(-1,4)
        b,s=b[s>=t],s[s>=t]
        matches=match_by_score(b,s,gt,.5)
        totals["gt"]+=len(gt); totals["relevant_gt"]+=sum(r["relevance"])
        totals["relevant_known"]+=sum(rel and y!=IGNORE for rel,y in zip(r["relevance"],r["labels"]))
        totals["known_gt"]+=sum(y!=IGNORE for y in r["labels"])
        totals["pred"]+=len(b); totals["tp"]+=int((matches>=0).sum())
        if not len(b): continue
        img=cv2.imread(r["path"])
        crops=np.stack([to_input(letterbox(cut(img,box,None))) for box in b])
        logits=net(torch.from_numpy(crops).cuda())[0]
        p=logits.argmax(1).cpu().numpy()
        for k,j in enumerate(matches):
            if j<0: continue
            rel=r["relevance"][j]; y=r["labels"][j]
            totals["relevant_detected"]+=int(rel)
            if y!=IGNORE:
                totals["known_detected"]+=1
                totals["correct_detect_and_color"]+=int(p[k]==y)
                totals["relevant_correct_detect_and_color"]+=int(rel and p[k]==y)
                totals["red_or_yellow_as_green"]+=int(y in (0,1) and p[k]==2)
    return dict(totals)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=600)
    a=ap.parse_args(); a.out.mkdir(exist_ok=True,parents=True)
    random.seed(305); torch.manual_seed(305); torch.set_num_threads(4); cv2.setNumThreads(1)
    train=load_rows(a.root,"train",0,250); dev=load_rows(a.root,"dev",0,100)
    # Heldout data not opened until choices frozen.
    assert not {r["sha256"] for r in train}&{r["sha256"] for r in dev}
    assert len({r["sha256"] for r in train+dev})==350
    print("SPLITS",len(train),len(dev),flush=True)
    report={"purpose":"Offline research only; VZC noncommercial; no claims of independent scenes or road readiness","train":250,"dev":100,"test":100,"seed":305,"history":[]}
    def save():
        (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    det0=a.weights/"detector/detector_best.pt"
    cls0=a.weights/"classifier/classifier_best.pt"
    d=SignalHeadNet(pretrained=False).cuda()
    d.load_state_dict(torch.load(det0,map_location="cpu",weights_only=True))
    # Full backbone adaptation; existing benchmark baseline and same decode path.
    acc,_=detector_eval(d,dev)
    th,met=choose(acc); report["detector_baseline_dev"]={"threshold":th,"selected":met,"fixed_0.4":acc.summary(.4)["overall"]}
    print("DETECTOR BASELINE",report["detector_baseline_dev"],flush=True); save()
    ds=CropDataset("",train,512,1,305)
    loader=DataLoader(ds,sampler=RandomSampler(ds,replacement=True,num_samples=a.steps*8),batch_size=8,num_workers=4,collate_fn=collate,pin_memory=True)
    opt=torch.optim.AdamW(d.parameters(),lr=0.00015,weight_decay=0.0001)
    best=-1
    for step,(images,heat,reg,mask) in enumerate(loader,1):
        d.train()
        x=images.cuda().float().div_(255)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits,pred=d(x)
        loss,_=detection_loss(logits,pred,heat.cuda(),reg.cuda(),mask.cuda())
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(d.parameters(),10);opt.step()
        if step%50==0 or step==1: print("DET",step,float(loss),flush=True)
        if step in {a.steps//2,a.steps}:
            acc,_=detector_eval(d,dev);th,met=choose(acc)
            entry={"step":step,"threshold":th,"selected":met,"fixed_0.4":acc.summary(.4)["overall"]}
            report["history"].append(entry);print("DET DEV",entry,flush=True)
            if met["ap50"]>best:
                best=met["ap50"];report["detector_adapted_dev"]=entry;torch.save(d.state_dict(),a.out/"detector.pt")
            save()
    cls=MultiHeadSignalNet(pretrained=False).cuda()
    cls.load_state_dict(torch.load(cls0,map_location="cpu",weights_only=True))
    tx,ty=crop_arrays(train); val=crop_arrays(dev)
    report["classifier_baseline_dev"]=color_eval(cls,val)
    print("CLASS BASE",report["classifier_baseline_dev"],flush=True)
    # Freeze the shared representation and other heads to preserve shape/direction.
    cls.eval()
    for p in cls.parameters(): p.requires_grad_(False)
    for p in cls.color.parameters(): p.requires_grad_(True)
    with torch.no_grad():
        z=torch.cat([cls.embed(torch.flatten(cls.pool(cls.features((x.cuda()-cls.mean)/cls.std)),1)).cpu() for x in tx.split(128)]).cuda()
    ty=ty.cuda(); weights=class_weights(np.bincount(ty.cpu().numpy(),minlength=5)).cuda()
    opt=torch.optim.AdamW(cls.color.parameters(),lr=.001,weight_decay=.0001)
    best=-1
    for step in range(1,301):
        ix=torch.randint(len(ty),(128,),device="cuda")
        loss=torch.nn.functional.cross_entropy(cls.color(z[ix]),ty[ix],weight=weights)
        opt.zero_grad();loss.backward();opt.step()
        if step in (100,200,300):
            result=color_eval(cls,val);print("CLASS DEV",step,result,flush=True)
            if result["acc"]>best:
                best=result["acc"];report["classifier_adapted_dev"]={"step":step,**result};torch.save(cls.state_dict(),a.out/"classifier.pt")
            save()
    # Freeze choices; official test subset after original first 100.
    test=load_rows(a.root,"test",100,100)
    assert len({r["sha256"] for r in train+dev+test})==450
    for name,dpath,cpath in (("baseline",det0,cls0),("adapted",a.out/"detector.pt",a.out/"classifier.pt")):
        d.load_state_dict(torch.load(dpath,map_location="cpu",weights_only=True))
        cls.load_state_dict(torch.load(cpath,map_location="cpu",weights_only=True))
        acc,pred=detector_eval(d,test)
        th=report["detector_"+name+"_dev"]["threshold"]
        result={"threshold":th,"detector":acc.summary(th)["overall"],"detector_fixed_0.4":acc.summary(.4)["overall"],"color_oracle":color_eval(cls,crop_arrays(test)),"joint":joint_metrics(cls,test,pred,th),"joint_fixed_0.4":joint_metrics(cls,test,pred,.4)}
        report[name+"_test"]=result;print("TEST",name,result,flush=True);save()
    print("OFFLINE PILOT COMPLETE",flush=True)

if __name__=="__main__": main()
