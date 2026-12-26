"""Train a separate small marking localizer; benchmark on original CeyMo test.

This model is not the traffic signal detector and has no live-road integration.
Ground-truth arrow boxes determine localization, then the separate HOG head
classifies model-predicted crops. Selection uses dev only.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from training.train_detector import SCALE_RANGE, UPPER_BIAS, CropDataset, collate

from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector
from mylight.perception.detector_model import SignalHeadNet, detection_loss, torch_backend
from mylight.perception.road_arrow import ARROW_CLASSES, LinearMarkingClassifier, classify_crops

THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80)
MARGINS = (0.0, 0.1, 0.2, 0.4, 0.75, 1.0)
ARROWS = ARROW_CLASSES[:-1]


def collect(net, root, rows, device, size, classifier=None):
    det = SignalHeadDetector(
        torch_backend(net, device), mode="full_frame", full_frame_size=size, score_threshold=0.05
    )
    acc = DetectionAccumulator()
    records = []
    for i, row in enumerate(rows):
        image = cv2.imread(str(root / "images" / row["path"]))
        if image is None:
            raise FileNotFoundError(row["path"])
        boxes, scores = det.detect_arrays(image)
        gt = np.asarray(row["boxes"], np.float32).reshape(-1, 4)
        acc.add(boxes, scores, gt)
        if classifier is not None:
            evidence = classify_crops(
                classifier, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes, scores
            )
            records.append((row, gt, evidence))
        if (i + 1) % 200 == 0:
            print("EVAL", i + 1, "/", len(rows), flush=True)
    return acc, records


def pick_det(acc):
    options = []
    for t in THRESHOLDS:
        m = acc.summary(t)["overall"]
        options.append((m["precision"] >= 0.75, m["f1"], t))
    floor, _, t = max(options)
    return t, floor


def direction_metrics(records, threshold, margin):
    accs = defaultdict(DetectionAccumulator)
    for row, gt, evidence in records:
        for cls in ARROWS:
            matching = [
                e
                for e in evidence
                if e.label == cls
                and e.detection_score >= threshold
                and e.classification_margin >= margin
            ]
            pred = np.asarray([e.box for e in matching]).reshape(-1, 4)
            scores = np.asarray([e.detection_score for e in matching])
            actual = gt[np.asarray([c == cls for c in row["labels"]], dtype=bool)]
            accs[cls].add(pred, scores, actual)
    classes = {cls: accs[cls].summary(0.0)["overall"] for cls in ARROWS}
    tp = sum(m["tp"] for m in classes.values())
    fp = sum(m["fp"] for m in classes.values())
    n = sum(m["gt"] for m in classes.values())
    p = tp / max(1, tp + fp)
    r = tp / max(1, n)
    return {
        "classes": classes,
        "micro": {
            "tp": tp,
            "fp": fp,
            "gt": n,
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / max(1e-9, p + r),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--classifier", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(305)
    torch.manual_seed(305)
    torch.set_num_threads(4)
    SCALE_RANGE["ceymo"] = (0.45, 1.0)
    UPPER_BIAS["ceymo"] = 1.0
    train, dev, test = (
        json.loads((a.pack / f"{s}.json").read_text()) for s in ("train", "dev", "heldout")
    )
    assert not {r["group"] for r in train} & {r["group"] for r in dev + test}
    assert not {r["group"] for r in dev} & {r["group"] for r in test}
    pos = sum(bool(r["boxes"]) for r in train)
    neg = len(train) - pos
    weights = [(0.75 / max(1, pos) if r["boxes"] else 0.25 / max(1, neg)) for r in train]
    ds = CropDataset(str(a.pack), train, 512, 1, 305)
    dl = DataLoader(
        ds,
        batch_size=a.batch,
        sampler=WeightedRandomSampler(weights, a.steps * a.batch, replacement=True),
        collate_fn=collate,
        num_workers=a.workers,
        pin_memory=a.device == "cuda",
    )
    net = SignalHeadNet(pretrained=True).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    report = {
        "scope": (
            "CeyMo offline marking localization and predicted-crop direction; "
            "no ego-lane or US deployment claims"
        ),
        "counts": {
            k: {"images": len(v), "arrows": sum(len(r["boxes"]) for r in v)}
            for k, v in (("train", train), ("dev", dev), ("heldout", test))
        },
        "steps": a.steps,
        "history": [],
    }
    size = (1024, 576)
    best = -1.0
    t0 = time.monotonic()
    for step, (img, heat, reg, mask) in enumerate(dl, 1):
        net.train()
        x = img.to(a.device).float().div_(255)
        heat, reg, mask = (v.to(a.device) for v in (heat, reg, mask))
        with torch.autocast("cuda", enabled=a.device == "cuda", dtype=torch.bfloat16):
            logits, pred = net(x)
        loss, _ = detection_loss(logits, pred, heat, reg, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if step == 1 or step % 100 == 0:
            print(
                "STEP",
                step,
                "/",
                a.steps,
                "LOSS",
                float(loss),
                "elapsed",
                time.monotonic() - t0,
                flush=True,
            )
        if step in {a.steps // 3, a.steps * 2 // 3, a.steps}:
            m, _ = collect(net, a.pack, dev, a.device, size)
            t, floor = pick_det(m)
            v = m.summary(t)
            report["history"].append(
                {"step": step, "threshold": t, "precision_floor_met": floor, "metrics": v}
            )
            print("DEV", step, v["overall"], flush=True)
            ap = v["overall"]["ap50"]
            if ap > best:
                best = ap
                torch.save(net.state_dict(), a.out / "arrow_detector_best.pt")
                report["best_step"] = step
            (a.out / "report.json").write_text(json.dumps(report, indent=2))
    net.load_state_dict(
        torch.load(a.out / "arrow_detector_best.pt", map_location="cpu", weights_only=True)
    )
    classifier = LinearMarkingClassifier.load(a.classifier)
    acc, recs = collect(net, a.pack, dev, a.device, size, classifier)
    det_t, floor = pick_det(acc)
    opts = []
    for m in MARGINS:
        d = direction_metrics(recs, det_t, m)
        opts.append((d["micro"]["precision"] >= 0.75, d["micro"]["f1"], m, d))
    direction_floor, _, margin, d = max(opts, key=lambda x: x[:3])
    report["selection"] = {
        "size": size,
        "detection_threshold": det_t,
        "detection_precision_floor_met": floor,
        "classifier_margin": margin,
        "direction_precision_floor_met": direction_floor,
        "dev_localization": acc.summary(det_t),
        "dev_directions": d,
    }
    acc, recs = collect(net, a.pack, test, a.device, size, classifier)
    report["heldout_localization"] = acc.summary(det_t)
    report["heldout_directions"] = direction_metrics(recs, det_t, margin)
    (a.out / "report.json").write_text(json.dumps(report, indent=2))
    print(
        "COMPLETE",
        report["heldout_localization"]["overall"],
        report["heldout_directions"]["micro"],
        flush=True,
    )


if __name__ == "__main__":
    main()
