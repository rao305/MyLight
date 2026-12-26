"""Mixed-domain experiment, with equal BDD/LISA day/night sampling and dev-only selection."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from training.finetune_bdd_detector import THRESHOLDS
from training.train_detector import SCALE_RANGE, CropDataset, collate

from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector
from mylight.perception.detector_model import SignalHeadNet, detection_loss, torch_backend


def predict(net, root, rows, device):
    backend = torch_backend(net, device)
    detectors = {
        d: SignalHeadDetector(
            backend, score_threshold=0.05, upper_fraction=1.0 if d == "lisa" else 0.65
        )
        for d in ("lisa", "bdd")
    }
    groups = defaultdict(DetectionAccumulator)
    for r in rows:
        im = cv2.imread(str(root / "images" / r["path"]))
        box, score = detectors[r["domain"]].detect_arrays(im)
        gt = np.asarray(r["boxes"]).reshape(-1, 4)
        for key in (r["domain"], r["domain"] + "/" + r["timeofday"]):
            groups[key].add(box, score, gt)
    return groups


def choose(groups):
    results = []
    for t in THRESHOLDS:
        ms = [groups[d].summary(t)["overall"] for d in ("bdd", "lisa")]
        mean_f1 = sum(m["f1"] or 0 for m in ms) / 2
        min_p = min(m["precision"] or 0 for m in ms)
        results.append((min_p >= 0.65, mean_f1, t))
    return max(results)[2]


def metrics(groups, threshold):
    return {g: acc.summary(threshold) for g, acc in groups.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bdd-scale", nargs=2, type=float, default=(0.7, 1.5))
    p.add_argument("--name", default="mixed")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not 0 < a.bdd_scale[0] <= a.bdd_scale[1]:
        p.error("invalid BDD crop scale")
    SCALE_RANGE["bdd"] = tuple(a.bdd_scale)
    train, dev, held = (
        json.loads((a.pack / f"{g}.json").read_text()) for g in ("train", "dev", "heldout")
    )
    train_ids = {r["path"] for r in train}
    assert not train_ids & {r["path"] for r in dev + held}
    assert not {r["path"] for r in dev} & {r["path"] for r in held}
    assert all(r["source_split"] == "train" for r in train)
    assert {r["group"] for r in train if r["domain"] == "lisa"}.isdisjoint(
        {r["group"] for r in dev + held if r["domain"] == "lisa"}
    )
    torch.manual_seed(305)
    random.seed(305)
    torch.set_num_threads(4)
    net = SignalHeadNet(pretrained=False).to(a.device)
    net.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True))
    report = {
        "scope": "Fresh BDD validation subset plus historical LISA regression clips; "
        "not geographic independent or vehicle use",
        "steps": a.steps,
        "experiment": a.name,
        "learning_rate": a.lr,
        "bdd_scale": list(a.bdd_scale),
        "counts": {
            g: dict(Counter(r["domain"] for r in rows))
            for g, rows in (("train", train), ("dev", dev), ("heldout", held))
        },
        "history": [],
    }

    def save():
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def evaluate_dev():
        groups = predict(net, a.pack, dev, a.device)
        t = choose(groups)
        m = metrics(groups, t)
        score = sum(m[d]["overall"]["ap50"] for d in ("bdd", "lisa")) / 2
        return {
            "threshold": t,
            "mean_domain_ap50": score,
            "dev": m,
            "dev_fixed_0.4": metrics(groups, 0.4),
        }

    report["baseline"] = evaluate_dev()
    print("BASELINE DEV", report["baseline"]["mean_domain_ap50"], flush=True)
    save()
    counts = Counter((r["domain"], r["timeofday"]) for r in train)
    weights = [1 / counts[(r["domain"], r["timeofday"])] for r in train]
    ds = CropDataset(str(a.pack), train, 512, 1, 305)
    dl = DataLoader(
        ds,
        batch_size=a.batch,
        sampler=WeightedRandomSampler(weights, a.steps * a.batch, replacement=True),
        num_workers=a.workers,
        collate_fn=collate,
        pin_memory=a.device == "cuda",
    )
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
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
                f"STEP {step}/{a.steps} loss {loss.item():.4f} elapsed "
                f"{time.monotonic() - t0:.1f}s",
                flush=True,
            )
        if step in {a.steps // 2, a.steps}:
            r = {"step": step, **evaluate_dev()}
            report["history"].append(r)
            print("MIXED DEV", step, r["mean_domain_ap50"], flush=True)
            if r["mean_domain_ap50"] > best:
                best = r["mean_domain_ap50"]
                report["mixed"] = r
                torch.save(net.state_dict(), a.out / "mixed_best.pt")
            save()
    for key, path in (("baseline", a.checkpoint), ("mixed", a.out / "mixed_best.pt")):
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        groups = predict(net, a.pack, held, a.device)
        report[key]["heldout"] = metrics(groups, report[key]["threshold"])
        report[key]["heldout_fixed_0.4"] = metrics(groups, 0.4)
        print(
            "HELDOUT",
            key,
            {d: report[key]["heldout_fixed_0.4"][d]["overall"] for d in ("bdd", "lisa")},
            flush=True,
        )
        save()
    print("EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
