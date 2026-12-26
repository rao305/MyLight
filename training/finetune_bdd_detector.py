"""Controlled detector adaptation experiment on split-aware BDD100K.

Fit only official training rows. Use development for checkpoint and score
threshold selection. Evaluate the heldout pilot once after choices are frozen.
Never use the resulting model to make driving decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from training.train_detector import SCALE_RANGE, UPPER_BIAS, CropDataset, collate

from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector
from mylight.perception.detector_model import SignalHeadNet, detection_loss, torch_backend

SCALE_RANGE["bdd"] = (0.7, 1.5)
UPPER_BIAS["bdd"] = 0.75
THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7)


def predict(net, root, rows, device):
    det = SignalHeadDetector(torch_backend(net, device), score_threshold=0.05)
    groups = defaultdict(DetectionAccumulator)
    for row in rows:
        img = cv2.imread(str(root / "images" / row["path"]))
        if img is None:
            raise ValueError(f"Missing input: {row['path']}")
        gt = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 4)
        pred, scores = det.detect_arrays(img)
        for key in ("all", row["timeofday"]):
            groups[key].add(pred, scores, gt)
    return groups


def measure(groups, threshold):
    return {key: acc.summary(threshold) for key, acc in groups.items()}


def choose_threshold(groups):
    """Maximize dev F1 under a precision floor; keep failure explicit."""
    scores = [(th, groups["all"].summary(th)["overall"]) for th in THRESHOLDS]
    valid = [(th, m) for th, m in scores if (m["precision"] or 0) >= 0.65]
    th, m = max(valid or scores, key=lambda x: x[1]["f1"] or 0)
    return th, m, bool(valid)


def validate(train, dev, hold):
    identities = set()
    hashes = set()
    prefixes = {}
    for split, rows in (("train", train), ("dev", dev), ("heldout", hold)):
        for row in rows:
            ident = row["image_id"]
            if ident in identities or row["sha256"] in hashes:
                raise ValueError("Duplicate across split")
            identities.add(ident)
            hashes.add(row["sha256"])
            if split == "train" and row["source_split"] != "train":
                raise ValueError("Training on non-train BDD partition")
            if split != "train":
                if row["source_split"] not in ("val", "validation"):
                    raise ValueError("Unexpected evaluation source split")
                prefix = ident.split("-")[0]
                if prefix in prefixes and prefixes[prefix] != split:
                    raise ValueError("Evaluation prefix crosses split")
                prefixes[prefix] = split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(305)
    random.seed(305)
    torch.set_num_threads(4)
    train, dev, hold = (
        json.loads((a.pack / f"{g}.json").read_text()) for g in ("train", "dev", "heldout")
    )
    validate(train, dev, hold)
    net = SignalHeadNet(pretrained=False).to(a.device)
    initial = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(initial)
    summary = {
        "source": "BDD100K official train and validation, subset pilot; not location-disjoint",
        "seed": 305,
        "steps": a.steps,
        "crop": a.crop,
        "batch": a.batch,
        "learning_rate": a.lr,
        "counts": {g: len(rs) for g, rs in (("train", train), ("dev", dev), ("heldout", hold))},
        "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        "precision_floor": 0.65,
        "history": [],
    }

    def write_report():
        (a.out / "report.json").write_text(json.dumps(summary, indent=2) + "\n")

    def dev_eval():
        groups = predict(net, a.pack, dev, a.device)
        th, met, ok = choose_threshold(groups)
        return {
            "threshold": th,
            "precision_floor_met": ok,
            "dev": measure(groups, th),
            "dev_fixed_0.4": measure(groups, 0.4),
            "dev_selected_summary": met,
        }

    summary["baseline"] = dev_eval()
    print("BASELINE DEV", summary["baseline"]["dev_selected_summary"], flush=True)
    write_report()
    ds = CropDataset(str(a.pack), train, a.crop, 1, 305)
    loader = DataLoader(
        ds,
        sampler=RandomSampler(ds, replacement=True, num_samples=a.steps * a.batch),
        batch_size=a.batch,
        num_workers=a.workers,
        collate_fn=collate,
        pin_memory=a.device == "cuda",
    )
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0001)
    best_ap = -1.0
    best = a.out / "adapted_best.pt"
    t0 = time.monotonic()
    for step, (images, heat, reg, mask) in enumerate(loader, 1):
        net.train()
        x = images.to(a.device).float().div_(255)
        heat, reg, mask = (v.to(a.device) for v in (heat, reg, mask))
        with torch.autocast("cuda", enabled=a.device == "cuda", dtype=torch.bfloat16):
            logits, pred = net(x)
        loss, _ = detection_loss(logits, pred, heat, reg, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if step == 1 or step % 50 == 0:
            print(
                f"STEP {step}/{a.steps} loss {loss.item():.4f} "
                f"elapsed {time.monotonic() - t0:.1f}s",
                flush=True,
            )
        if step in {max(1, a.steps // 2), a.steps}:
            result = {"step": step, **dev_eval()}
            summary["history"].append(result)
            ap = result["dev_selected_summary"]["ap50"]
            if ap > best_ap:
                best_ap = ap
                summary["adapted"] = result
                torch.save(net.state_dict(), best)
            print("ADAPTED DEV", step, result["dev_selected_summary"], flush=True)
            write_report()
    # Choices are frozen before reading the holdout predictions.
    for key, ckpt in (("baseline", a.checkpoint), ("adapted", best)):
        net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        groups = predict(net, a.pack, hold, a.device)
        summary[key]["heldout"] = measure(groups, summary[key]["threshold"])
        summary[key]["heldout_fixed_0.4"] = measure(groups, 0.4)
        print("HELDOUT", key, summary[key]["heldout"]["all"]["overall"], flush=True)
        write_report()
    print("EXPERIMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
