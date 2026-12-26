"""Train the single-class signal-head detector.

Samples random square crops at random scales from OpenLane-V2 train frames,
Bosch train bags and LISA train clips, and trains the MobileNetV3-Large FPN
centre-point detector. The total step count is set from a wall-clock budget
after measuring throughput on the first steps; the learning rate follows a
linear warm-up and cosine decay over that total. Checkpoints are scored with
AP@0.5 (tiled_upper mode) on a fixed subset of the OpenLane-V2 val split, and
the best one is kept. The held-out split is never read.

Usage (GPU):  python training/train_detector.py --pack /data/p23_pack --out runs/det
Smoke (CPU):  python training/train_detector.py --pack ... --out ... --max-steps 2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mylight.perception.det_metrics import DetectionAccumulator
from mylight.perception.detector import SignalHeadDetector
from mylight.perception.detector_model import (
    SignalHeadNet,
    detection_loss,
    encode_targets,
    torch_backend,
)

SCALE_RANGE = {"olv2": (0.4, 1.2), "bosch": (0.8, 1.6), "lisa": (0.6, 1.4)}
UPPER_BIAS = {"olv2": 0.7, "bosch": 1.0, "lisa": 1.0}
SOURCE_WEIGHT = {"olv2": 0.5, "bosch": 0.25, "lisa": 0.25}


def photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.astype(np.float32)
    out = out * rng.uniform(0.65, 1.35) + rng.uniform(-20, 20)
    mean = out.mean()
    out = (out - mean) * rng.uniform(0.75, 1.25) + mean
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def sample_crop(img, boxes, source, crop, rng):
    h, w = img.shape[:2]
    lo, hi = SCALE_RANGE[source]
    s = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    cw = max(8, int(round(crop / s)))
    if len(boxes) and rng.random() < 0.75:
        b = boxes[rng.randrange(len(boxes))]
        cx = (b[0] + b[2]) / 2 + rng.uniform(-0.45, 0.45) * cw
        cy = (b[1] + b[3]) / 2 + rng.uniform(-0.45, 0.45) * cw
    else:
        cx = rng.uniform(0, w)
        cy = rng.uniform(0, h * UPPER_BIAS[source])
    x0, y0 = int(round(cx - cw / 2)), int(round(cy - cw / 2))
    # keep the crop inside the frame where possible (less padding)
    x0 = min(max(x0, min(0, w - cw)), max(0, w - cw))
    y0 = min(max(y0, min(0, h - cw)), max(0, h - cw))
    canvas = np.zeros((cw, cw, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + cw), min(h, y0 + cw)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if cw > crop else cv2.INTER_LINEAR
    patch = cv2.resize(canvas, (crop, crop), interpolation=interp)
    scale = crop / cw
    out = []
    for b in boxes:
        bx = [(b[0] - x0) * scale, (b[1] - y0) * scale, (b[2] - x0) * scale, (b[3] - y0) * scale]
        area = (bx[2] - bx[0]) * (bx[3] - bx[1])
        cb = [max(0, bx[0]), max(0, bx[1]), min(crop, bx[2]), min(crop, bx[3])]
        carea = max(0, cb[2] - cb[0]) * max(0, cb[3] - cb[1])
        if area > 0 and carea / area >= 0.5 and cb[2] - cb[0] >= 2 and cb[3] - cb[1] >= 2:
            out.append(cb)
    out = np.array(out, np.float32).reshape(-1, 4)
    if rng.random() < 0.5:
        patch = np.ascontiguousarray(patch[:, ::-1])
        out[:, [0, 2]] = crop - out[:, [2, 0]]
    return photometric(patch, rng), out


class CropDataset(Dataset):
    def __init__(self, pack: str, frames: list[dict], crop: int, per_image: int, seed: int) -> None:
        self.pack, self.frames, self.crop, self.per_image, self.seed = (
            pack,
            frames,
            crop,
            per_image,
            seed,
        )

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        rng = random.Random(self.seed * 1_000_003 + i * 7919 + random.getrandbits(20))
        f = self.frames[i]
        img = cv2.imread(os.path.join(self.pack, "images", f["path"]))
        boxes = np.array(f["boxes"], np.float32).reshape(-1, 4)
        imgs, heats, regs, masks = [], [], [], []
        for _ in range(self.per_image):
            patch, b = sample_crop(img, boxes, f["source"], self.crop, rng)
            heat, reg, mask = encode_targets(b, self.crop, self.crop)
            imgs.append(torch.from_numpy(patch[..., ::-1].transpose(2, 0, 1).copy()))
            heats.append(torch.from_numpy(heat))
            regs.append(torch.from_numpy(reg))
            masks.append(torch.from_numpy(mask))
        return torch.stack(imgs), torch.stack(heats), torch.stack(regs), torch.stack(masks)


def collate(batch):
    return tuple(torch.cat([b[k] for b in batch]) for k in range(4))


def evaluate(net, pack, val_frames, device, threshold=0.05) -> dict:
    net.eval()
    det = SignalHeadDetector(
        torch_backend(net, device), mode="tiled_upper", score_threshold=threshold
    )
    acc = DetectionAccumulator(iou_thr=0.5)
    for f in val_frames:
        img = cv2.imread(os.path.join(pack, "images", f["path"]))
        boxes, scores = det.detect_arrays(img)
        acc.add(boxes, scores, np.array(f["boxes"], np.float32).reshape(-1, 4))
    net.train()
    s = acc.summary(threshold=0.3)
    return {
        "ap50": s["overall"]["ap50"],
        "recall@0.3": s["overall"]["recall"],
        "precision@0.3": s["overall"]["precision"],
        "ap50_by_width": {k: v["ap50"] for k, v in s.items() if k != "overall"},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--budget-min", type=float, default=18.0)
    ap.add_argument("--max-steps", type=int, default=0, help="fixed step count (smoke tests)")
    ap.add_argument("--images-per-batch", type=int, default=8)
    ap.add_argument("--crops-per-image", type=int, default=4)
    ap.add_argument("--crop", type=int, default=640)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-frames", type=int, default=240)
    ap.add_argument("--evals", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    frames = json.load(open(os.path.join(args.pack, "det_train.json")))
    val = json.load(open(os.path.join(args.pack, "det_val.json")))
    val = [val[i] for i in np.linspace(0, len(val) - 1, min(args.val_frames, len(val))).astype(int)]
    counts = {s: sum(f["source"] == s for f in frames) for s in SOURCE_WEIGHT}
    weights = [SOURCE_WEIGHT[f["source"]] / counts[f["source"]] for f in frames]
    sampler = WeightedRandomSampler(weights, num_samples=10_000_000, replacement=True)
    ds = CropDataset(args.pack, frames, args.crop, args.crops_per_image, args.seed)
    dl = DataLoader(
        ds,
        batch_size=args.images_per_batch,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate,
        pin_memory=args.device == "cuda",
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
    )
    net = SignalHeadNet(pretrained=True).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    amp = args.device == "cuda"
    total = args.max_steps or 10**9
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    history, best = [], (-1.0, None)
    t0 = t10 = time.time()
    eval_points: set[int] = set()
    step = 0
    for imgs, heat, reg, mask in dl:
        step += 1
        if step == 60 and not args.max_steps:
            rate = 50 / (time.time() - t10)
            total = int(rate * args.budget_min * 60 * 0.93)
            eval_points = {int(total * k / args.evals) for k in range(1, args.evals + 1)}
            print(f"throughput {rate:.2f} it/s -> total steps {total}", flush=True)
        if step == 10:
            t10 = time.time()
        lr = (
            args.lr
            * min(1.0, step / args.warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(1.0, step / total)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        x = imgs.to(args.device, non_blocking=True).float().div_(255)
        heat, reg, mask = (t.to(args.device, non_blocking=True) for t in (heat, reg, mask))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits, pred = net(x)
        loss, parts = detection_loss(logits, pred, heat, reg, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if step % 50 == 0 or step <= 2:
            rec = {
                "step": step,
                "total": total,
                "lr": lr,
                "loss": float(loss),
                **parts,
                "elapsed_s": round(time.time() - t0, 1),
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step in eval_points or (args.max_steps and step == total):
            metrics = evaluate(net, args.pack, val[: 4 if args.max_steps else None], args.device)
            metrics["step"] = step
            history.append(metrics)
            print("val", metrics, flush=True)
            torch.save(net.state_dict(), os.path.join(args.out, f"detector_step{step}.pt"))
            if metrics["ap50"] is not None and metrics["ap50"] > best[0]:
                best = (metrics["ap50"], step)
                torch.save(net.state_dict(), os.path.join(args.out, "detector_best.pt"))
        if step >= total:
            break
    summary = {
        "steps": step,
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "best_step": best[1],
        "best_val_ap50_subset": best[0],
        "val_history": history,
        "args": vars(args),
        "train_frames": counts,
        "device": torch.cuda.get_device_name() if amp else "cpu",
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("DONE", summary["best_step"], summary["best_val_ap50_subset"], flush=True)


if __name__ == "__main__":
    main()
