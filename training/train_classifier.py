"""Train the MobileNetV3-Small colour / shape / direction classifier.

Training crops come from OpenLane-V2 train (colour only), Bosch train bags and
LISA train clips (colour, shape, direction). Augmentation: box shift/scale
jitter, exposure and contrast jitter, blur, synthetic glare, resolution loss,
and horizontal flips that swap LEFT and RIGHT direction labels. Losses are
class-weighted cross-entropy per head with unsupervised heads masked. The
checkpoint with the best mean macro-F1 over the three heads on the val crops
(OpenLane-V2 val, Bosch val bag, LISA val clips) is kept.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from mylight.perception.classifier import INPUT_SIZE, hflip_with_label, letterbox
from mylight.perception.classifier_model import MultiHeadSignalNet, class_weights, multihead_loss
from mylight.perception.labels import COLORS, DIRECTIONS, IGNORE, SHAPES

SOURCE_WEIGHT = {"olv2": 0.4, "bosch": 0.3, "lisa": 0.3}
PAD = 0.15


def load_crops(path: str) -> list[dict]:
    items = pickle.load(open(path, "rb"))
    for it in items:
        it["img"] = cv2.imdecode(np.frombuffer(it.pop("crop"), np.uint8), cv2.IMREAD_COLOR)
    return items


def cut(img: np.ndarray, box, rng: random.Random | None) -> np.ndarray:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if rng is not None:
        dx, dy = rng.uniform(-0.08, 0.08) * bw, rng.uniform(-0.08, 0.08) * bh
        s = rng.uniform(0.92, 1.12)
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        bw, bh = bw * s, bh * s
        x1, x2, y1, y2 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
    h, w = img.shape[:2]
    px, py = bw * PAD, bh * PAD
    a, b = int(max(0, math.floor(x1 - px))), int(max(0, math.floor(y1 - py)))
    c, d = int(min(w, math.ceil(x2 + px))), int(min(h, math.ceil(y2 + py)))
    return img[b : max(d, b + 1), a : max(c, a + 1)]


def augment(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    out = canvas.astype(np.float32)
    out *= rng.uniform(0.6, 1.4)
    gamma = rng.uniform(0.75, 1.35)
    out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, gamma)
    if rng.random() < 0.15:
        yy, xx = np.mgrid[0:INPUT_SIZE, 0:INPUT_SIZE]
        cx, cy = rng.uniform(0, INPUT_SIZE), rng.uniform(0, INPUT_SIZE)
        r = rng.uniform(8, 30)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))[..., None]
        out = out + blob * rng.uniform(60, 160)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    elif rng.random() < 0.1:
        k = rng.choice([3, 5, 7])
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        if rng.random() < 0.5:
            kern = kern.T
        out = cv2.filter2D(out, -1, kern)
    return out


class CropSet(Dataset):
    def __init__(self, items: list[dict], train: bool, seed: int) -> None:
        self.items, self.train, self.seed = items, train, seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        rng = random.Random(self.seed * 7919 + i + random.getrandbits(24)) if self.train else None
        crop = cut(it["img"], it["box"], rng)
        if rng is not None and rng.random() < 0.2 and min(crop.shape[:2]) > 8:
            f = rng.uniform(0.4, 0.8)
            small = cv2.resize(
                crop,
                (max(2, int(crop.shape[1] * f)), max(2, int(crop.shape[0] * f))),
                interpolation=cv2.INTER_AREA,
            )
            crop = cv2.resize(small, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        canvas = letterbox(crop)
        c, s, d = it["label"]
        if rng is not None:
            canvas = augment(canvas, rng)
            if rng.random() < 0.5:
                canvas, d = hflip_with_label(canvas, d)
        x = torch.from_numpy(canvas[..., ::-1].transpose(2, 0, 1).copy())
        return x, torch.tensor([c, s, d], dtype=torch.long)


def macro_f1(y: np.ndarray, p: np.ndarray, n: int) -> float:
    keep = y != IGNORE
    y, p = y[keep], p[keep]
    f1s = []
    for k in range(n):
        tp = int(((p == k) & (y == k)).sum())
        fp = int(((p == k) & (y != k)).sum())
        fn = int(((p != k) & (y == k)).sum())
        if tp + fn == 0:
            continue
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate(net, dl, device) -> dict:
    net.eval()
    ys, ps = [], [[], [], []]
    for x, y in dl:
        out = net(x.to(device).float().div_(255))
        for k in range(3):
            ps[k].append(out[k].argmax(1).cpu().numpy())
        ys.append(y.numpy())
    net.train()
    y = np.concatenate(ys)
    p = [np.concatenate(v) for v in ps]
    res = {
        "color_macro_f1": macro_f1(y[:, 0], p[0], len(COLORS)),
        "shape_macro_f1": macro_f1(y[:, 1], p[1], len(SHAPES)),
        "direction_macro_f1": macro_f1(y[:, 2], p[2], len(DIRECTIONS)),
    }
    res["mean_macro_f1"] = float(np.mean(list(res.values())))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument(
        "--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)"
    )
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train = load_crops(os.path.join(args.pack, "cls_train.pkl"))
    val = load_crops(os.path.join(args.pack, "cls_val.pkl"))
    if args.max_steps:
        val = val[:: max(1, len(val) // 64)]
    labels = np.array([it["label"] for it in train])
    weights = tuple(
        class_weights(np.bincount(labels[:, k][labels[:, k] != IGNORE], minlength=n))
        for k, n in enumerate((len(COLORS), len(SHAPES), len(DIRECTIONS)))
    )
    counts = {s: sum(it["source"] == s for it in train) for s in SOURCE_WEIGHT}
    sw = [SOURCE_WEIGHT[it["source"]] / counts[it["source"]] for it in train]
    total_steps = args.max_steps or args.epochs * args.steps_per_epoch
    sampler = WeightedRandomSampler(sw, num_samples=total_steps * args.batch, replacement=True)
    dl = DataLoader(
        CropSet(train, True, args.seed),
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    vdl = DataLoader(CropSet(val, False, args.seed), batch_size=512, num_workers=args.workers)
    net = MultiHeadSignalNet(pretrained=True).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    amp = args.device == "cuda"
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    t0, best, history = time.time(), (-1.0, None), []
    for step, (x, y) in enumerate(dl, start=1):
        lr = args.lr * min(1.0, step / 200) * 0.5 * (1 + math.cos(math.pi * step / total_steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = x.to(args.device, non_blocking=True).float().div_(255), y.to(args.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = net(x)
        loss, parts = multihead_loss(out, y, weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step <= 2:
            rec = {
                "step": step,
                "lr": lr,
                "loss": float(loss),
                **parts,
                "elapsed_s": round(time.time() - t0, 1),
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % args.steps_per_epoch == 0 or step == total_steps:
            m = evaluate(net, vdl, args.device)
            m["step"] = step
            history.append(m)
            print("val", m, flush=True)
            if m["mean_macro_f1"] > best[0]:
                best = (m["mean_macro_f1"], step)
                torch.save(net.state_dict(), os.path.join(args.out, "classifier_best.pt"))
        if step >= total_steps:
            break
    torch.save(net.state_dict(), os.path.join(args.out, "classifier_last.pt"))
    summary = {
        "steps": total_steps,
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "best_step": best[1],
        "best_val_mean_macro_f1": best[0],
        "val_history": history,
        "args": vars(args),
        "train_crops": counts,
        "class_weights": [w.tolist() for w in weights],
        "device": torch.cuda.get_device_name() if amp else "cpu",
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("DONE", best, flush=True)


if __name__ == "__main__":
    main()
