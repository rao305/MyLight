"""Train the visual ego-lane classifier (GPU) with location-clustered CV.

Reads the pack built by training/prepare_ego_lane_cnn.py. Folds are built from
150 m location clusters, so every out-of-fold prediction comes from a model
that never saw that location. Out-of-fold logits are saved and used afterwards
(on CPU) to pick the configuration, fit the temperature and choose per-class
thresholds. The frozen held-out split and the expanded evaluation slice are not
in the pack.

Imbalance handling: class-balanced sampling, class-weighted cross-entropy with
label smoothing, and optional horizontal flips that swap LEFT and RIGHT labels.

Usage:
    python training/train_ego_lane_cnn.py --pack pack --out runs/mnl_flip \
        --backbone mobilenet_v3_large --hflip 1 --mode cv
    python training/train_ego_lane_cnn.py ... --mode final
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mylight.association.ego_lane_data import audit_rows, validate_folds
from mylight.association.ego_lane_model import CNN_CLASSES, build_torch_model

FLIP_IDX = [CNN_CLASSES.index(c) for c in ("RIGHT", "STRAIGHT", "LEFT", "UNKNOWN")]


def assign_folds(clusters: list[str], labels: list[str], k: int, seed: int = 0) -> np.ndarray:
    """Greedy stratified group folds: rare classes are spread first."""
    cl = sorted(set(clusters))
    counts = {c: Counter() for c in cl}
    for c, y in zip(clusters, labels, strict=True):
        counts[c][y] += 1
    total = Counter(labels)
    rng = np.random.default_rng(seed)
    order = list(cl)
    rng.shuffle(order)
    rarity = {y: 1.0 / total[y] for y in total}
    order.sort(key=lambda c: -sum(counts[c][y] * rarity[y] for y in counts[c]))
    load = [Counter() for _ in range(k)]
    fold_of = {}
    for c in order:
        cost = [sum((load[f][y] + counts[c][y]) * rarity[y] for y in total) for f in range(k)]
        f = int(np.argmin(cost))
        fold_of[c] = f
        load[f].update(counts[c])
    return np.array([fold_of[c] for c in clusters])


def load_pack(pack: str, limit: int | None = None):
    meta = json.load(open(os.path.join(pack, "pack.json")))
    rows = meta["rows"][:limit] if limit else meta["rows"]
    audit_rows(rows)
    imgs = []
    for r in rows:
        im = cv2.imread(os.path.join(pack, r["file"]))
        if im is None:
            raise ValueError(f"unreadable training image: {r['file']}")
        expected = meta.get("summary", {}).get("input_size_wh")
        if expected and [im.shape[1], im.shape[0]] != expected:
            raise ValueError(f"wrong image resolution: {r['file']}")
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
    y = torch.tensor([CNN_CLASSES.index(r["movement"]) for r in rows])
    return rows, x, y


def augment(xb: torch.Tensor, yb: torch.Tensor, hflip: bool):
    """Per-sample photometric + small geometric jitter on the GPU."""
    n = xb.shape[0]
    dev = xb.device
    x = xb.float() / 255.0
    if hflip:
        flip = torch.rand(n, device=dev) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        fl = torch.tensor(FLIP_IDX, device=dev)[yb]
        yb = torch.where(flip, fl, yb)
    scale = 1.0 + (torch.rand(n, device=dev) - 0.5) * 0.2
    ang = (torch.rand(n, device=dev) - 0.5) * math.radians(6)
    tx = (torch.rand(n, device=dev) - 0.5) * 0.08
    ty = (torch.rand(n, device=dev) - 0.5) * 0.08
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    b = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    c = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.5
    s = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * c + mean
    x = x * b
    gray = x.mean(dim=1, keepdim=True)
    x = (x - gray) * s + gray
    blur = torch.rand(n, device=dev) < 0.2
    if blur.any():
        xs = F.avg_pool2d(x[blur], 3, 1, 1)
        x[blur] = xs
    x = lowlight_torch(x.clamp(0, 1), p=0.3)
    x = x + torch.randn_like(x) * 0.01
    return x.clamp(0, 1), yb


def lowlight_torch(x: torch.Tensor, p: float) -> torch.Tensor:
    """Night / low-light photometric jitter on a random subset of the batch.

    Darkening gamma and exposure, a warm or cool colour cast, one or two
    headlight/streetlight glare blobs, and signal-dependent sensor noise.
    """
    n, _, h, w = x.shape
    dev = x.device
    sel = torch.rand(n, device=dev) < p
    k = int(sel.sum())
    if k == 0:
        return x
    z = x[sel]
    gamma = 1.4 + torch.rand(k, 1, 1, 1, device=dev) * 1.6
    expo = 0.25 + torch.rand(k, 1, 1, 1, device=dev) * 0.5
    z = z.clamp(min=1e-4) ** gamma * expo
    cast = 1.0 + (torch.rand(k, 3, 1, 1, device=dev) - 0.5) * 0.3
    warm = torch.rand(k, 1, 1, 1, device=dev) < 0.5
    tint = torch.where(
        warm,
        torch.tensor([1.15, 1.0, 0.8], device=dev).view(1, 3, 1, 1),
        torch.tensor([0.9, 1.0, 1.15], device=dev).view(1, 3, 1, 1),
    )
    z = z * cast * tint
    yy = torch.linspace(0, 1, h, device=dev).view(1, h, 1)
    xx = torch.linspace(0, 1, w, device=dev).view(1, 1, w)
    for _ in range(2):
        cx = torch.rand(k, 1, 1, device=dev)
        cy = 0.35 + torch.rand(k, 1, 1, device=dev) * 0.4
        rad = 0.02 + torch.rand(k, 1, 1, device=dev) * 0.08
        amp = torch.rand(k, 1, 1, device=dev) * 0.9
        blob = amp * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad**2))
        z = z + blob[:, None] * torch.tensor([1.0, 0.95, 0.85], device=dev).view(1, 3, 1, 1)
    z = z + torch.randn_like(z) * (0.01 + 0.04 * z.clamp(min=0).sqrt())
    x = x.clone()
    x[sel] = z.clamp(0, 1)
    return x


def predict(model, x: torch.Tensor, dev, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    with (
        torch.no_grad(),
        torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"),
    ):
        for i in range(0, len(x), bs):
            xb = x[i : i + bs].to(dev).float() / 255.0
            out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def train_one(args, x, y, idx, dev, log):
    model = build_torch_model(args.backbone, pretrained=not args.no_pretrained).to(dev)
    counts = torch.bincount(y[idx], minlength=len(CNN_CLASSES)).float()
    if args.hflip:
        lr_sum = counts[0] + counts[2]
        counts[0] = counts[2] = lr_sum / 2
    sw = (1.0 / counts.clamp(min=1))[y[idx]]
    cw = (counts.sum() / counts.clamp(min=1)) ** args.cw_power
    cw = (cw / cw.mean()).to(dev)
    head = [p for n, p in model.named_parameters() if n.startswith(args.head_prefix)]
    hid = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in hid]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 5}],
        weight_decay=args.wd,
    )
    steps = args.steps if args.steps else args.epochs * max(1, len(idx) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr, args.lr * 5], total_steps=steps, pct_start=0.1
    )
    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    model.train()
    for step in range(steps):
        pick = idx[torch.multinomial(sw, args.bs, replacement=True, generator=gen)]
        xb, yb = augment(x[pick].to(dev, non_blocking=True), y[pick].to(dev), bool(args.hflip))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(xb)
        loss = F.cross_entropy(logits.float(), yb, weight=cw, label_smoothing=args.smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            log(f"step {step + 1}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s")
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default="mobilenet_v3_large")
    ap.add_argument("--hflip", type=int, default=1)
    ap.add_argument("--mode", choices=["cv", "final", "both"], default="cv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-map", help="Frozen JSON mapping location cluster to CV fold")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--cw-power", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.head_prefix = "net.fc" if args.backbone.startswith("resnet") else "net.classifier"
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "train.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    rows, x, y = load_pack(args.pack, args.limit or None)
    args.size_wh = [int(x.shape[3]), int(x.shape[2])]
    if dev.type == "cuda":
        x = x.pin_memory()
    log(f"config {vars(args)}")
    audit = audit_rows(rows)
    log(f"training support by independent locations: {audit}")
    with open(os.path.join(args.out, "pack_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    if args.fold_map:
        with open(args.fold_map) as f:
            fold_map = json.load(f)
        folds = np.asarray([fold_map[str(r["cluster"])] for r in rows], dtype=np.int64)
        if set(folds.tolist()) != set(range(args.folds)):
            raise ValueError("Frozen fold map does not cover all folds")
    else:
        folds = assign_folds(
            [r["cluster"] for r in rows], [r["movement"] for r in rows], args.folds
        )
    if args.mode in ("cv", "both"):
        validate_folds(rows, folds, args.folds)
    for f in range(args.folds):
        counts = Counter(r["movement"] for r, g in zip(rows, folds, strict=True) if g == f)
        log(f"fold {f}: {dict(counts)}")

    if args.mode in ("cv", "both"):
        oof = np.zeros((len(rows), len(CNN_CLASSES)), dtype=np.float32)
        for f in range(args.folds):
            tr = torch.from_numpy(np.flatnonzero(folds != f))
            te = np.flatnonzero(folds == f)
            model = train_one(args, x, y, tr, dev, lambda m, f=f: log(f"[fold {f}] {m}"))
            oof[te] = predict(model, x[te], dev)
            acc = (oof[te].argmax(1) == y.numpy()[te]).mean()
            log(f"[fold {f}] argmax acc {acc:.3f}")
        np.savez(
            os.path.join(args.out, "oof.npz"),
            logits=oof,
            folds=folds,
            y=y.numpy(),
            segment=np.array([r["segment_id"] for r in rows]),
            timestamp=np.array([r["timestamp"] for r in rows]),
        )
    if args.mode in ("final", "both"):
        model = train_one(args, x, y, torch.arange(len(rows)), dev, lambda m: log(f"[final] {m}"))
        torch.save(
            {"backbone": args.backbone, "state_dict": model.state_dict(), "config": vars(args)},
            os.path.join(args.out, "final.pt"),
        )
    log("done")


if __name__ == "__main__":
    main()
