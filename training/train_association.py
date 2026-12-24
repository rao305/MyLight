"""Train the learned lane-to-signal pair scorers (Phase 4).

Trains a HistGradientBoostingClassifier and a small PyTorch MLP on the train
split of the frozen OpenLane-V2 split, tunes the query-level decision
thresholds on val only, picks the scorer with the better val utility and saves
both under training/artifacts/association/. The held-out split is not read.

Training pairs mix ground-truth boxes (with ground-truth colours and with
classifier outputs) and detector boxes, each with and without projected lane
geometry so the scorer also works when lane geometry is missing.

Usage:
    python training/train_association.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn

from mylight.association.evaluate import (
    MODES,
    record_features,
    run_learned,
    score_records,
    tune_thresholds,
    utility,
)
from mylight.association.features import N_FEATURES
from mylight.association.learned import HGBPairScorer, MLPPairScorer, save_config

TUNE_MODES = ("oracle_boxes_classifier", "end_to_end")


MIXED_COLOR_WEIGHT = 5.0


def mixed_colors(rec: dict) -> bool:
    """True when the frame's lights show more than one known colour."""
    return len({g["gt_color"] for g in rec["gt"]} & {"RED", "YELLOW", "GREEN"}) > 1


def pair_matrix(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ws = [], [], []
    for rec in records:
        weight = MIXED_COLOR_WEIGHT if mixed_colors(rec) else 1.0
        for mode in MODES:
            for use_lane in (True, False):
                _, x, y = record_features(rec, mode, use_lane)
                if len(x):
                    xs.append(x)
                    ys.append(y)
                    ws.append(np.full(len(y), weight, dtype=np.float32))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


class PairMLP(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        self.l1 = nn.Linear(n_in, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = (x - self.mean) / self.std
        h = self.drop(torch.relu(self.l1(h)))
        h = self.drop(torch.relu(self.l2(h)))
        return self.l3(h)

    def to_scorer(self) -> MLPPairScorer:
        sd = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        return MLPPairScorer(
            {
                "mean": sd["mean"],
                "std": sd["std"],
                "w1": sd["l1.weight"],
                "b1": sd["l1.bias"],
                "w2": sd["l2.weight"],
                "b2": sd["l2.bias"],
                "w3": sd["l3.weight"],
                "b3": sd["l3.bias"],
            }
        )


def train_mlp(x, y, w, xv, yv, epochs: int, seed: int = 0) -> tuple[PairMLP, list[dict]]:
    from sklearn.metrics import average_precision_score

    torch.manual_seed(seed)
    model = PairMLP(x.shape[1])
    model.mean.copy_(torch.from_numpy(x.mean(0)))
    model.std.copy_(torch.from_numpy(x.std(0) + 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_weight = torch.tensor([(len(y) - y.sum()) / max(1, y.sum())], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    wt = torch.from_numpy(w / w.mean())
    xvt = torch.from_numpy(xv)
    gen = torch.Generator().manual_seed(seed)
    log, best_state, best_ap = [], None, -1.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for s in range(0, len(perm), 256):
            idx = perm[s : s + 256]
            loss = (loss_fn(model(xt[idx])[:, 0], yt[idx]) * wt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xvt)[:, 0]).numpy()
        ap = float(average_precision_score(yv, pv))
        log.append({"epoch": ep + 1, "train_loss": total / len(xt), "val_pair_ap": round(ap, 4)})
        if ap > best_ap:
            best_ap, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="/workspace/mylight-data/p4/association_records.pkl")
    ap.add_argument("--out-dir", default="training/artifacts/association")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    torch.set_num_threads(4)
    with open(args.records, "rb") as f:
        records = pickle.load(f)
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    x, y, w = pair_matrix(train)
    xv, yv, _ = pair_matrix(val)
    print("train pairs", x.shape, int(y.sum()), "val pairs", xv.shape, int(yv.sum()), flush=True)
    assert x.shape[1] == N_FEATURES
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    ).fit(x, y, sample_weight=w)
    hgb_scorer = HGBPairScorer(hgb)
    hgb_time = time.time() - t0
    t0 = time.time()
    mlp, mlp_log = train_mlp(x, y, w, xv, yv, args.epochs)
    mlp_time = time.time() - t0
    mlp_scorer = mlp.to_scorer()
    # the NumPy port must reproduce the PyTorch model
    with torch.no_grad():
        ref = torch.sigmoid(mlp(torch.from_numpy(xv[:512]))[:, 0]).numpy()
    port_diff = float(np.abs(ref - mlp_scorer.predict_proba(xv[:512])).max())
    assert port_diff < 1e-4, port_diff

    summary = {
        "train_records": len(train),
        "val_records": len(val),
        "train_pairs": int(len(y)),
        "train_positive_pairs": int(y.sum()),
        "val_pairs": int(len(yv)),
        "val_positive_pairs": int(yv.sum()),
        "pair_sets": "3 input modes x {with lane geometry, without} per record",
        "mixed_colour_frame_weight": MIXED_COLOR_WEIGHT,
        "train_mixed_colour_records": sum(mixed_colors(r) for r in train),
        "val_mixed_colour_records": sum(mixed_colors(r) for r in val),
        "hgb_fit_seconds": round(hgb_time, 1),
        "mlp_fit_seconds": round(mlp_time, 1),
        "mlp_numpy_port_max_abs_diff": port_diff,
        "mlp_best_val_pair_ap": max(e["val_pair_ap"] for e in mlp_log),
        "scorers": {},
    }
    thresholds = {}
    for name, scorer in (("hgb", hgb_scorer), ("mlp", mlp_scorer)):
        sets = [score_records(val, m, scorer) for m in TUNE_MODES]
        th, u = tune_thresholds(sets)
        thresholds[name] = th
        per_mode = {}
        for m, s in zip(TUNE_MODES, sets, strict=True):
            res = run_learned(s, th)
            per_mode[m] = {
                "utility": utility(res["query"]),
                "coverage": res["query"]["coverage"],
                "accuracy_at_coverage": res["query"]["accuracy_at_coverage"],
                "wrong_lane_green_events": res["query"]["wrong_lane_green_events"],
                "pair_ap": res["pair"]["average_precision"],
            }
        summary["scorers"][name] = {
            "thresholds": vars(th),
            "val_pooled_utility": u,
            "val": per_mode,
        }
        print(name, vars(th), u, json.dumps(per_mode), flush=True)
    best = max(("hgb", "mlp"), key=lambda k: summary["scorers"][k]["val_pooled_utility"])
    summary["chosen_scorer"] = best
    summary["choice_rule"] = (
        "higher pooled val utility = correct - 2 x wrong(non-green) - 6 x wrong-lane green, "
        "over oracle_boxes_classifier and end_to_end val queries"
    )
    hgb_scorer.save(os.path.join(args.out_dir, "hgb.pkl"))
    mlp_scorer.save(os.path.join(args.out_dir, "mlp.npz"))
    torch.save(mlp.state_dict(), os.path.join(args.out_dir, "mlp.pt"))
    save_config(
        args.out_dir,
        best,
        thresholds[best],
        {"thresholds_by_scorer": {k: vars(v) for k, v in thresholds.items()}},
    )
    with open(os.path.join(args.out_dir, "train_log.jsonl"), "w") as f:
        for e in mlp_log:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("chosen", best)


if __name__ == "__main__":
    main()
