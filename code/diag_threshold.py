# -*- coding: utf-8 -*-
"""Threshold diagnostics: in cross-domain v2 the balanced accuracy of cheb/bspline collapses
while AUROC does not, so the question is whether the ranking or only the threshold degraded.

Reported for every head:
    bacc_argmax     - the current convention (0.5 threshold / argmax)
    bacc_opt        - the optimal threshold, swept on this test set (optimistic; only used to
                      judge whether the ranking is adequate)
    auroc           - ranking ability
    logit_abs_mean  - output magnitude (KAN outputs grow with input magnitude; a candidate mechanism)
    margin          - median between-class probability gap
    frac_sat        - fraction of softmax probabilities above 0.99 or below 0.01 (saturation)

Usage: python diag_threshold.py --src phikon --seeds 2 --out diag_phikon.json
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

KAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KAN)
BASE = os.path.dirname(KAN)

from crc_cross_v2 import _head_builders, TARGET_CLASSES
from rerun_protocol_fm import load_feats, DEFAULT_SEEDS
from clean_lc25000_heads import set_seed, n_params, DEVICE


def train_logits(head, Xtr, Ytr, Xte, epochs=15, bs=256):
    head = head.to(DEVICE)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)), batch_size=bs, shuffle=True)
    opt = optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        head.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            crit(head(xb), yb).backward()
            opt.step()
        sch.step()
    head.eval()
    out, probs = [], []
    with torch.no_grad():
        for s in range(0, len(Xte), 512):
            lg = head(torch.from_numpy(Xte[s:s + 512]).to(DEVICE)).float()
            out.append(lg.cpu().numpy())
            probs.append(torch.softmax(lg, 1).cpu().numpy())
    return np.concatenate(out), np.concatenate(probs)


def best_bacc(P1, Y):
    """Sweep the threshold on P(class 1) and keep the maximum balanced accuracy (an optimistic bound)."""
    cand = np.unique(np.round(P1, 6))
    if len(cand) > 400:
        cand = np.quantile(P1, np.linspace(0, 1, 400))
    best = 0.0
    for t in cand:
        pred = (P1 >= t).astype(int)
        rec = [float(((pred == c) & (Y == c)).sum() / max((Y == c).sum(), 1)) for c in (0, 1)]
        best = max(best, float(np.mean(rec)))
    return best * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    X, Y, tr_idx, rep_idx = load_feats(os.path.join(KAN, f"lc25000_feats_{args.src}.npz"),
                                       "train_clean.txt", "val_clean.txt")
    keep = np.where((Y == 0) | (Y == 1))[0]
    src_all = np.array([i for i in np.concatenate([tr_idx, rep_idx]) if i in set(keep.tolist())])
    Xtr, Ytr = X[src_all], Y[src_all].astype(np.int64)

    z = np.load(os.path.join(KAN, f"crc9_feats_{args.src}.npz"), allow_pickle=True)
    Xt, Yt = z["X"].astype(np.float32), z["labels"].astype(np.int64)
    tn = np.isin(Yt, [TARGET_CLASSES["TUM"], TARGET_CLASSES["NORM"]])
    Xte_all = Xt[tn]
    Yte_all = np.where(Yt[tn] == TARGET_CLASSES["TUM"], 0, 1).astype(np.int64)

    builders = _head_builders(X.shape[1])
    heads = list(builders)
    print(f"{args.src}: src {Xtr.shape} -> tgt {Xte_all.shape} | params {[ (h, n_params(builders[h]())) for h in heads ]}", flush=True)

    tum = np.where(Yte_all == 0)[0]
    nor = np.where(Yte_all == 1)[0]
    n_bal = min(len(tum), len(nor))
    from sklearn.metrics import roc_auc_score, matthews_corrcoef

    res = {}
    for seed in DEFAULT_SEEDS[:args.seeds]:
        rng = np.random.RandomState(seed)
        bal = np.concatenate([rng.choice(tum, n_bal, replace=False), rng.choice(nor, n_bal, replace=False)])
        Xte, Yte = Xte_all[bal], Yte_all[bal]
        for h in heads:
            set_seed(seed)
            LG, P = train_logits(builders[h](), Xtr, Ytr, Xte, args.epochs)
            pred = P.argmax(1)
            rec = [float(((pred == c) & (Yte == c)).sum() / max((Yte == c).sum(), 1)) for c in (0, 1)]
            margin = P[:, 1] - P[:, 0]
            rec_h = {
                "bacc_argmax": float(np.mean(rec)) * 100,
                "bacc_opt": best_bacc(P[:, 1], Yte),
                "auroc": float(roc_auc_score(Yte, P[:, 1])) * 100,
                "mcc": float(matthews_corrcoef(Yte, pred)),
                "logit_abs_mean": float(np.abs(LG).mean()),
                "prob_pos_class": [float(P[Yte == c, 1].mean()) for c in (0, 1)],
                "frac_sat": float(((P[:, 1] > 0.99) | (P[:, 1] < 0.01)).mean()) * 100,
            }
            res.setdefault(h, []).append(rec_h)
        r = res["cheb"][-1]
        print(f"  seed {seed:>4d} | cheb bacc {r['bacc_argmax']:.2f} opt {r['bacc_opt']:.2f} "
              f"auroc {r['auroc']:.2f} |logit| {r['logit_abs_mean']:.2f} sat {r['frac_sat']:.1f}% | "
              f"wide bacc {res['wide'][-1]['bacc_argmax']:.2f} opt {res['wide'][-1]['bacc_opt']:.2f}", flush=True)

    out = {"src": args.src, "seeds": args.seeds, "heads": {}}
    for h, rows in res.items():
        out["heads"][h] = {m: [float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows], ddof=1))]
                           for m in ("bacc_argmax", "bacc_opt", "auroc", "mcc", "logit_abs_mean", "frac_sat")}
        out["heads"][h]["prob_pos_class"] = [float(np.mean([r["prob_pos_class"][i] for r in rows])) for i in (0, 1)]
    out["raw"] = res
    json.dump(out, open(os.path.join(KAN, args.out), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for h in ("probe", "cheb", "wide", "bspline", "wide_bs"):
        v = out["heads"][h]
        print(f"{h:9s} bacc_argmax {v['bacc_argmax'][0]:6.2f}  bacc_opt {v['bacc_opt'][0]:6.2f}  "
              f"auroc {v['auroc'][0]:6.2f}  |logit| {v['logit_abs_mean'][0]:6.2f}  sat {v['frac_sat'][0]:5.1f}%")
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
