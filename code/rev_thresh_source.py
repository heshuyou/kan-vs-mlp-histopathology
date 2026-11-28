# -*- coding: utf-8 -*-
"""Source-fitted threshold transfer (review R1/M2, roadmap R9).

The reported recovery figure (bacc_opt) chooses the threshold on the target
partition it then scores.  This script asks what a deployment could obtain:
the threshold is fitted on a held-out part of the SOURCE domain (LC25000 colon,
classes 0/1) and transferred unchanged to the target (CRC TUM/NORM).

For each source/head/seed it reports, on the prior-balanced target sample:
  bacc_argmax   threshold 0.5 / argmax, as in the manuscript
  bacc_srcfit   threshold = argmax of balanced accuracy on the held-out source slice
  bacc_opt      best threshold on the target itself (oracle upper bound)
  auroc         threshold-free
  t_srcfit      the transferred threshold
  src_bacc_fit  balanced accuracy on the source slice at that threshold (sanity)
"""
import os, sys, json, argparse, gc
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

KAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KAN)
from crc_cross_v2 import _head_builders, TARGET_CLASSES
from rerun_protocol_fm import load_feats
from clean_lc25000_heads import set_seed, DEVICE
from diag_threshold import train_logits, best_bacc

BASE = os.path.dirname(KAN)
SEEDS = [42, 123, 2024, 7, 99, 100]


def bacc_at(P1, Y, t):
    pred = (P1 >= t).astype(int)
    rec = [float(((pred == c) & (Y == c)).sum() / max((Y == c).sum(), 1)) for c in (0, 1)]
    return float(np.mean(rec)) * 100


def fit_threshold(P1, Y):
    cand = np.quantile(P1, np.linspace(0.01, 0.99, 199))
    best, bt = -1.0, 0.5
    for t in cand:
        b = bacc_at(P1, Y, t)
        if b > best:
            best, bt = b, float(t)
    return bt, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="dinov2l,phikon,uni,virchow2")
    ap.add_argument("--heads", default="cheb,wide,bspline,wide_bs")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", default="rev_thresh_source.json")
    args = ap.parse_args()

    out_path = os.path.join(KAN, args.out)
    res = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    for src in args.sources.split(","):
        if src in res:
            print("skip", src, flush=True)
            continue
        X, Y, tr_idx, rep_idx = load_feats(os.path.join(KAN, f"lc25000_feats_{src}.npz"),
                                           "train_clean.txt", "val_clean.txt")
        keep = np.where((Y == 0) | (Y == 1))[0]
        colon = np.array([i for i in np.concatenate([tr_idx, rep_idx]) if i in set(keep.tolist())])
        # internal 80/20 split of the source colon pool; threshold fitted on the 20 %
        rng = np.random.RandomState(0)
        perm = rng.permutation(colon)
        n_fit = int(round(len(perm) * 0.2))
        fit_idx, trn_idx = perm[:n_fit], perm[n_fit:]
        Xtr, Ytr = X[trn_idx], Y[trn_idx].astype(np.int64)
        Xfit, Yfit = X[fit_idx], Y[fit_idx].astype(np.int64)

        z = np.load(os.path.join(KAN, f"crc9_feats_{src}.npz"), allow_pickle=True)
        Xt, Yt = z["X"].astype(np.float32), z["labels"].astype(np.int64)
        tn = np.isin(Yt, [TARGET_CLASSES["TUM"], TARGET_CLASSES["NORM"]])
        Xte_all = Xt[tn]
        Yte_all = np.where(Yt[tn] == TARGET_CLASSES["TUM"], 0, 1).astype(np.int64)
        tum = np.where(Yte_all == 0)[0]; nor = np.where(Yte_all == 1)[0]
        n_bal = min(len(tum), len(nor))

        builders = _head_builders(X.shape[1])
        rows = {}
        for seed in SEEDS[:args.seeds]:
            rng2 = np.random.RandomState(seed)
            bal = np.concatenate([rng2.choice(tum, n_bal, replace=False),
                                  rng2.choice(nor, n_bal, replace=False)])
            Xte, Yte = Xte_all[bal], Yte_all[bal]
            for h in args.heads.split(","):
                set_seed(seed)
                # train on source train slice; predict on source fit slice and on target
                head = builders[h]()
                head = head.to(DEVICE)
                import torch.nn as nn, torch.optim as optim
                from torch.utils.data import DataLoader, TensorDataset
                dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                                batch_size=256, shuffle=True)
                opt = optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
                sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
                crit = nn.CrossEntropyLoss(label_smoothing=0.1)
                for _ in range(15):
                    head.train()
                    for xb, yb in dl:
                        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                        opt.zero_grad(); crit(head(xb), yb).backward(); opt.step()
                    sch.step()
                head.eval()
                def probs(A):
                    P = []
                    with torch.no_grad():
                        for s in range(0, len(A), 512):
                            lg = head(torch.from_numpy(A[s:s + 512]).to(DEVICE)).float()
                            P.append(torch.softmax(lg, 1).cpu().numpy())
                    return np.concatenate(P)
                Psrc = probs(Xfit); Ptgt = probs(Xte)
                t_src, src_b = fit_threshold(Psrc[:, 1], Yfit)
                r = dict(bacc_argmax=bacc_at(Ptgt[:, 1], Yte, 0.5),
                         bacc_srcfit=bacc_at(Ptgt[:, 1], Yte, t_src),
                         bacc_opt=best_bacc(Ptgt[:, 1], Yte),
                         auroc=float(roc_auc_score(Yte, Ptgt[:, 1])) * 100,
                         t_srcfit=t_src, src_bacc_fit=src_b)
                rows.setdefault(h, []).append(r)
                print(f"  {src:9s} seed {seed:>4d} {h:9s} argmax {r['bacc_argmax']:6.2f} "
                      f"srcfit {r['bacc_srcfit']:6.2f} (t={t_src:.3f}) opt {r['bacc_opt']:6.2f} "
                      f"auroc {r['auroc']:6.2f}", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        res[src] = {h: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for h, v in rows.items()}
        res[src]["n_seeds"] = len(SEEDS[:args.seeds])
        json.dump(res, open(out_path, "w", encoding="utf-8"), indent=2)
        print("saved", src, flush=True)
    print("done", args.out)


if __name__ == "__main__":
    main()
