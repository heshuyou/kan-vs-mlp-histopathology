# -*- coding: utf-8 -*-
"""Cross-dataset experiment, v2 (addresses editor point 4):
    Source: LC25000 colon (colon_aca=0 / colon_n=1). Target: TUM(->0)/NORM(->1) of CRC-VAL-HE-7K.
    Three changes relative to v1:
        1) prior balance: both the natural prior (TUM 1233 : NORM 741) and balanced subsampling
           (NORM 741 : TUM 741) are reported, with the balanced version as the headline;
              the TUM subset is redrawn per seed to avoid artefacts of one fixed subset.
        2) metrics are threshold-free and class-balanced: AUROC, balanced accuracy, per-class
           recall and MCC; accuracy is no longer the primary metric.
        3) the framing is decision-boundary stability rather than generalization.
    The six heads match the main experiment (probe/narrow/cheb/wide/bspline/wide_bs) and are
    strictly parameter-matched.

Usage:
  python crc_cross_v2.py --src dinov2l --seeds 20 --out crossv2_dinov2l.json
  python crc_cross_v2.py --src resnet50 --legacy --seeds 20 --out crossv2_resnet50.json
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

from rerun_protocol_fm import (build_cheb_head, build_bspline_head, ChebFast,
                               load_feats, norm_rel, DEFAULT_SEEDS)
from clean_lc25000_heads import build_mlp_head, build_mlp_matched, set_seed, n_params, DEVICE
import rerun_protocol as rp

TARGET_CLASSES = {"TUM": 8, "NORM": 6}      # label ids inside the crc9 npz


def _head_builders(d_in, n_cls=2):
    ref_cheb = build_cheb_head(d_in, n_cls)
    ref_bs = build_bspline_head(d_in, n_cls)
    return {
        "probe": lambda: nn.Sequential(nn.Linear(d_in, n_cls)),
        "narrow": lambda: build_mlp_head(d_in, n_cls),
        "cheb": lambda: build_cheb_head(d_in, n_cls),
        "wide": lambda: build_mlp_matched(d_in, n_cls, n_params(ref_cheb))[0],
        "bspline": lambda: build_bspline_head(d_in, n_cls),
        "wide_bs": lambda: build_mlp_matched(d_in, n_cls, n_params(ref_bs))[0],
    }


def train_eval(head, Xtr, Ytr, Xte, Yte, epochs=15, bs=256):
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
    probs = []
    with torch.no_grad():
        for s in range(0, len(Xte), 512):
            logits = head(torch.from_numpy(Xte[s:s + 512]).to(DEVICE))
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(probs)


def metrics(P, Y):
    """P: [N,2] probabilities; Y: 0=TUM. NORM is taken as the positive class because the positive
    concept is more natural as "normal vs tumour"; index 1 therefore equals NORM."""
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    pred = P.argmax(1)
    acc = float((pred == Y).mean())
    rec = [float(((pred == c) & (Y == c)).sum() / max((Y == c).sum(), 1)) for c in (0, 1)]
    bacc = float(np.mean(rec))
    try:
        auroc = float(roc_auc_score(Y, P[:, 1]))
    except Exception:
        auroc = float("nan")
    mcc = float(matthews_corrcoef(Y, pred))
    return {"acc": acc * 100, "bacc": bacc * 100, "auroc": auroc * 100,
            "rec_tum": rec[0] * 100, "rec_norm": rec[1] * 100, "mcc": mcc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--legacy", action="store_true", help="use colon_gen_feats.npz (ResNet50 only, legacy cache)")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ---- source-domain features ----
    if args.legacy:
        d = np.load(os.path.join(KAN, "colon_gen_feats.npz"))
        Xtr, Ytr = d["Xtr"].astype(np.float32), d["Ytr"].astype(np.int64)
        Xte_all, Yte_all = d["Xte"].astype(np.float32), d["Yte"].astype(np.int64)
        src_dim = Xtr.shape[1]
        print(f"legacy: source {Xtr.shape} target {Xte_all.shape}", flush=True)
    else:
        X, Y, tr_idx, rep_idx = load_feats(os.path.join(KAN, f"lc25000_feats_{args.src}.npz"),
                                          "train_clean.txt", "val_clean.txt")
        keep = np.where((Y == 0) | (Y == 1))[0]           # keep only the two colon classes
        src_all = np.array([i for i in np.concatenate([tr_idx, rep_idx]) if i in set(keep.tolist())])
        Xtr, Ytr = X[src_all], Y[src_all].astype(np.int64)
        src_dim = X.shape[1]
        # ---- target-domain features ----
        z = np.load(os.path.join(KAN, f"crc9_feats_{args.src}.npz"), allow_pickle=True)
        Xt, Yt = z["X"].astype(np.float32), z["labels"].astype(np.int64)
        tn = np.isin(Yt, [TARGET_CLASSES["TUM"], TARGET_CLASSES["NORM"]])
        Xte_all = Xt[tn]
        Yte_all = np.where(Yt[tn] == TARGET_CLASSES["TUM"], 0, 1).astype(np.int64)
        print(f"{args.src}: source {Xtr.shape} target {Xte_all.shape}", flush=True)

    assert src_dim == Xte_all.shape[1], f"dimension mismatch {src_dim} vs {Xte_all.shape[1]}"

    builders = _head_builders(src_dim)
    heads = list(builders)
    params = {h: n_params(builders[h]()) for h in heads}
    print("params", params, flush=True)

    tum_idx = np.where(Yte_all == 0)[0]
    norm_idx = np.where(Yte_all == 1)[0]
    n_bal = min(len(tum_idx), len(norm_idx))

    seeds = DEFAULT_SEEDS[:args.seeds]
    res = {h: {"natural": [], "balanced": []} for h in heads}
    for seed in seeds:
        rng = np.random.RandomState(seed)
        bal = np.concatenate([rng.choice(tum_idx, n_bal, replace=False), norm_idx])
        for cond, idx in (("natural", np.arange(len(Yte_all))), ("balanced", bal)):
            Xt_, Yt_ = Xte_all[idx], Yte_all[idx]
            for h in heads:
                set_seed(seed)
                P = train_eval(builders[h](), Xtr, Ytr, Xt_, Yt_, args.epochs)
                res[h][cond].append(metrics(P, Yt_))
        a = res[heads[0]]["balanced"][-1]
        print(f"  seed {seed:>4d} | cheb bacc {res['cheb']['balanced'][-1]['bacc']:.2f} "
              f"auroc {res['cheb']['balanced'][-1]['auroc']:.2f} | wide bacc {res['wide']['balanced'][-1]['bacc']:.2f} "
              f"auroc {res['wide']['balanced'][-1]['auroc']:.2f}", flush=True)

    from scipy import stats
    out = {"src": args.src, "seeds": len(seeds), "params": params,
           "n_source": int(len(Ytr)), "n_target_natural": int(len(Yte_all)), "n_target_balanced": int(2 * n_bal),
           "res": res, "summary": {}}
    for cond in ("natural", "balanced"):
        for h in heads:
            for m in ("acc", "bacc", "auroc", "rec_tum", "rec_norm", "mcc"):
                v = np.array([r[m] for r in res[h][cond]])
                out["summary"].setdefault(cond, {}).setdefault(h, {})[m] = [float(v.mean()), float(v.std(ddof=1))]
        for h in ("cheb", "bspline"):
            for m in ("bacc", "auroc"):
                a = np.array([r[m] for r in res[h][cond]])
                b = np.array([r[m] for r in res["wide" if h == "cheb" else "wide_bs"][cond]])
                t, p = stats.ttest_rel(a, b)
                out["summary"][cond][h].setdefault("vs_wide", {})[m] = {"diff": float((a - b).mean()), "p": float(p)}
    json.dump(out, open(os.path.join(KAN, args.out), "w", encoding="utf-8"), indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
