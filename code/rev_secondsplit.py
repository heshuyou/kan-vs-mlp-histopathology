# -*- coding: utf-8 -*-
"""Second-split replication (review R3, roadmap R3).

Same heads, same hyper-parameters, same three-way protocol as the reported runs,
but a different 80/20 partition drawn from the cleaned pool.  Two settings:
  lc   LC25000 / ResNet50    Chebyshev vs width-matched MLP   (reported: -0.094 pp)
  crc  CRC-VAL-HE-7K / DINOv2-L  B-spline vs width-matched MLP (reported: +0.870 pp)
For each split we draw the partition, carve the 10 % selection slice out of the
training half, train both heads for a fixed seed list, and store per-seed results.

Usage:
  python rev_secondsplit.py --dataset lc  --splits 3 --seeds 8
  python rev_secondsplit.py --dataset crc --splits 3 --seeds 6
"""
import os, sys, json, argparse, time, gc
import numpy as np
import torch

KAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KAN)
import rerun_protocol as rp
from rerun_protocol_fm import build_cheb_head, build_bspline_head
from clean_lc25000_heads import build_mlp_matched
from clean_lc25000_heads import n_params

BASE = os.path.dirname(KAN)
SEEDS = [42, 123, 2024, 7, 99, 100, 200]


def stratified(y, frac, rng):
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        idx.append(rng.permutation(ci)[:max(1, int(round(len(ci) * frac)))])
    return np.concatenate(idx)


def build_partition(y, split_seed, frac_train=0.8):
    rng = np.random.RandomState(split_seed)
    perm = rng.permutation(len(y))
    tr, rep = [], []
    for c in np.unique(y):
        ci = perm[np.isin(perm, np.where(y == c)[0])]
        k = int(round(len(ci) * frac_train))
        tr.append(ci[:k]); rep.append(ci[k:])
    tr = np.concatenate(tr); rep = np.concatenate(rep)
    sel = tr[stratified(y[tr], 0.10, np.random.RandomState(split_seed + 1))]
    keep = np.array([i for i in tr if i not in set(sel.tolist())])
    return keep, sel, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["lc", "crc"], required=True)
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--split-seed0", type=int, default=101)
    args = ap.parse_args()

    if args.dataset == "lc":
        d = np.load(os.path.join(KAN, "lc25000_feats_resnet50.npz"), allow_pickle=True)
        if "X" in d.files:
            X = d["X"].astype(np.float32); Y = d["labels"].astype(np.int64)
            tr_list = set(r[0] for r in rp.read_list(os.path.join(BASE, "train_clean.txt")))
            va_list = set(r[0] for r in rp.read_list(os.path.join(BASE, "val_clean.txt")))
            from rerun_protocol_fm import norm_rel
            P = np.array([norm_rel(str(p), BASE) for p in d["paths"]])
            pool = np.array([i for i, p in enumerate(P) if p in tr_list or p in va_list])
            X, Y = X[pool], Y[pool]
        else:
            # old cache: Xtr/Xva already hold the cleaned 23,720-image pool in list order
            X = np.vstack([d["Xtr"], d["Xva"]]).astype(np.float32)
            Y = np.concatenate([d["Ytr"], d["Yva"]]).astype(np.int64)
        n_cls, batch, select, tag = 5, 512, "acc", "lc_r50_cheb"
    else:
        d = np.load(os.path.join(KAN, "crc9_feats_dinov2l.npz"), allow_pickle=True)
        X = d["X"].astype(np.float32); Y = d["labels"].astype(np.int64)
        n_cls, batch, select, tag = int(Y.max()) + 1, 256, "f1", "crc_dino_bs"

    print(f"{tag}: pool {X.shape} n_cls {n_cls}", flush=True)
    out_path = os.path.join(KAN, f"rev_secondsplit_{tag}.json")
    res = {"tag": tag, "seeds": SEEDS[:args.seeds], "splits": []}
    if os.path.exists(out_path):
        res = json.load(open(out_path, encoding="utf-8"))

    for s in range(args.splits):
        split_seed = args.split_seed0 + s * 1000
        if any(r["split_seed"] == split_seed for r in res["splits"]):
            continue
        tr, sel, rep = build_partition(Y, split_seed)
        Xtr, Ytr = X[tr], Y[tr]
        Xsel, Ysel = X[sel], Y[sel]
        Xrep, Yrep = X[rep], Y[rep]
        if args.dataset == "lc":
            ref = build_cheb_head(X.shape[1], n_cls)
            wide, H = build_mlp_matched(X.shape[1], n_cls, n_params(ref))
            builders = {"cheb": lambda: build_cheb_head(X.shape[1], n_cls),
                        "wide": lambda: build_mlp_matched(X.shape[1], n_cls, n_params(ref))[0]}
        else:
            ref = build_bspline_head(X.shape[1], n_cls)
            wide, H = build_mlp_matched(X.shape[1], n_cls, n_params(ref))
            builders = {"bspline": lambda: build_bspline_head(X.shape[1], n_cls),
                        "wide_bs": lambda: build_mlp_matched(X.shape[1], n_cls, n_params(ref))[0]}
        row = {"split_seed": split_seed, "n_train": int(len(tr)), "n_select": int(len(sel)),
               "n_report": int(len(rep)), "H": int(H), "res": {k: [] for k in builders}}
        t0 = time.time()
        for seed in SEEDS[:args.seeds]:
            for h, b in builders.items():
                acc, f1, _ = rp.train_with_retry(b, seed, Xtr, Ytr, Xsel, Ysel, Xrep, Yrep,
                                                 select=select, batch=batch, epochs=15)
                row["res"][h].append(float(acc))
                print(f"  split {split_seed} | seed {seed:>4d} | {h:<9s} {acc:.3f} | {time.time()-t0:.0f}s",
                      flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        ref_key = "wide" if args.dataset == "lc" else "wide_bs"
        kan_key = "cheb" if args.dataset == "lc" else "bspline"
        a = np.array(row["res"][kan_key]); b = np.array(row["res"][ref_key])
        row["diff_mean"] = float((a - b).mean())
        row["diff_sd"] = float((a - b).std(ddof=1))
        from scipy import stats
        row["p"] = float(stats.ttest_rel(a, b).pvalue)
        res["splits"].append(row)
        json.dump(res, open(out_path, "w", encoding="utf-8"), indent=2)
        print(f"  -> split {split_seed}: d = {row['diff_mean']:+.3f} pp (p = {row['p']:.3g})", flush=True)

    diffs = [r["diff_mean"] for r in res["splits"]]
    res["summary"] = {"diffs": diffs, "mean": float(np.mean(diffs)), "sd": float(np.std(diffs, ddof=1)),
                      "min": float(min(diffs)), "max": float(max(diffs))}
    json.dump(res, open(out_path, "w", encoding="utf-8"), indent=2)
    print("\nsecond-split summary:", json.dumps(res["summary"]), flush=True)


if __name__ == "__main__":
    main()
