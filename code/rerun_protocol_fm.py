# -*- coding: utf-8 -*-
"""
Run the parameter-matching audit on cached features from an arbitrary feature source (the
same three-way protocol as rerun_protocol.py).

Differences from rerun_protocol.py:
    * features come from lc25000_feats_<src>.npz (produced by extract_hf_feats.py, keys
      X/labels/paths)
        and are split by path membership in train_clean.txt / val_clean.txt;
    * --scale and --grid-range support the support-set factor experiment (both act on the KAN
      support set,
        and the MLP control must see the same --scale or the inputs are not identical);
    * --squash applies the Chebyshev logistic map to the whole input matrix, which is the
      bounded-input control of Section 4.11 (both heads are retrained on the same input);
    * --no-auto-wide-bs suppresses the automatic wide_bs head, which the quantile-grid control
      needs because there the matched MLP sees an unchanged input and its main-run result is
      reused instead of being retrained.

Usage:
  python rerun_protocol_fm.py --feats lc25000_feats_phikon.npz --out featsrc_phikon.json --seeds 20
  python rerun_protocol_fm.py --feats lc25000_feats_phikon.npz --out support_scale1.5.json \
         --scale 1.5 --heads narrow,wide,cheb,bspline --seeds 20
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import torch.nn as nn

KAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KAN)
BASE = os.path.dirname(KAN)

from clean_lc25000_heads import build_kan_head, build_mlp_head, build_mlp_matched, set_seed, n_params, DEVICE
from bspline_kan_experiment import BsplineKANLayer, BsplineKANBlock
import rerun_protocol as rp


# ---------------------------------------------------------------------------
# Mathematically equivalent to baselines.KANLayer but faster, using einsum.
# The original expands the coefficients to [B, out, in, d+1], which blows up to 800 million
# elements at 2048-d input,
# costing 200 s per seed; here basis[B,in,d+1] x coeff[out,in,d+1] is contracted in one step.
# ---------------------------------------------------------------------------
class ChebFast(nn.Module):
    def __init__(self, in_features, out_features, degree=5, dropout=0.1):
        super().__init__()
        self.degree = degree
        self.coefficients = nn.Parameter(torch.randn(out_features, in_features, degree + 1) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_normal_(self.coefficients, mode="fan_out", nonlinearity="linear")

    def forward(self, x):
        xs = 2.0 * torch.sigmoid(x) - 1.0
        t = [torch.ones_like(xs), xs]
        for _ in range(1, self.degree):
            t.append(2.0 * xs * t[-1] - t[-2])
        basis = torch.stack(t, dim=-1)                  # [B, in, d+1]
        out = torch.einsum("bid,oid->bo", basis, self.coefficients) + self.bias
        return self.dropout(out)


def _cblk(i, o, deg, drop, use_bn=True):
    class _B(nn.Module):
        def __init__(self):
            super().__init__()
            self.kan_layer = ChebFast(i, o, deg, drop)
            self.norm = nn.BatchNorm1d(o) if use_bn else nn.Identity()
            self.activation = nn.SiLU()

        def forward(self, x):
            return self.activation(self.norm(self.kan_layer(x)))
    return _B()


def build_cheb_head(d_in, n_cls, deg=5, drop=0.2):
    return nn.Sequential(_cblk(d_in, 128, deg, drop), _cblk(128, 64, deg, drop),
                         _cblk(64, 32, deg, drop), ChebFast(32, n_cls, deg, 0.0))

DEFAULT_SEEDS = rp.DEFAULT_SEEDS


def _blk(i, o, g, s, gr, drop):
    """BsplineKANBlock with a configurable grid_range (the original fixed it to [-1,1])."""
    b = BsplineKANBlock(i, o, g, s, drop)
    b.kan = BsplineKANLayer(i, o, g, s, gr)
    return b


def build_bspline_head(d_in, n_cls, grid_size=5, order=3, grid_range=(-1.0, 1.0)):
    gr = list(grid_range)
    return nn.Sequential(
        _blk(d_in, 128, grid_size, order, gr, 0.2),
        _blk(128, 64, grid_size, order, gr, 0.2),
        _blk(64, 32, grid_size, order, gr, 0.2),
        BsplineKANLayer(32, n_cls, grid_size, order, gr),
    )


def norm_rel(p, root):
    p = p.replace("\\", "/")
    root = root.replace("\\", "/").rstrip("/") + "/"
    return p[len(root):] if p.startswith(root) else p


def load_feats(npz, train_file, val_file):
    """Accepts both cache formats:
           new format (extract_hf_feats.py): X / labels / paths
           legacy format (clean_lc25000_heads.py): Xtr / Ytr / Xva / Yva, ordered as the two list files
    """
    d = np.load(npz, allow_pickle=True)
    tr = set(r[0] for r in rp.read_list(train_file))
    va = set(r[0] for r in rp.read_list(val_file))
    if "X" in d.files:
        X, Y = d["X"].astype(np.float32), d["labels"].astype(np.int64)
        P = np.array([norm_rel(str(p), BASE) for p in d["paths"]])
        tr_idx = np.array([i for i, p in enumerate(P) if p in tr])
        rep_idx = np.array([i for i, p in enumerate(P) if p in va])
    else:
        X = np.vstack([d["Xtr"], d["Xva"]]).astype(np.float32)
        Y = np.concatenate([d["Ytr"], d["Yva"]])
        n_tr = len(d["Xtr"])
        tr_idx = np.arange(n_tr)
        rep_idx = np.arange(n_tr, len(X))
    if len(tr_idx) == 0 or len(rep_idx) == 0:
        sys.exit(f"split failed: {len(tr_idx)} train / {len(rep_idx)} report; check list paths")
    return X, Y, tr_idx, rep_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-file", default="train_clean.txt")
    ap.add_argument("--val-file", default="val_clean.txt")
    ap.add_argument("--heads", default="probe,narrow,cheb,wide,bspline")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--scale", type=float, default=1.0, help="global invertible affine scaling, applied to both KAN and MLP")
    ap.add_argument("--squash", action="store_true",
                    help="apply the logistic map u=2*sigmoid(x)-1 used inside the Chebyshev head to the whole "
                         "input matrix, so every head sees the same bounded input")
    ap.add_argument("--grid-range", nargs=2, type=float, default=[-1.0, 1.0])
    ap.add_argument("--grid-size", type=int, default=5)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-auto-wide-bs", action="store_true",
                    help="do not append wide_bs automatically; used by the grid-range control, where the matched "
                         "MLP sees an unchanged input and its main-run result is reused")
    ap.add_argument("--no-gpu-check", action="store_true")
    args = ap.parse_args()

    X, Y, tr_all, rep_idx = load_feats(os.path.join(KAN, args.feats) if not os.path.isabs(args.feats) else args.feats,
                                       args.train_file, args.val_file)
    X = X * np.float32(args.scale)
    if args.squash:
        # the same logistic map the Chebyshev head applies inside every layer, here applied once
        # to the whole matrix so that each head receives an identical bounded input
        X = (2.0 / (1.0 + np.exp(-X.astype(np.float64))) - 1.0).astype(np.float32)
    n_cls = int(Y.max()) + 1
    rng = np.random.RandomState(0)
    sel_idx = tr_all[rp.stratified_indices(Y[tr_all], 0.10, rng)]
    tr_idx = np.array([i for i in tr_all if i not in set(sel_idx.tolist())])

    print(f"{args.feats}: dim {X.shape[1]} | train {len(tr_idx)} select {len(sel_idx)} report {len(rep_idx)} | "
          f"scale {args.scale} grid {args.grid_range} | n_cls {n_cls}", flush=True)

    Xtr, Ytr = X[tr_idx], Y[tr_idx]
    Xsel, Ysel = X[sel_idx], Y[sel_idx]
    Xrep, Yrep = X[rep_idx], Y[rep_idx]

    gr = tuple(args.grid_range)
    ref_cheb = build_cheb_head(X.shape[1], n_cls)
    ref_bs = build_bspline_head(X.shape[1], n_cls, args.grid_size, args.order, gr)
    builders = {
        "probe": lambda: nn.Sequential(nn.Linear(X.shape[1], n_cls)),
        "narrow": lambda: build_mlp_head(X.shape[1], n_cls),
        "cheb": lambda: build_cheb_head(X.shape[1], n_cls),
        "wide": lambda: build_mlp_matched(X.shape[1], n_cls, n_params(ref_cheb))[0],
        "bspline": lambda: build_bspline_head(X.shape[1], n_cls, args.grid_size, args.order, gr),
        "wide_bs": lambda: build_mlp_matched(X.shape[1], n_cls, n_params(ref_bs))[0],
    }
    heads = [h for h in args.heads.split(",") if h]
    if "bspline" in heads and "wide_bs" not in heads and not args.no_auto_wide_bs:
        heads.append("wide_bs")

    params = {h: n_params(builders[h]()) for h in heads}
    H_wide = build_mlp_matched(X.shape[1], n_cls, n_params(ref_cheb))[1]
    H_wide_bs = build_mlp_matched(X.shape[1], n_cls, n_params(ref_bs))[1]
    print("params", params, "H_wide", H_wide, "H_wide_bs", H_wide_bs, flush=True)

    res = {h: {"acc": [], "f1": []} for h in heads}
    seeds_done = 0
    if args.resume and os.path.exists(args.out):
        prev = json.load(open(args.out, encoding="utf-8"))
        res = {h: {"acc": list(prev["res"][h]["acc"]), "f1": list(prev["res"][h]["f1"])} for h in heads}
        seeds_done = len(res[heads[0]]["acc"])
        print(f"resume: {seeds_done} seeds", flush=True)
    seeds = DEFAULT_SEEDS[args.seed_start:args.seed_start + args.seeds][seeds_done:]
    if not args.no_gpu_check:
        rp.gpu_free_check()

    t0 = time.time()
    for k, seed in enumerate(seeds):
        for h in heads:
            acc, f1, _ = rp.train_with_retry(builders[h], seed, Xtr, Ytr, Xsel, Ysel, Xrep, Yrep,
                                             select="acc", batch=args.batch, epochs=args.epochs)
            res[h]["acc"].append(float(acc))
            res[h]["f1"].append(float(f1))
            print(f"  seed {seed:>4d} | {h:<8s} acc {acc:.3f} | {time.time()-t0:.0f}s", flush=True)
        meta = {"feats": os.path.basename(args.feats), "dim": int(X.shape[1]), "scale": args.scale,
                "squash": bool(args.squash), "grid_range": list(gr), "epochs": args.epochs, "batch": args.batch,
                "n_train": int(len(tr_idx)), "n_select": int(len(sel_idx)), "n_report": int(len(rep_idx)),
                "params": params, "H_wide": H_wide, "H_wide_bs": H_wide_bs,
                "seeds": DEFAULT_SEEDS[args.seed_start:args.seed_start + seeds_done + k + 1]}
        json.dump({"meta": meta, "res": res}, open(args.out, "w", encoding="utf-8"), indent=2)

    from scipy import stats
    out = {"meta": meta, "res": res, "summary": {}}
    ref = "wide" if "wide" in heads else None
    for h in heads:
        a = np.array(res[h]["acc"])
        s = {"mean": float(a.mean()), "sd": float(a.std(ddof=1))}
        if ref and h != ref and len(a) > 1:
            b = np.array(res[ref]["acc"])
            t, p = stats.ttest_rel(a, b)
            vb = float(b.var(ddof=1))
            if vb == 0:                     # the reference head has zero variance on a saturated task (e.g. 100.000 on every seed)
                f, pf = None, None
                s.update({"F_vs_wide": f, "p_F": pf, "note_F": "wide_sd_zero"})
            else:
                f = float(a.var(ddof=1) / vb)
                pf = float(2 * min(stats.f.cdf(f, len(a) - 1, len(b) - 1), 1 - stats.f.cdf(f, len(a) - 1, len(b) - 1)))
                s.update({"F_vs_wide": f, "p_F": pf})
            s.update({"diff_vs_wide": float(a.mean() - b.mean()), "t": float(t), "p": float(p)})
        if "wide_bs" in heads and h in ("bspline",) and len(a) > 1:
            b = np.array(res["wide_bs"]["acc"])
            t, p = stats.ttest_rel(a, b)
            s.update({"diff_vs_wide_bs": float(a.mean() - b.mean()), "p_vs_wide_bs": float(p)})
        out["summary"][h] = s
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()


