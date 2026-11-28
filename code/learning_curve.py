# -*- coding: utf-8 -*-
"""Sample-size sweep: train only on 100% / 10% / 1% of the training pool, fixed
10% selection split and a single evaluation of the reported partition.
Answers the 'task is saturated' reviewer point: does the KAN-MLP gap persist when
the problem is NOT trivially easy?"""
import os, sys, json, argparse, time
import numpy as np

KAN = os.environ.get(
    "KAN_DATA",
    os.path.dirname(os.path.abspath(__file__)),
)
sys.path.insert(0, KAN)
from rerun_protocol import train_head, train_with_retry, stratified_indices, DEFAULT_SEEDS, gpu_free_check
from clean_lc25000_heads import (build_kan_head, build_mlp_head, build_mlp_matched,
                                 set_seed, n_params)

BASE = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(KAN, f"lc25000_learning_curve_{args.backbone}.json")
    gpu_free_check()

    d = np.load(os.path.join(KAN, f"lc25000_feats_{args.backbone}.npz"))
    X = np.vstack([d["Xtr"], d["Xva"]])
    Y = np.concatenate([d["Ytr"], d["Yva"]])
    n_cls = int(Y.max()) + 1
    tr_all = np.arange(len(d["Xtr"]))
    rep = np.arange(len(d["Xtr"]), len(X))
    rng = np.random.RandomState(0)
    sel = tr_all[stratified_indices(Y[tr_all], 0.10, rng)]
    pool = np.array([i for i in tr_all if i not in set(sel)])

    ref = build_kan_head(X.shape[1], n_cls)
    H_wide = build_mlp_matched(X.shape[1], n_cls, n_params(ref))[1]
    res = {}
    for frac in (1.0, 0.1, 0.01):
        sub = np.array([i for i in pool if True])
        if frac < 1.0:
            r = np.random.RandomState(1)
            sub = pool[stratified_indices(Y[pool], frac, r)]
        else:
            sub = pool
        res[str(frac)] = {"n_train": int(len(sub)), "cheb": [], "wide": [], "narrow": []}
        for seed in DEFAULT_SEEDS[:args.seeds]:
            for h, bf in (("cheb", lambda: build_kan_head(X.shape[1], n_cls)),
                          ("wide", lambda: build_mlp_matched(X.shape[1], n_cls, n_params(ref))[0]),
                          ("narrow", lambda: build_mlp_head(X.shape[1], n_cls))):
                set_seed(seed)
                acc, f1, _ = train_head(bf(), X[sub], Y[sub], X[sel], Y[sel], X[rep], Y[rep],
                                        select="acc", batch=512, epochs=15)
                res[str(frac)][h].append(acc)
                print("  frac %.2f seed %4d %-6s acc %.3f" % (frac, seed, h, acc), flush=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"backbone": args.backbone, "H_wide": H_wide, "res": res}, f, indent=2)

    summary = {}
    for frac, v in res.items():
        summary[frac] = {h: [float(np.mean(v[h])), float(np.std(v[h], ddof=1))] for h in ("narrow", "cheb", "wide")}
        summary[frac]["n_train"] = v["n_train"]
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"backbone": args.backbone, "H_wide": H_wide, "res": res, "summary": summary}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
