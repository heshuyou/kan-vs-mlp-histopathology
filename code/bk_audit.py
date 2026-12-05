# -*- coding: utf-8 -*-
"""BreaKHis audit (Task 4: patient-level splits + cross-magnification in a shared label space)

Design (consistent with the main protocol):
  - split: the official 5 folds (patient-level, dsfold1-5); --strict optionally drops the
           leaking patient 13412;
  - replicate unit: 5 folds x 4 seeds = 20 runs; both the seed-level sd and the
           between-fold sd are reported;
  - metrics: natural prior and balanced subsampling, with threshold-free AUROC as the
           primary metric;
  - six parameter-matched heads (probe/narrow/cheb/wide/bspline/wide_bs).

Usage:
  python bk_audit.py --src dinov2l --folds 1,2,3,4,5 --seeds 4 --out bk200_dinov2l.json
  python bk_audit.py --src dinov2l --folds 1 --seeds 4 --mag-te 400 --out bk_x400_dinov2l.json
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

from rerun_protocol_fm import build_cheb_head, build_bspline_head, norm_rel, DEFAULT_SEEDS
from clean_lc25000_heads import build_mlp_head, build_mlp_matched, set_seed, n_params, DEVICE


def read_list(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel, lab = line.rsplit(" ", 1)
            rows.append((norm_rel(rel.strip(), BASE), int(lab)))
    return rows


def load_pool(npz):
    d = np.load(npz, allow_pickle=True)
    X = d["X"].astype(np.float32)
    Y = d["labels"].astype(np.int64)
    P = np.array([norm_rel(str(p), BASE) for p in d["paths"]])
    return X, Y, P


def pick(P, rows):
    want = {r[0] for r in rows}
    idx = np.array([i for i, p in enumerate(P) if p in want])
    assert len(idx) == len(want), f"list {len(want)} vs matched {len(idx)}"
    return idx


def build_all(d_in, n_cls=2):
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
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                    batch_size=bs, shuffle=True)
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
            probs.append(torch.softmax(head(torch.from_numpy(Xte[s:s + 512]).to(DEVICE)).float(), 1).cpu().numpy())
    return np.concatenate(probs)


def metrics(P, Y):
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    pred = P.argmax(1)
    acc = float((pred == Y).mean())
    rec = [float(((pred == c) & (Y == c)).sum() / max((Y == c).sum(), 1)) for c in (0, 1)]
    try:
        auroc = float(roc_auc_score(Y, P[:, 1]))
    except Exception:
        auroc = float("nan")
    return {"acc": acc * 100, "bacc": float(np.mean(rec)) * 100, "auroc": auroc * 100,
            "rec_benign": rec[0] * 100, "rec_malig": rec[1] * 100,
            "mcc": float(matthews_corrcoef(Y, pred))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--feats", default="", help="explicit feature npz (default bk_feats_<src>.npz)")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--mag-tr", default="200")
    ap.add_argument("--mag-te", default="")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mag_te = args.mag_te or args.mag_tr
    tag = "_strict" if args.strict else ""
    folds = [int(f) for f in args.folds.split(",") if f]
    seeds = DEFAULT_SEEDS[:args.seeds]

    npz = args.feats or f"bk_feats_{args.src}.npz"
    X, Y, P = load_pool(npz if os.path.isabs(npz) else os.path.join(KAN, npz))
    print(f"{args.src}: pool {X.shape} | mag {args.mag_tr}->{mag_te} | folds {folds} | seeds {len(seeds)}", flush=True)

    builders = build_all(X.shape[1])
    heads = list(builders)
    params = {h: n_params(builders[h]()) for h in heads}
    print("params", params, flush=True)

    per_fold = {}
    fold_meta = {}
    for f in folds:
        tr_rows = read_list(os.path.join(BASE, f"bk_f{f}_tr{args.mag_tr}{tag}.txt"))
        te_rows = read_list(os.path.join(BASE, f"bk_f{f}_te{mag_te}{tag}.txt"))
        tr_idx, te_idx = pick(P, tr_rows), pick(P, te_rows)
        assert not (set(P[tr_idx]) & set(P[te_idx])), f"fold {f} path overlap"
        def pts(paths):
            return {os.path.basename(p)[:-4].split("-")[2] for p in paths}
        ov = sorted(pts(P[tr_idx]) & pts(P[te_idx]))
        if ov:
            print(f"  fold {f}: patient-level overlap {ov} (known issue in the official folds; --strict removes it)", flush=True)
        Xtr, Ytr = X[tr_idx], Y[tr_idx]
        Xte_all, Yte_all = X[te_idx], Y[te_idx]
        neg = np.where(Yte_all == 0)[0]
        pos = np.where(Yte_all == 1)[0]
        n_bal = min(len(neg), len(pos))
        print(f"  fold {f}: train {len(Ytr)} ({int((Ytr==0).sum())}/{int((Ytr==1).sum())}) "
              f"test {len(Yte_all)} ({len(neg)}/{len(pos)})", flush=True)

        res = {h: {"natural": [], "balanced": []} for h in heads}
        for seed in seeds:
            rng = np.random.RandomState(seed + 1000 * f)
            bal = np.concatenate([rng.choice(neg, n_bal, replace=False),
                                  rng.choice(pos, n_bal, replace=False)])
            for cond, idx in (("natural", np.arange(len(Yte_all))), ("balanced", bal)):
                for h in heads:
                    set_seed(seed)
                    Pm = train_eval(builders[h](), Xtr, Ytr, Xte_all[idx], Yte_all[idx], args.epochs)
                    res[h][cond].append(metrics(Pm, Yte_all[idx]))
            print(f"    seed {seed:>4d} | bspline bacc {res['bspline']['balanced'][-1]['bacc']:.2f} "
                  f"auroc {res['bspline']['balanced'][-1]['auroc']:.2f} | "
                  f"wide_bs bacc {res['wide_bs']['balanced'][-1]['bacc']:.2f} "
                  f"auroc {res['wide_bs']['balanced'][-1]['auroc']:.2f}", flush=True)
        per_fold[f"fold{f}"] = res
        fold_meta[f"fold{f}"] = {"n_train": int(len(Ytr)), "n_test": int(len(Yte_all)),
                                 "n_bal": int(2 * n_bal), "patient_overlap": ov}

    from scipy import stats
    METRICS = ("acc", "bacc", "auroc", "rec_benign", "rec_malig", "mcc")
    out = {"src": args.src, "folds": folds, "seeds": len(seeds), "mag_tr": args.mag_tr,
           "mag_te": mag_te, "strict": bool(args.strict), "params": params,
           "n_runs": len(folds) * len(seeds), "per_fold": per_fold,
           "per_fold_meta": fold_meta, "summary": {}}

    for cond in ("natural", "balanced"):
        for h in heads:
            seed_vals = {m: [] for m in METRICS}
            fold_means = {m: [] for m in METRICS}
            for f in folds:
                r = per_fold[f"fold{f}"][h][cond]
                for m in METRICS:
                    v = np.array([x[m] for x in r])
                    seed_vals[m].extend(v.tolist())
                    fold_means[m].append(float(v.mean()))
            s = {}
            for m in METRICS:
                sv = np.array(seed_vals[m])
                s[m] = {"mean": float(sv.mean()), "sd_runs": float(sv.std(ddof=1)),
                        "sd_folds": float(np.std(fold_means[m], ddof=1)) if len(folds) > 1 else 0.0,
                        "fold_means": fold_means[m]}
            out["summary"].setdefault(cond, {})[h] = s

        for h, ref in (("cheb", "wide"), ("bspline", "wide_bs")):
            for m in ("bacc", "auroc", "acc"):
                a_runs = np.array([x[m] for f in folds for x in per_fold[f"fold{f}"][h][cond]])
                b_runs = np.array([x[m] for f in folds for x in per_fold[f"fold{f}"][ref][cond]])
                a_fold = np.array(out["summary"][cond][h][m]["fold_means"])
                b_fold = np.array(out["summary"][cond][ref][m]["fold_means"])
                t_run, p_run = stats.ttest_rel(a_runs, b_runs)
                entry = {"diff_runs": float((a_runs - b_runs).mean()), "p_runs": float(p_run),
                         "note_runs": "seed-level pairing without fold-clustered correction; indicative only"}
                if len(folds) > 1:
                    try:
                        w, pw = stats.wilcoxon(a_fold, b_fold)
                        entry["diff_folds"] = float((a_fold - b_fold).mean())
                        entry["p_folds_wilcoxon"] = float(pw)
                    except Exception:
                        entry["diff_folds"] = float((a_fold - b_fold).mean())
                        entry["p_folds_wilcoxon"] = float("nan")
                out["summary"][cond][h].setdefault("vs_ref", {})[m] = entry

    json.dump(out, open(os.path.join(KAN, args.out), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
