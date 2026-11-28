# -*- coding: utf-8 -*-
"""
补跑 B-spline KAN 在 CRC 九类 与 跨域 两个设置上的对照（补 Fig.3 缺口）。
复用缓存特征，带断点续跑。

2026-11-11 修订（原版备份在 _patch_backup_20261111/bspline_kan_extra.py）：

  1) 两个头强制使用同一个 batch size（默认 256）。
     原版让 B-spline 头用 256、匹配 MLP 用 512，同一比较内混了两个 batch，
     与稿件"同一数据集内所有头使用同一 batch size"的表述冲突，
     使 +0.34 pp / -0.63 pp 无法归因于变量本身。

  2) 九类任务改为按 validation macro-F1 选最优轮次（原版按 accuracy）。
     与 crc_9class_heads.py、以及稿件 Methods 里的选择口径一致。
     跨域设置不早停（避免测试集泄漏），该参数对它无效。

  3) 逐种子记录 macro-F1（原版只记 accuracy），用于补 Table 2 的 F1 列。

  4) 结果另存为 bspline_extra_result_b{batch}.json，不覆盖旧结果；
     断点文件同样按 batch 分开。

用法（在 KAN 目录下）：
    conda activate gpt2
    python bspline_kan_extra.py --seeds 20 --batch 256
    python bspline_kan_extra.py --batch 256 --only cross --cross-seeds 10
"""
import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats

from bspline_kan_experiment import (build_bspline_kan_head, build_mlp_matched,
                                     set_seed, n_params, DEFAULT_SEEDS, DEVICE)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRC_FEATS = os.path.join(BASE, "KAN", "crc9_resnet50_feats.npz")
CROSS_FEATS = os.path.join(BASE, "KAN", "colon_gen_feats.npz")


def macro_f1(y_true, y_pred, n_cls):
    """宏平均 F1（每类 F1 等权），与 sklearn average='macro' 同定义。"""
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[int(t), int(p)] += 1
    f1s = []
    for c in range(n_cls):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s))


def evaluate(head, X, Y, n_cls, batch_size=512):
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(Y)),
                    batch_size=batch_size)
    ys, ps = [], []
    head.eval()
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE)
            ps.append(head(xb).argmax(1).cpu().numpy())
            ys.append(yb.numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    return float((y == p).mean() * 100), macro_f1(y, p, n_cls)


def train_model(head, Xtr, Ytr, Xev, Yev, n_cls, epochs=15, batch_size=256,
                select="acc", early_stop=True):
    """训练一个头，返回 (accuracy, macro_f1)。

    select：'acc' 或 'f1'，决定早停挑轮次用哪个指标（early_stop=False 时无效）。
    """
    head = head.to(DEVICE)
    tr_dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
                       batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    best_key, best_state = -1.0, None
    for _ in range(epochs):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(head(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        if early_stop:
            acc, f1 = evaluate(head, Xev, Yev, n_cls, batch_size=512)
            key = acc if select == "acc" else f1
            if key > best_key:
                best_key = key
                best_state = {k: v.clone() for k, v in head.state_dict().items()}
    if early_stop and best_state is not None:
        head.load_state_dict(best_state)
    return evaluate(head, Xev, Yev, n_cls, batch_size=512)


def run_setting(name, feats_path, n_cls, xev_key, yev_key, seeds, batch,
                select="acc", early_stop=True):
    d = np.load(feats_path)
    Xtr = d["Xtr"].astype(np.float32)
    Ytr = d["Ytr"]
    Xev = d[xev_key].astype(np.float32)
    Yev = d[yev_key]
    dim = Xtr.shape[1]
    print(f"[{name}] train {Xtr.shape} | eval {Xev.shape} | n_cls {n_cls} | "
          f"batch {batch} | select {select if early_stop else 'none'} | seeds {len(seeds)}",
          flush=True)

    bkan = build_bspline_kan_head(dim, n_cls=n_cls)
    mm, H = build_mlp_matched(dim, n_params(bkan), n_cls=n_cls)
    print(f"  B-spline KAN {n_params(bkan):,} | matched MLP(H={H}) {n_params(mm):,}", flush=True)

    acc_b, acc_m, f1_b, f1_m = [], [], [], []
    for seed in seeds:
        set_seed(seed)
        a, f = train_model(build_bspline_kan_head(dim, n_cls=n_cls),
                           Xtr, Ytr, Xev, Yev, n_cls,
                           batch_size=batch, select=select, early_stop=early_stop)
        set_seed(seed)
        a2, f2 = train_model(build_mlp_matched(dim, n_params(bkan), n_cls=n_cls)[0],
                             Xtr, Ytr, Xev, Yev, n_cls,
                             batch_size=batch, select=select, early_stop=early_stop)
        acc_b.append(a); f1_b.append(f)
        acc_m.append(a2); f1_m.append(f2)
        print(f"  seed {seed:>4d}: KAN {a:6.3f}% / F1 {f:.4f} | "
              f"MLP {a2:6.3f}% / F1 {f2:.4f}", flush=True)

    b, m = np.array(acc_b), np.array(acc_m)
    fb, fm = np.array(f1_b), np.array(f1_m)
    t, p = stats.ttest_rel(b, m)
    F = max(b.var(ddof=1), m.var(ddof=1)) / min(b.var(ddof=1), m.var(ddof=1))
    p_f = 2 * (1 - stats.f.cdf(F, len(b) - 1, len(m) - 1))
    print(f"  => acc  KAN {b.mean():.3f}% ± {b.std(ddof=1):.3f}% | "
          f"MLP {m.mean():.3f}% ± {m.std(ddof=1):.3f}% | diff {(b - m).mean():+.3f}% | "
          f"t={t:.2f} p={p:.4g} | F={F:.2f} p_f={p_f:.4g}", flush=True)
    print(f"  => F1   KAN {fb.mean():.4f} ± {fb.std(ddof=1):.4f} | "
          f"MLP {fm.mean():.4f} ± {fm.std(ddof=1):.4f} | diff {(fb - fm).mean():+.4f}",
          flush=True)

    return {"name": name, "n_cls": n_cls, "batch": batch,
            "seeds": list(seeds), "select": select if early_stop else "none",
            "bspline_params": n_params(bkan), "mlp_params": n_params(mm), "H": H,
            "bspline": b.tolist(), "mlp": m.tolist(),
            "bspline_f1": fb.tolist(), "mlp_f1": fm.tolist(),
            "bspline_acc_mean": float(b.mean()), "bspline_acc_sd": float(b.std(ddof=1)),
            "mlp_acc_mean": float(m.mean()), "mlp_acc_sd": float(m.std(ddof=1)),
            "bspline_f1_mean": float(fb.mean()), "bspline_f1_sd": float(fb.std(ddof=1)),
            "mlp_f1_mean": float(fm.mean()), "mlp_f1_sd": float(fm.std(ddof=1)),
            "diff_mean": float((b - m).mean()), "t": float(t), "p": float(p),
            "F": float(F), "p_f": float(p_f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="九类任务种子数（稿件用 20）")
    ap.add_argument("--cross-seeds", type=int, default=10, help="跨域任务种子数（稿件用 10）")
    ap.add_argument("--batch", type=int, default=256, help="两个头统一使用的 batch size")
    ap.add_argument("--only", choices=["both", "crc9", "cross"], default="both")
    ap.add_argument("--force", action="store_true", help="忽略断点，重跑全部")
    args = ap.parse_args()

    partial = os.path.join(BASE, "KAN", f"bspline_extra_partial_b{args.batch}.json")
    results = {}
    if os.path.exists(partial) and not args.force:
        with open(partial, encoding="utf-8") as f:
            results = json.load(f)
        print(f"加载断点 {os.path.basename(partial)}：已有 {list(results)}")

    if args.only in ("both", "crc9") and "crc9" not in results:
        results["crc9"] = run_setting("CRC 9-class", CRC_FEATS, 9, "Xva", "Yva",
                                      DEFAULT_SEEDS[:args.seeds], args.batch, select="f1")
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"断点已保存 {os.path.basename(partial)}")

    if args.only in ("both", "cross") and "cross" not in results:
        results["cross"] = run_setting("Cross-domain", CROSS_FEATS, 2, "Xte", "Yte",
                                       DEFAULT_SEEDS[:args.cross_seeds], args.batch,
                                       select="acc", early_stop=False)
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"断点已保存 {os.path.basename(partial)}")

    out = os.path.join(BASE, "KAN", f"bspline_extra_result_b{args.batch}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 {os.path.basename(out)}（旧 bspline_extra_result.json 未被覆盖）")


if __name__ == "__main__":
    main()
