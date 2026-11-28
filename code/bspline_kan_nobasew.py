# -*- coding: utf-8 -*-
"""
CRITICAL-1 补跑：去掉每条边上的线性 base weight 的 B-spline 头。

要回答的问题
-----------
表 4 上块里 B-spline KAN 比参数对齐 MLP 高 +0.364 pp（p<1e-4）。但 B-spline 层
每条边同时带一个线性 base weight 和 8 个样条系数，而 Chebyshev 层没有 base weight。
所以这 0.36 到底来自"样条基"，还是来自"边上多了一条线性路径"，现在分不开。

本脚本把 base weight 去掉（只保留 B-spline 系数），其他一切保持不变：

  * 数据：lc25000_feats_resnet50.npz（18,976 训练 / 4,744 验证）
  * 结构：2048->128->64->32->5，grid=5，order=3，每块 BN+SiLU+Dropout(0.2)
  * 协议：batch 512，AdamW lr 1e-3 wd 1e-4，余弦退火，15 epoch，
          label smoothing 0.1，按验证 acc 选轮次（与表 4 完全一致）
  * 种子：默认前 20 个，与表 4 同种子

MLP 一列不重跑，直接从 bspline_kan_result_b512.json 读取，保证与表 4 的
99.312 ± 0.070 是同一组数字。

怎么读结果
---------
  差 ≈ +0.36（与表 4 一致）  -> 增益来自样条基，CRITICAL-1 直接消掉
  差 ≈ 0（显著性消失）       -> 增益来自那条线性路径，结论改写为
                                "起作用的是边上的线性项，而非样条基"
  两者之间的中间值           -> 增益由两者共同提供，按共同贡献写

用法（在 KAN 目录下，需要 GPU；CPU 会很慢）
    conda activate gpt2
    python bspline_kan_nobasew.py --batch 512 --seeds 20
    python bspline_kan_nobasew.py --batch 256 --seeds 20    # 可选：换 batch 复核
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from bspline_kan_experiment import (BsplineKANLayer, BsplineKANBlock,
                                    build_bspline_kan_head, build_mlp_matched,
                                    set_seed, n_params, DEFAULT_SEEDS,
                                    FEATS, DEVICE, N_CLS)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class NoBaseBsplineLayer(BsplineKANLayer):
    """与 BsplineKANLayer 同构，但去掉线性 base weight（只留样条项）。"""

    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__(in_features, out_features, grid_size, spline_order)
        del self.base_weight          # 从 _parameters 中移除，参数量随之减少

    def forward(self, x):
        spline = F.linear(self.b_splines(x).reshape(x.size(0), -1), self.spline_weight)
        return spline


class NoBaseBsplineBlock(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, dropout=0.2):
        super().__init__()
        self.kan = NoBaseBsplineLayer(in_features, out_features, grid_size, spline_order)
        self.norm = nn.BatchNorm1d(out_features)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.act(self.norm(self.kan(x))))


def build_nobase_head(d_in, n_cls=N_CLS, grid_size=5, spline_order=3):
    return nn.Sequential(
        NoBaseBsplineBlock(d_in, 128, grid_size, spline_order, 0.2),
        NoBaseBsplineBlock(128, 64, grid_size, spline_order, 0.2),
        NoBaseBsplineBlock(64, 32, grid_size, spline_order, 0.2),
        NoBaseBsplineLayer(32, n_cls, grid_size, spline_order),
    )


def train_acc(head, Xtr, Ytr, Xva, Yva, epochs=15, batch_size=512):
    """与 bspline_kan_experiment.train_head 完全同协议：按验证 acc 选轮次。"""
    head = head.to(DEVICE)
    tr_dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)),
        batch_size=batch_size, shuffle=True)
    va_dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Yva)),
        batch_size=batch_size)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc, best_state = 0.0, None
    for _ in range(epochs):
        head.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            crit(head(xb), yb).backward()
            opt.step()
        sched.step()
        head.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                corr += (head(xb).argmax(1) == yb).sum().item()
                tot += yb.size(0)
        acc = corr / tot
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return best_acc * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    d = np.load(FEATS)
    Xtr, Ytr = d["Xtr"].astype(np.float32), d["Ytr"]
    Xva, Yva = d["Xva"].astype(np.float32), d["Yva"]
    dim = Xtr.shape[1]
    seeds = DEFAULT_SEEDS[:args.seeds]

    # 参照列：表 4 上块那 20 个 MLP 值，原样读入，不重跑
    ref_path = os.path.join(BASE, "KAN", "bspline_kanresnet50_b512_result.json")
    if not os.path.exists(ref_path):
        raise SystemExit("缺少 bspline_kanresnet50_b512_result.json，无法复用表 4 的 MLP 列")
    with open(ref_path, encoding="utf-8") as f:
        ref = json.load(f)
    mlp_ref = ref["mlp_matched"]
    mlp_H = ref.get("H")
    if len(mlp_ref) < len(seeds):
        raise SystemExit("参照 MLP 只有 %d 个种子，少于要求的 %d" % (len(mlp_ref), len(seeds)))

    head0 = build_nobase_head(dim)
    print(f"[无 base weight 的 B-spline] 参数量 {n_params(head0):,}")
    print(f"[表 4 的 B-spline]          参数量 {ref['bspline_params']:,}")
    print(f"  两者相差 {ref['bspline_params'] - n_params(head0):,} 个参数（即被去掉的 base weight）")
    print(f"train {Xtr.shape} | val {Xva.shape} | batch {args.batch} | seeds {len(seeds)}")

    partial = os.path.join(BASE, "KAN", f"bspline_nobasew_partial_b{args.batch}.json")
    res = {"nobase": []}
    if os.path.exists(partial) and not args.force:
        with open(partial, encoding="utf-8") as f:
            res = json.load(f)

    for i, seed in enumerate(seeds):
        if len(res["nobase"]) > i:
            continue
        set_seed(seed)
        a = train_acc(build_nobase_head(dim), Xtr, Ytr, Xva, Yva, batch_size=args.batch)
        res["nobase"].append(a)
        print(f"  seed {seed:>4d}: 无basew {a:6.3f}% | 表4 MLP {mlp_ref[i]:6.3f}%", flush=True)
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(res, f)

    nb = np.array(res["nobase"])
    mm = np.array(mlp_ref[:len(nb)])
    diff = nb - mm
    t, p = stats.ttest_rel(nb, mm)
    F = max(nb.var(ddof=1), mm.var(ddof=1)) / min(nb.var(ddof=1), mm.var(ddof=1))
    p_f = 2 * (1 - stats.f.cdf(F, len(nb) - 1, len(mm) - 1))

    print("\n=========== 无 base weight 的 B-spline vs 参数对齐 MLP ===========")
    print(f"无basew B-spline ({n_params(head0):,}): {nb.mean():.3f}% ± {nb.std(ddof=1):.3f}%")
    print(f"宽 MLP (H={mlp_H})   ({n_params(build_mlp_matched(dim, n_params(head0))[0]):,}): "
          f"{mm.mean():.3f}% ± {mm.std(ddof=1):.3f}%")
    print(f"配对差 {diff.mean():+.3f} pp | t={t:.2f} p={p:.4g} | F={F:.2f} p_f={p_f:.4g}")
    print(f"对照：表 4 的 B-spline Δ = +0.364 pp（p<1e-4）")

    out = {"setting": "LC25000 + ResNet50, B-spline without base weight",
           "batch": args.batch, "seeds": len(nb), "seed_list": seeds[:len(nb)],
           "select": "acc, early stopping on the reported partition",
           "nobase_params": n_params(head0),
           "bspline_with_base_params": ref["bspline_params"],
           "mlp_ref_from": "bspline_kan_result_b512.json",
           "nobase": nb.tolist(), "mlp": mm.tolist(),
           "nobase_acc_mean": float(nb.mean()), "nobase_acc_sd": float(nb.std(ddof=1)),
           "mlp_acc_mean": float(mm.mean()), "mlp_acc_sd": float(mm.std(ddof=1)),
           "diff_mean": float(diff.mean()), "t": float(t), "p": float(p),
           "F": float(F), "p_f": float(p_f)}
    out_path = os.path.join(BASE, "KAN", "bspline_nobasew_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"结果已保存 {os.path.basename(out_path)}")


if __name__ == "__main__":
    main()
