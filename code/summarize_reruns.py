# -*- coding: utf-8 -*-
"""Aggregate every re-run result json into one comparison table (markdown).

Deltas are recomputed here from the per-seed arrays and paired against the head's
OWN parameter-matched MLP: cheb -> wide (H=528), bspline -> wide_bs (H=708). The
`diff_vs_wide` field stored in the json is only meaningful for cheb; for bspline it
compares against the Chebyshev-matched MLP and is therefore ignored.
"""
import os, json, glob
import numpy as np
from scipy import stats

KAN = os.environ.get(
    "KAN_DATA",
    os.path.dirname(os.path.abspath(__file__)),
)
OUT = os.path.join(KAN, "重跑结果汇总.md")
ORDER = ["probe", "narrow", "cheb", "wide", "bspline", "wide_bs"]
LBL = {"probe": "linear probe", "narrow": "narrow MLP", "cheb": "Chebyshev KAN",
       "wide": "wide MLP (cheb-matched)", "bspline": "B-spline KAN",
       "wide_bs": "wide MLP (bspline-matched)"}
MATCH = {"cheb": "wide", "bspline": "wide_bs", "narrow": "narrow", "probe": "probe"}


def paired(res, k, m):
    x = np.array(res[k]["acc"], float)
    y = np.array(res[m]["acc"], float)
    t, p = stats.ttest_rel(x, y)
    F = x.var(ddof=1) / y.var(ddof=1)
    pf = 2 * min(stats.f.cdf(F, len(x) - 1, len(y) - 1),
                 1 - stats.f.cdf(F, len(x) - 1, len(y) - 1))
    return x.mean() - y.mean(), t, p, F, pf


files = sorted(glob.glob(os.path.join(KAN, "*_n20.json")))

lines = ["# 重跑结果汇总", ""]
for fp in files:
    d = json.load(open(fp, encoding="utf-8"))
    m = d.get("meta", {})
    s = d.get("summary", {})
    res = d.get("res", {})
    if not s or not m.get("task"):
        continue
    lines.append("## %s" % os.path.basename(fp))
    lines.append("")
    lines.append("task `%s` | backbone `%s` | mode `%s` | seeds `%s` | batch `%s` | select `%s` | "
                 "train %s / select %s / report %s"
                 % (m.get("task"), m.get("backbone"), m.get("mode"), m.get("seeds"),
                    m.get("batch"), m.get("select"), m.get("n_train"), m.get("n_select"),
                    m.get("n_report")))
    lines.append("")
    lines.append("| head | params | mean±sd | Δ vs its own matched MLP | p | F | p(F) |")
    lines.append("|---|---|---|---|---|---|---|")
    for h in ORDER:
        if h not in s:
            continue
        v = s[h]
        par = m.get("params", {}).get(h, "")
        if h in ("cheb", "bspline") and MATCH[h] in res:
            delta, t, p, F, pf = paired(res, h, MATCH[h])
            lines.append("| %s | %s | %.3f ± %.3f | %+.3f | %.3g | %.2f | %.3g |"
                         % (LBL.get(h, h), par, v["mean"], v["sd"], delta, p, F, pf))
        else:
            lines.append("| %s | %s | %.3f ± %.3f | — | — | — | — |"
                         % (LBL.get(h, h), par, v["mean"], v["sd"]))
    lines.append("")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nwritten:", OUT)
