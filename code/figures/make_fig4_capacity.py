"""Fig. 3 — capacity curve on LC25000 with frozen ResNet50 features.

One panel, one message: the KAN heads do not add capacity. The uniform-width
MLP curve is the reference; the Chebyshev heads at degree 3, 5 and 8 and the
B-spline head are placed at their own parameter budgets on the same axes.
Every number is read from the three-way result files; the equivalent-MLP
annotation is obtained by interpolation, not typed in.
Source data: fig3_capacity.csv.
"""

import csv
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import nf_data as D
import nf_style as S

# figure contract: Arial, editable vector text, explicit vector + raster export
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

OUT = os.path.dirname(os.path.abspath(__file__))
STEM = os.path.join(OUT, "fig4_capacity")

WIDTH_ORDER = [64, 96, 128, 192, 256, 384, 528, 640, 768, 1024]

S.setup()

sweep = D.load("threeway_sweep_result.json")
abl = D.load("threeway_ablation_result.json")
main20 = D.load("lc25000_threeway_resnet50_n20.json")

xs = np.array([sweep["params"]["H%d" % h] for h in WIDTH_ORDER], dtype=float)
ys = np.array([sweep["summary"]["H%d" % h]["mean"] for h in WIDTH_ORDER])
sds = np.array([sweep["summary"]["H%d" % h]["sd"] for h in WIDTH_ORDER])

deg = [(abl["params"][k], abl["summary"][k]["mean"], abl["summary"][k]["sd"], k)
       for k in ("degree_3", "degree_5", "degree_8")]
deg.sort()

cheb_20 = main20["summary"]["cheb"]["mean"]
cheb_sd = main20["summary"]["cheb"]["sd"]
bs_p = main20["meta"]["params"]["bspline"]
bs_20 = main20["summary"]["bspline"]["mean"]
bs_sd = main20["summary"]["bspline"]["sd"]

# MLP width whose accuracy reproduces the Chebyshev level (interpolated)
kan_level = abl["summary"]["degree_5"]["mean"]
eq_w = None
for i in range(len(xs) - 1):
    if ys[i] <= kan_level <= ys[i + 1]:
        f = (kan_level - ys[i]) / (ys[i + 1] - ys[i])
        eq_w = WIDTH_ORDER[i] + f * (WIDTH_ORDER[i + 1] - WIDTH_ORDER[i])
eq_params = 2 * eq_w ** 2 + (2048 + 5 + 2) * eq_w + 5

fig = plt.figure(figsize=(S.FIGW, 2.80))
ax = fig.add_axes([0.075, 0.320, 0.912, 0.640])

ax.fill_between(xs, ys - sds, ys + sds, color=S.HEAD["mlp"], alpha=0.10, lw=0)
ax.errorbar(xs, ys, yerr=sds, fmt="o-", color=S.HEAD["mlp"], ms=3.4, lw=1.0,
            mec="black", mew=0.25, capsize=1.6, elinewidth=0.5, capthick=0.5,
            zorder=3, label="Uniform-width MLP, 10 widths")

dx = [d[0] for d in deg]
dy = [d[1] for d in deg]
ds_ = [d[2] for d in deg]
ax.errorbar(dx, dy, yerr=ds_, fmt="s", color=S.HEAD["cheb"], ms=4.0, mec="black",
            mew=0.3, capsize=1.6, elinewidth=0.5, capthick=0.5, zorder=4,
            label="Chebyshev KAN, degree 3 / 5 / 8")
ax.errorbar([bs_p], [bs_20], yerr=[bs_sd], fmt="D", color=S.HEAD["bspline"], ms=4.6,
            mec="black", mew=0.35, capsize=1.6, elinewidth=0.5, capthick=0.5,
            zorder=5, label="B-spline KAN")

# the level line and its reading aid
ax.axhline(kan_level, color=S.HEAD["cheb"], lw=0.6, ls=":", zorder=1)
ax.annotate("Chebyshev level $\\approx$ %.2fM-parameter MLP\n(interpolated between the ten-seed MLP points)"
            % (eq_params / 1e6),
            xy=(1.7e5, kan_level), xytext=(1.02e5, 99.55),
            fontsize=6, color=S.HEAD["cheb"], ha="left", va="top",
            arrowprops=dict(arrowstyle="-", color=S.HEAD["cheb"], lw=0.4, shrinkB=1))

# the twenty-seed Chebyshev point, drawn hollow: same budget, smaller batch
ax.plot(abl["params"]["degree_5"], cheb_20, "s", ms=4.4, mfc="white",
        mec=S.HEAD["cheb"], mew=0.9, zorder=6)

ax.set_xscale("log")
ax.set_xlim(9.0e4, 5.0e6)
ax.set_ylim(98.25, 99.85)
ax.set_xticks([2e5, 5e5, 1e6, 2e6, 4e6])
ax.set_xticklabels(["0.2M", "0.5M", "1M", "2M", "4M"])
ax.set_yticks([98.5, 99.0, 99.5])
ax.set_xlabel("Parameters (log scale)")
ax.set_ylabel("Accuracy on the LC25000 report partition (%)")
# no grid: horizontal rules would run through the legend text

handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([], [], marker="s", ls="none", mfc="white", mec=S.HEAD["cheb"],
                      mew=0.9, ms=4.4))
labels.append("same budget, 20 seeds, batch 512")
ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.235), ncol=2, handletextpad=0.5, borderpad=0.0,
          columnspacing=1.6, labelspacing=0.30)

fig.savefig(STEM + ".svg")
fig.savefig(STEM + ".pdf")
fig.savefig(STEM + ".tiff", dpi=600)
plt.close(fig)

with open(STEM + ".csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["series", "label", "params", "mean_pct", "sd_pct", "n_seeds"])
    for h, x_, y_, s_ in zip(WIDTH_ORDER, xs, ys, sds):
        w.writerow(["mlp_width", "H%d" % h, int(x_), round(y_, 3), round(s_, 3), sweep["seeds"]])
    for p, m_, s_, key in deg:
        w.writerow(["chebyshev", key, int(p), round(m_, 3), round(s_, 4), abl["seeds"]])
    w.writerow(["chebyshev", "degree_5_batch512", int(abl["params"]["degree_5"]),
                round(cheb_20, 3), round(cheb_sd, 4), 20])
    w.writerow(["bspline", "bspline", int(bs_p), round(bs_20, 3), round(bs_sd, 4), 20])
print("fig3 ok; equivalent MLP %.2fM" % (eq_params / 1e6))






