"""Fig. 2 — mean against stability, one marker per head and feature source.

Horizontal axis: mean accuracy minus that of the MLP matched to the same
parameter budget. Vertical axis: seed-to-seed standard deviation, logarithmic.
Symmetric-log horizontal axes, because the Chebyshev head falls up to 8.7 pp
below its matched MLP on MHIST. Source data: fig2_mean_stability.csv.
"""

import csv
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import nf_data as D
import nf_style as S
from nf_style import require_matplotlib_panel_alignment

# figure contract: Arial, editable vector text, explicit vector + raster export
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

OUT = os.path.dirname(os.path.abspath(__file__))
STEM = os.path.join(OUT, "fig2_mean_stability")

S.setup()

rows = {ds: D.dataset_rows(ds) for ds in ("lc", "crc", "mhist")}
services = {"lc": "LC25000", "crc": "CRC-VAL-HE-7K", "mhist": "MHIST"}

fig = plt.figure(figsize=(S.FIGW, 2.85))
gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.872, bottom=0.285,
                      wspace=0.10)
axes = [fig.add_subplot(gs[0, i]) for i in range(2)]

records = []
for k, (head, ref, title, mk, ms, xlim, xt) in enumerate((
        ("cheb", "wide", "Chebyshev head", "o", 4.4, (-12.0, 1.5), [-8, -4, -2, -1, 0, 1]),
        ("bspline", "wide_bs", "B-spline head", "D", 3.8, (-2.3, 3.2), [-2, -1, 0, 1, 2, 3]))):
    ax = axes[k]
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.9)
    ax.set_xlim(*xlim)
    ax.set_xticks(xt)
    ax.set_xticklabels([str(t) for t in xt])
    # zero is already marked by the filled reference squares
    ax.set_yscale("log")
    ax.set_ylim(0.004, 8)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])

    for ds, srcs in rows.items():
        col = S.DATASET[ds]
        xs, ys = [], []
        for r in srcs:
            s = r["stats"]
            xs.append(s[head]["diff"])
            ys.append(max(s[head]["sd"], 0.005))  # 0 has no log position (saturated baseline)
            ax.plot([0, s[head]["diff"]], [max(s[ref]["sd"], 0.005), max(s[head]["sd"], 0.005)], "-",
                    color=col, lw=0.4, alpha=0.55, zorder=1)
            ax.plot(0, max(s[ref]["sd"], 0.005), "s", ms=2.2, mfc="white", mec="#8E8E8E",
                    mew=0.45, zorder=2, alpha=0.9)
            records.append([ds, r["label"], head, round(s[head]["diff"], 3),
                            round(s[head]["sd"], 4), round(s[ref]["sd"], 4), s[head]["n"]])
        ax.plot(xs, ys, mk, ms=ms, mfc=col, mec="black", mew=0.3, zorder=3,
                label=services[ds], ls="none")

    ax.set_title(title, fontsize=7, pad=4)
    S.panel_label(ax, "ab"[k])
    if k > 0:
        ax.set_yticklabels([])
    ax.set_xlabel("Accuracy difference vs matched MLP (pp)", fontsize=6.5, labelpad=2)

axes[0].set_ylabel("Standard deviation across seeds (pp, log)", fontsize=6.5, labelpad=2)

handles = [Line2D([], [], marker="o", ls="none", mfc=S.DATASET[d], mec="black",
                  mew=0.3, ms=4.4, label=services[d]) for d in ("lc", "crc", "mhist")]
handles.append(Line2D([], [], marker="s", ls="none", mfc="white", mec=S.HEAD["mlp"],
                      mew=0.6, ms=3.4, label="matched MLP"))
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.012),
           columnspacing=1.4, handletextpad=0.45, borderpad=0.2)

fig.canvas.draw()
require_matplotlib_panel_alignment(
    fig,
    axes=axes,
    json_out=STEM + ".alignment.json",
    overlay_svg=STEM + ".alignment.svg",
    tolerance_pt=1.5,
    gutter_tolerance_pt=1.5,
    require_panel_labels=True,
    strict=True,
)
fig.savefig(STEM + ".svg")
fig.savefig(STEM + ".pdf")
fig.savefig(STEM + ".tiff", dpi=600)
plt.close(fig)

with open(STEM + ".csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["dataset", "source", "head", "delta_pp", "sd_head_pct", "sd_matched_mlp_pct", "n_seeds"])
    w.writerows(records)
print("fig2 ok", STEM)





