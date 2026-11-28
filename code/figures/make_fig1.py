"""Fig. 1 — how the two KAN heads move against the MLP matched to their budget.

Three in-domain tasks, eight frozen feature sources each, twenty seeds per
cell. Rows are ordered by the matched-MLP baseline averaged over the three
tasks, so the top of every panel is the row with the most headroom and the
bottom is the saturated one. One marker per head: circle = Chebyshev, diamond
= B-spline; filled = paired t-test p < 0.05, open = not significant.
Panel c uses a symmetric-log horizontal axis, because the Chebyshev head falls
up to 8.7 pp below its matched MLP on MHIST and a linear axis would collapse
the rows that carry the B-spline result. Source data: fig1_gain_ladder.csv.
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
STEM = os.path.join(OUT, "fig1_gain_ladder")

PANELS = [("lc", "LC25000\n5-class"), ("crc", "CRC-VAL-HE-7K\n9-class"),
          ("mhist", "MHIST\nbinary")]

S.setup()

# one canonical row order for all three panels: mean matched-MLP baseline
base = {}
for ds in ("lc", "crc", "mhist"):
    for r in D.dataset_rows(ds):
        base.setdefault(r["label"], []).append(r["baseline"])
order = sorted(base, key=lambda lab: float(np.mean(base[lab])))


def rows_of(ds):
    by = {r["label"]: r for r in D.dataset_rows(ds)}
    return [by[lab] for lab in order]


fig = plt.figure(figsize=(S.FIGW, 3.55))
gs = fig.add_gridspec(1, 3, left=0.115, right=0.985, top=0.868, bottom=0.245,
                      wspace=0.16)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

records = []
for k, (ds, title) in enumerate(PANELS):
    ax = axes[k]
    rows = rows_of(ds)
    y = np.arange(len(rows))
    diffs = [r["stats"][h]["diff"] for r in rows for h in ("cheb", "bspline")]

    if ds == "mhist":
        ax.set_xscale("symlog", linthresh=1.0, linscale=0.9)
        ax.set_xlim(-12.5, 3.2)
        ticks = [-8, -4, -2, -1, 0, 1, 2]
        ax.set_xticks(ticks)
        ax.set_xticklabels([("%d" % t) for t in ticks])
    else:
        lo, hi = min(0.0, min(diffs)), max(0.0, max(diffs))
        pad = 0.16 * (hi - lo) + 0.06
        ax.set_xlim(lo - pad, hi + pad)
        step = 0.2 if (hi - lo) < 0.9 else 0.5
        ticks = np.arange(np.ceil((lo - pad) / step) * step, hi + pad + 1e-9, step)
        ax.set_xticks([round(t, 3) for t in ticks])

    ax.axvspan(0, ax.get_xlim()[1], color=S.GAIN_TINT, zorder=0, lw=0)
    ax.axvspan(ax.get_xlim()[0], 0, color=S.LOSS_TINT, zorder=0, lw=0)
    ax.axvline(0, color="#666666", lw=0.7, zorder=1)

    for i, r in enumerate(rows):
        s = r["stats"]
        for head, mk, ms in (("cheb", "o", 4.2), ("bspline", "D", 3.6)):
            d, p = s[head]["diff"], s[head]["p"]
            ax.plot(d, y[i], mk, ms=ms, mfc=S.HEAD[head] if p < 0.05 else "white",
                    mec=S.HEAD[head], mew=0.6, zorder=3)
            records.append([ds, r["label"], head, round(s[head]["mean"], 3),
                            round(s["wide" if head == "cheb" else "wide_bs"]["mean"], 3),
                            round(d, 3), round(p, 6), s[head]["n"]])
        if i < len(rows) - 1:
            ax.axhline(y[i] + 0.5, color="#EFEFEF", lw=0.4, zorder=0)

    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows] if k == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=7, pad=4, linespacing=1.2)
    S.panel_label(ax, "abc"[k])
    # no vertical grid: it would run through the margin labels

    # the single number the panel argues: the largest significant margin
    sig = [(abs(r["stats"][h]["diff"]), r["stats"][h]["diff"], h)
           for r in rows for h in ("cheb", "bspline") if r["stats"][h]["p"] < 0.05]
    if sig:
        _, val, head = max(sig)
        idx = [r["stats"][head]["diff"] for r in rows].index(val)
        ax.annotate("%+.2f" % val, xy=(val, y[idx]), xytext=(-6 if val > 0 else 6, 0),
                    textcoords="offset points", fontsize=6, color=S.HEAD[head],
                    ha=("right" if val > 0 else "left"), va="center",
                    arrowprops=dict(arrowstyle="-", color=S.HEAD[head], lw=0.4,
                                    shrinkA=1, shrinkB=3))

fig.supxlabel("Difference vs the MLP matched to the head's own budget (pp)",
              fontsize=7, y=0.108)

handles = [
    Line2D([], [], marker="o", ls="none", mfc=S.HEAD["cheb"], mec=S.HEAD["cheb"],
           ms=4.2, label="Chebyshev KAN"),
    Line2D([], [], marker="D", ls="none", mfc=S.HEAD["bspline"], mec=S.HEAD["bspline"],
           ms=3.6, label="B-spline KAN"),
    Line2D([], [], marker="o", ls="none", mfc="white", mec=S.HEAD["cheb"],
           ms=4.2, label="open, $p \\geq 0.05$"),
    Line2D([], [], marker="s", ls="none", mfc=S.GAIN_TINT, mec=S.GAIN_TINT, ms=8,
           label="KAN ahead"),
    Line2D([], [], marker="s", ls="none", mfc=S.LOSS_TINT, mec=S.LOSS_TINT, ms=8,
           label="MLP ahead"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.012),
           columnspacing=1.2, handletextpad=0.45, borderpad=0.2)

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
    w.writerow(["dataset", "source", "head", "head_mean_pct", "matched_mlp_mean_pct",
                "delta_pp", "p_paired_t", "n_seeds"])
    w.writerows(records)
print("fig1 ok", STEM)






