"""Fig. 4 — cross-dataset transfer: where the loss sits, and why.

(a) Balanced accuracy of each head minus the threshold-free AUROC of the same
head on the same partition, in percentage points: 0 is the ceiling the head
itself sets, the open marker is the default 0.5 decision point and the filled
marker the best threshold found on the report partition. (b) The mechanism:
mean absolute pre-softmax output of the KAN head relative to the MLP matched
to its budget. Source data: fig4_decision_point.csv.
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
STEM = os.path.join(OUT, "fig3_decision_point")

S.setup()

def rerun_recs():
    """Panel (a) from the threshold-rule rerun (rev_thresh_source.json); the
    logit ratios are carried over from the diag4 diagnostic run, whose heads
    are the only ones for which mean |logit| was recorded."""
    import json
    path = os.path.join(D.KAN, "rev_thresh_source.json")
    d = json.load(open(path, encoding="utf-8"))
    out = []
    for src in ("dinov2l", "phikon", "uni", "virchow2"):
        rec = {"src": src, "label": D.SRC_LABEL[src]}
        for head in ("cheb", "bspline", "wide", "wide_bs"):
            rec[head] = {k: float(d[src][head][k])
                         for k in ("bacc_argmax", "bacc_opt", "auroc")}
        old = D.load("diag4_%s.json" % src)["raw"]
        lc = np.mean([r["logit_abs_mean"] for r in old["cheb"]])
        lw = np.mean([r["logit_abs_mean"] for r in old["wide"]])
        lb = np.mean([r["logit_abs_mean"] for r in old["bspline"]])
        lwb = np.mean([r["logit_abs_mean"] for r in old["wide_bs"]])
        rec["ratio_cheb"], rec["ratio_bs"] = lc / lw, lb / lwb
        out.append(rec)
    return out

recs = rerun_recs()

fig = plt.figure(figsize=(S.FIGW, 2.95))
gs = fig.add_gridspec(1, 2, left=0.135, right=0.985, top=0.868, bottom=0.245,
                      wspace=0.19, width_ratios=[1.55, 1.0])
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# ---------------- panel a: distance below the head's own AUROC ---------------
ax_a.set_xlim(-23.0, 1.8)
ax_a.set_xticks([-21, -14, -7, 0])
ax_a.set_xticklabels(["-21", "-14", "-7", "0"])
ax_a.axvspan(-23.0, 0, color=S.LOSS_TINT, zorder=0, lw=0)
ax_a.axvline(0, color="#666666", lw=0.7, zorder=1)

rows = []
for r in recs:
    for head, mk in (("cheb", "o"), ("bspline", "D")):
        gap_def = r[head]["bacc_argmax"] - r[head]["auroc"]
        gap_cal = r[head]["bacc_opt"] - r[head]["auroc"]
        rows.append((r["label"], head, gap_def, gap_cal, mk,
                     r[head]["bacc_argmax"], r[head]["bacc_opt"], r[head]["auroc"]))

y = np.arange(len(rows))
for i, (lab, head, gd, gc, mk, ba, bc, au) in enumerate(rows):
    ax_a.plot([gd, gc], [y[i], y[i]], "-", color=S.HEAD[head], lw=1.0, alpha=0.75,
              zorder=2)
    ax_a.plot(gd, y[i], mk, ms=3.9, mfc="white", mec=S.HEAD[head], mew=0.9, zorder=3)
    ax_a.plot(gc, y[i], mk, ms=4.4, mfc=S.HEAD[head], mec=S.HEAD[head], mew=0.6, zorder=4)
    if i < len(rows) - 1 and rows[i + 1][0] != lab:
        ax_a.axhline(y[i] + 0.5, color="#EFEFEF", lw=0.4, zorder=0)

ax_a.set_ylim(-0.7, len(rows) - 0.3)
ax_a.invert_yaxis()
ax_a.set_yticks(y)
ax_a.set_yticklabels(["%s %s" % (lab, "Cheb." if head == "cheb" else "B-spl.")
                      for lab, head in [(r[0], r[1]) for r in rows]])
ax_a.tick_params(axis="y", length=0)
ax_a.set_xlabel("Balanced accuracy minus the head's own AUROC (pp)")
ax_a.set_title("Loss at the decision point", fontsize=7, pad=4)
S.panel_label(ax_a, "a")
S.style_axes(ax_a, "x")

# the worst row carries the number the panel argues
worst = min(rows, key=lambda t: t[2])
ax_a.annotate("%+.1f pp" % worst[2], xy=(worst[2], y[rows.index(worst)]),
              xytext=(7, -1), textcoords="offset points", fontsize=6,
              color=S.HEAD[worst[1]], ha="left", va="top",
              arrowprops=dict(arrowstyle="-", color=S.HEAD[worst[1]], lw=0.4,
                              shrinkA=0, shrinkB=3))

# ---------------- panel b: logit amplitude ratio -----------------------------
labs = [r["label"] for r in recs]
xs = np.arange(len(recs))
w = 0.34
ratio_c = [r["ratio_cheb"] for r in recs]
ratio_b = [r["ratio_bs"] for r in recs]
ax_b.bar(xs - w / 2, ratio_c, width=w, color=S.HEAD["cheb"], edgecolor="black",
         linewidth=0.35, zorder=3, label="Chebyshev / matched MLP")
ax_b.bar(xs + w / 2, ratio_b, width=w, color=S.HEAD["bspline"], edgecolor="black",
         linewidth=0.35, zorder=3, label="B-spline / matched MLP")
ax_b.axhline(1.0, color="#666666", lw=0.7, ls="--", zorder=2)
ax_b.set_xticks(xs)
ax_b.set_xticklabels(labs, fontsize=6, rotation=28, ha="right", rotation_mode="anchor")
ax_b.set_ylim(0, 4.1)
ax_b.set_yticks([0, 1, 2, 3, 4])
ax_b.set_ylabel("Mean |logit| ratio (KAN / matched MLP)")
ax_b.set_title("Sharper logits, same ranking", fontsize=7, pad=4)
S.panel_label(ax_b, "b")
S.style_axes(ax_b, "y")
ax_b.annotate("%.1f" % max(ratio_c), xy=(0 - w / 2, max(ratio_c)), xytext=(0, 3),
              textcoords="offset points", fontsize=6, color=S.HEAD["cheb"],
              ha="center", va="bottom")

handles = [
    Line2D([], [], marker="o", ls="none", mfc="white", mec=S.HEAD["cheb"], mew=0.9,
           ms=3.9, label="default 0.5 threshold (open)"),
    Line2D([], [], marker="o", ls="none", mfc=S.HEAD["cheb"], mec=S.HEAD["cheb"],
           ms=4.4, label="best threshold, upper bound (filled)"),
    Line2D([], [], marker="o", ls="none", mfc="white", mec="black", ms=3.9,
           label="Chebyshev head (circle)"),
    Line2D([], [], marker="D", ls="none", mfc="white", mec="black", ms=3.9,
           label="B-spline head (diamond)"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.010),
           columnspacing=1.3, handletextpad=0.45, borderpad=0.2)

fig.canvas.draw()
require_matplotlib_panel_alignment(
    fig,
    axes=[ax_a, ax_b],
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
    w_ = csv.writer(fh)
    w_.writerow(["source", "head", "bacc_argmax_pct", "bacc_calibrated_pct", "auroc_pct",
                 "gap_argmax_pp", "gap_calibrated_pp", "logit_ratio"])
    for r in recs:
        for head in ("cheb", "bspline"):
            w_.writerow([r["label"], head, round(r[head]["bacc_argmax"], 2),
                         round(r[head]["bacc_opt"], 2), round(r[head]["auroc"], 2),
                         round(r[head]["bacc_argmax"] - r[head]["auroc"], 2),
                         round(r[head]["bacc_opt"] - r[head]["auroc"], 2),
                         round(r["ratio_cheb"] if head == "cheb" else r["ratio_bs"], 2)])
print("fig4 ok")







