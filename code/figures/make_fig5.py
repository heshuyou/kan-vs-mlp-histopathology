"""Fig. 5 — error structure of the Chebyshev head on LC25000.

(a) Confusion matrix of one seed, with a logarithmic colour scale so that the
cells holding two or three images stay visible against the cells holding more
than nine hundred; empty cells are white. (b) The error count per true class
for all three seeds. Source data: fig5_confusion.csv.
"""

import csv
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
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
STEM = os.path.join(OUT, "fig5_confusion")

SHORT = ["Colon ACA", "Colon benign", "Lung ACA", "Lung benign", "Lung SCC"]
SEED = 42
SEEDS = (42, 123, 2024)

S.setup()
d = D.load("threeway_error_result.json")
runs = {r["seed"]: r for r in d["runs"]}
cm = np.asarray(runs[SEED]["confusion"], dtype=int)
n_tot = int(cm.sum())

fig = plt.figure(figsize=(S.FIGW, 3.05))
gs = fig.add_gridspec(1, 2, left=0.105, right=0.985, top=0.865, bottom=0.295,
                      wspace=0.30, width_ratios=[1.18, 1.0])

# ---------------- panel a: confusion matrix ---------------------------------
ax_a = fig.add_subplot(gs[0, 0])
masked = np.ma.masked_where(cm == 0, cm)
cmap = plt.get_cmap("Blues").copy()
cmap.set_bad("white")
norm = LogNorm(vmin=1, vmax=cm.max())
im = ax_a.imshow(masked, cmap=cmap, norm=norm, aspect="equal")
ax_a.set_xticks(range(5))
ax_a.set_yticks(range(5))
ax_a.set_xticklabels([l.replace(" ", "\n") for l in SHORT], fontsize=6, rotation=0,
                   ha="center", va="top", linespacing=1.15)
ax_a.set_yticklabels(SHORT, fontsize=6)
ax_a.set_xlabel("Predicted class", labelpad=4)
ax_a.set_ylabel("True class", labelpad=1)
ax_a.set_title("One seed, %d report images" % n_tot, fontsize=7, pad=4)
for spine in ax_a.spines.values():
    spine.set_visible(False)
ax_a.tick_params(length=0)

for i in range(5):
    for j in range(5):
        v = cm[i, j]
        if v == 0:
            continue
        rgb = cmap(norm(v))
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        ax_a.text(j, i, "%d" % v, ha="center", va="center", fontsize=6,
                  color="white" if lum < 0.55 else "#333333")
cb = fig.colorbar(im, ax=ax_a, fraction=0.040, pad=0.02, ticks=[1, 3, 10, 100, 900])
cb.ax.tick_params(labelsize=6, length=1.6, width=0.5)
cb.ax.minorticks_off()  # the log minor labels would render below 5 pt
cb.ax.set_yticklabels(["1", "3", "10", "100", "900"])  # plain digits, no 4.2 pt superscripts
cb.outline.set_linewidth(0.4)
cb.set_label("Images (log scale)", fontsize=6.5, labelpad=2)
S.panel_label(ax_a, "a")

# ---------------- panel b: errors per true class ----------------------------
ax_b = fig.add_subplot(gs[0, 1])
errs = np.asarray([np.asarray(runs[s]["confusion"], dtype=int).sum(axis=1)
                   - np.diag(np.asarray(runs[s]["confusion"], dtype=int))
                   for s in SEEDS], dtype=float)
means = errs.mean(axis=0)
x = np.arange(5)
ax_b.bar(x, means, width=0.62, color="#E9E9E9", edgecolor="black", linewidth=0.4,
         zorder=2)
for k in range(errs.shape[0]):
    ax_b.plot(x + (k - 1) * 0.14, errs[k], "o", ms=2.6, mfc="white",
              mec=S.HEAD["cheb"], mew=0.6, zorder=3)
ax_b.set_xticks(x)
ax_b.set_xticklabels([l.replace(" ", "\n") for l in SHORT], fontsize=6, rotation=0,
                   ha="center", va="top", linespacing=1.15)
ax_b.set_ylabel("Misclassified images")
ax_b.set_ylim(0, max(errs.max() * 1.30, 6))  # tight, so the bars fill the panel
ax_b.set_yticks([0, 5, 10, 15, 20, 25])
ax_b.set_title("Errors by true class", fontsize=7, pad=4)
S.panel_label(ax_b, "b")

worst = int(np.argmax(means))
ax_b.annotate("%d / %d" % (int(round(means[worst])), int(cm.sum(axis=1)[worst])),
              xy=(worst, means[worst]), xytext=(0, 7), textcoords="offset points",
              fontsize=6, ha="center", va="bottom", color="#333333")

ax_b.legend([Line2D([], [], marker="o", ls="none", mfc="white", mec=S.HEAD["cheb"],
                    mew=0.6, ms=2.8, label="seeds 42, 123, 2024")],
            ["seeds 42, 123, 2024"], loc="upper right", handletextpad=0.4,
            borderpad=0.3)

fig.canvas.draw()
require_matplotlib_panel_alignment(
    fig,
    axes=[ax_a, ax_b],
    exclude_axes=[cb.ax],
    row_groups=[["a", "b"]],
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
    w.writerow(["panel", "true_class", "predicted_class", "count", "seed"])
    for s in SEEDS:
        c = np.asarray(runs[s]["confusion"], dtype=int)
        for i in range(5):
            for j in range(5):
                w.writerow(["a" if s == SEED else "b", SHORT[i], SHORT[j], int(c[i, j]), s])
    for i in range(5):
        w.writerow(["b", SHORT[i], "mean_errors", round(means[i], 2), ""])
print("fig5 ok; n=%d; recall=%s" % (n_tot, np.round(np.diag(cm) / cm.sum(axis=1), 4)))










