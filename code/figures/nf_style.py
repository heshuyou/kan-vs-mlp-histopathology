"""Shared publication style for the v34 manuscript figure set.

One style module for every figure, so the five figures read as one family:
Arial, 7 pt body, hairline spines, no top/right frame, the same marker
vocabulary and the same palette. Sizes are fixed to the elsarticle preprint
text width so that \\includegraphics can place each figure at its natural size.

Marker vocabulary (identical in every figure):
    circle  = Chebyshev KAN head
    diamond = B-spline KAN head
    square  = the MLP matched to the head's parameter budget
    filled  = p < 0.05, open = not significant
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation

# Optional panel-alignment gate. When the helper module is importable its
# measurement runs as part of finish(); otherwise the export proceeds without
# the gate so that the figures can still be rebuilt on a machine that does not
# carry the QA scripts.
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
except ImportError:  # pragma: no cover - optional QA dependency
    def require_matplotlib_panel_alignment(fig=None, **kwargs):
        """No-op stand-in: the panel-alignment gate is skipped, export continues."""
        return None

# \textwidth of elsarticle [12pt,preprint,3p] is 468.0 TeX pt = 466.19 PDF pt.
TEXTWIDTH_PT = 468.0 * 72.0 / 72.27
FIGW = TEXTWIDTH_PT / 72.0  # inches

# ---- palette ----------------------------------------------------------------
HEAD = {
    "cheb": "#0F4D92",     # Chebyshev KAN
    "bspline": "#9A4D8E",  # B-spline KAN
    "mlp": "#767676",      # matched MLP baseline
    "probe": "#B9B9B9",     # linear probe, only used where it carries a claim
}
DATASET = {
    "lc": "#3775BA",      # blue
    "crc": "#1F7A6C",     # dark teal
    "mhist": "#B67B22",   # amber
}
GAIN_TINT = "#E4F1E6"   # KAN more accurate
LOSS_TINT = "#FAE9E7"   # MLP more accurate
NEUTRAL = "#4D4D4D"
GRIDC = "#DDDDDD"


def setup():
    """Apply the figure contract once, before any axes are created."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",   # text stays editable in SVG
        "pdf.fonttype": 42,       # editable TrueType text in PDF
        "ps.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "savefig.bbox": None,      # keep the physical width exact
        "axes.unicode_minus": True,
    })


def panel_label(ax, letter, x=0.0, y=1.0, dx=-9.0, dy=3.0, size=8):
    """Bold lowercase panel letter at a fixed point offset from the corner."""
    offset = ScaledTranslation(dx / 72.0, dy / 72.0, ax.figure.dpi_scale_trans)
    ax.text(x, y, letter, transform=ax.transAxes + offset, fontsize=size,
            fontweight="bold", color="black", ha="left", va="bottom",
            clip_on=False)


def finish(fig, stem, panels=None, multi=False, dpi=600, exclude=None,
           row_groups=None, column_groups=None):
    """Run the alignment gate (multi-panel), then export the delivery bundle."""
    fig.canvas.draw()
    if multi:
        extra = {}
        if exclude:
            extra["exclude_axes"] = exclude
        if row_groups:
            extra["row_groups"] = row_groups
        if column_groups:
            extra["column_groups"] = column_groups
        require_matplotlib_panel_alignment(
            fig,
            axes=panels,
            json_out=stem + ".alignment.json",
            overlay_svg=stem + ".alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
            **extra,
        )
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".svg")
    fig.savefig(stem + ".tiff", dpi=dpi)
    plt.close(fig)


def style_axes(ax, grid_axis="none"):
    if grid_axis == "y":
        ax.yaxis.grid(True, color=GRIDC, lw=0.4, alpha=0.8)
        ax.set_axisbelow(True)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color=GRIDC, lw=0.4, alpha=0.8)
        ax.set_axisbelow(True)
