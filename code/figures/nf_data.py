"""Data layer for the v34 figure set.

Every plotted number is read from the result JSONs of the KAN repository, never
typed into a script, so the figures cannot drift away from the tables. Each
loader returns the raw per-seed accuracy vectors; means, spreads and paired
t-tests are computed here with one definition (mean, sample SD with ddof=1,
two-sided paired t-test over the same seeds).
"""

import json
import os

import numpy as np
from scipy import stats

KAN = os.environ.get(
    "KAN_DATA",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

# display names, canonical capitalization
SRC_LABEL = {
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "b0": "EfficientNet-B0",
    "phikon": "Phikon",
    "phikon2": "Phikon-v2",
    "dinov2l": "DINOv2-L",
    "uni": "UNI",
    "uni2h": "UNI2-h",
    "virchow2": "Virchow2",
}

# dataset -> source -> (file for probe/narrow/cheb/wide, file for bspline/wide_bs)
FILES = {
    "lc": {
        "resnet50": ("lc25000_threeway_resnet50_n20.json", None),
        "efficientnet_b0": ("lc25000_threeway_efficientnet_b0_n20.json", None),
        "phikon": ("featsrc_phikon_20seed.json", None),
        "phikon2": ("featsrc_phikon2_20seed.json", None),
        "dinov2l": ("featsrc_dinov2l_20seed.json", None),
        "uni": ("featsrc_uni_20seed.json", None),
        "uni2h": ("featsrc_uni2h_20seed.json", None),
        "virchow2": ("featsrc_virchow2_20seed.json", None),
    },
    "crc": {
        "resnet50": ("crc9_threeway_n20.json", "crc9_threeway_bspline_n20.json"),
        "b0": ("crc9_fm_b0_20seed.json", None),
        "phikon": ("crc9_fm_phikon_20seed.json", None),
        "phikon2": ("crc9_fm_phikon2_20seed.json", None),
        "dinov2l": ("crc9_fm_dinov2l_20seed.json", None),
        "uni": ("crc9_fm_uni_20seed.json", None),
        "uni2h": ("crc9_fm_uni2h_20seed.json", None),
        "virchow2": ("crc9_fm_virchow2_20seed.json", None),
    },
    "mhist": {
        "resnet50": ("mhist_fm_resnet50_20seed.json", None),
        "b0": ("mhist_fm_b0_20seed.json", None),
        "phikon": ("mhist_fm_phikon_20seed.json", None),
        "phikon2": ("mhist_fm_phikon2_20seed.json", None),
        "dinov2l": ("mhist_fm_dinov2l_20seed.json", None),
        "uni": ("mhist_fm_uni_20seed.json", None),
        "uni2h": ("mhist_fm_uni2h_20seed.json", None),
        "virchow2": ("mhist_fm_virchow2_20seed.json", None),
    },
}

# CRC sources whose Chebyshev and B-spline blocks come from two separate runs
BS_HEAD = {"crc": {"resnet50": "bs"}}

DATASET_LABEL = {
    "lc": "LC25000",
    "crc": "CRC-VAL-HE-7K",
    "mhist": "MHIST",
}

_cache = {}


def load(name):
    if name not in _cache:
        with open(os.path.join(KAN, name), encoding="utf-8") as fh:
            _cache[name] = json.load(fh)
    return _cache[name]


def seeds(dataset, source, head):
    """Per-seed accuracies of one head, as a float array."""
    f_main, f_bs = FILES[dataset][source]
    if head in ("bspline", "wide_bs") and f_bs:
        return np.asarray(load(f_bs)["res"][head]["acc"], dtype=float)
    return np.asarray(load(f_main)["res"][head]["acc"], dtype=float)


def summary(dataset, source):
    """Mean/sd of every head, the two margins, and their paired t-tests."""
    out = {}
    for head in ("probe", "narrow", "cheb", "wide", "bspline", "wide_bs"):
        a = seeds(dataset, source, head)
        out[head] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                     "n": int(a.size)}
    ch, wd = seeds(dataset, source, "cheb"), seeds(dataset, source, "wide")
    bs, wbs = seeds(dataset, source, "bspline"), seeds(dataset, source, "wide_bs")
    if ch.size == wd.size:
        t, p = stats.ttest_rel(ch, wd)
        out["cheb"]["diff"], out["cheb"]["p"], out["cheb"]["t"] = (
            float(ch.mean() - wd.mean()), float(p), float(t))
    if bs.size == wbs.size:
        t2, p2 = stats.ttest_rel(bs, wbs)
        out["bspline"]["diff"], out["bspline"]["p"], out["bspline"]["t"] = (
            float(bs.mean() - wbs.mean()), float(p2), float(t2))
    return out


def dataset_rows(dataset):
    """All sources of one dataset, sorted by the matched MLP's mean accuracy.

    Sorting on the matched-MLP baseline rather than on the gain puts the rows
    with headroom at the top and the saturated ones at the bottom, which is the
    reading order the argument needs.
    """
    rows = []
    for src in FILES[dataset]:
        s = summary(dataset, src)
        rows.append({
            "src": src, "label": SRC_LABEL[src], "stats": s,
            "baseline": 0.5 * (s["wide"]["mean"] + s["wide_bs"]["mean"]),
        })
    rows.sort(key=lambda r: r["baseline"])
    return rows


def cross_domain():
    """diag4 files: threshold-dependent and threshold-free metrics per source.

    Each stored entry is [mean, sd] over the four seeds; the figure uses the
    mean. The logit column is the ratio of mean |logit| of the KAN head to that
    of the MLP matched to its budget, which is the definition of Table 7.
    """
    out = []
    for src in ("dinov2l", "phikon", "uni", "virchow2"):
        d = load("diag4_%s.json" % src)
        rec = {"src": src, "label": SRC_LABEL[src], "seeds": int(d["seeds"])}
        raw = d["raw"]
        for head in ("cheb", "wide", "bspline", "wide_bs"):
            rec[head] = {
                key: float(np.mean([r[key] for r in raw[head]]))
                for key in ("bacc_argmax", "bacc_opt", "auroc", "logit_abs_mean")
            }
        rec["ratio_cheb"] = rec["cheb"]["logit_abs_mean"] / rec["wide"]["logit_abs_mean"]
        rec["ratio_bs"] = rec["bspline"]["logit_abs_mean"] / rec["wide_bs"]["logit_abs_mean"]
        out.append(rec)
    return out
