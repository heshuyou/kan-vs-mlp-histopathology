# -*- coding: utf-8 -*-
"""Collect the two B-spline input-mapping controls into one summary file.

Controls (both 10 seeds, seeds 42 ... 500, i.e. the first ten of the main runs):
  squash : the logistic map u = 2*sigmoid(x) - 1 is applied to the whole feature matrix,
           so the B-spline head and its parameter-matched MLP see the same bounded input;
  grid   : the B-spline grid spans the 0.1-99.9 percentile range of the training features
           instead of [-1, 1]; the matched MLP is untouched, so its main-run numbers are
           reused as the reference.

Writes rev_bs_support_summary.json.
"""
import json
import os
import numpy as np
from scipy import stats

KAN = os.environ.get("KAN_DATA", os.path.dirname(os.path.abspath(__file__)))

CELLS = [
    ("LC25000/ResNet50", "lc_r50", "lc25000_threeway_resnet50_n20.json", "five-class, saturated"),
    ("CRC nine-class/DINOv2-L", "crc9_dino", "crc9_fm_dinov2l_20seed.json", "nine-class"),
    ("MHIST/ResNet50", "mhist_r50", "mhist_fm_resnet50_20seed.json", "binary, headroom"),
    ("MHIST/Phikon", "mhist_ph", "mhist_fm_phikon_20seed.json", "binary, headroom"),
]


def load(name):
    return json.load(open(os.path.join(KAN, name), encoding="utf-8"))


def paired(a, b):
    a, b = np.array(a, float), np.array(b, float)
    t, p = stats.ttest_rel(a, b)
    return dict(n=int(len(a)), mean_bs=float(a.mean()), mean_mlp=float(b.mean()),
                diff=float(a.mean() - b.mean()), t=float(t), p=float(p),
                sd_bs=float(a.std(ddof=1)), sd_mlp=float(b.std(ddof=1)))


out = {"note": "B-spline input-mapping controls. squash: logistic map on both heads; "
               "grid: spline grid set to the 0.1-99.9 percentile range of the training "
               "features, matched MLP untouched (main-run reference reused).",
       "seeds": [42, 123, 2024, 7, 99, 100, 200, 300, 400, 500], "cells": {}}

for label, key, basefile, note in CELLS:
    base = load(basefile)
    entry = {"role": note, "baseline_20_seeds": paired(base["res"]["bspline"]["acc"],
                                                       base["res"]["wide_bs"]["acc"])}
    sq = load(f"rev_bs_squash_{key}.json")
    entry["squash_10_seeds"] = paired(sq["res"]["bspline"]["acc"], sq["res"]["wide_bs"]["acc"])
    gr = load(f"rev_bs_grid_{key}.json")
    entry["grid_10_seeds"] = paired(gr["res"]["bspline"]["acc"],
                                    base["res"]["wide_bs"]["acc"][:10])
    entry["grid_range"] = gr["meta"]["grid_range"]
    out["cells"][label] = entry
    b = entry["baseline_20_seeds"]
    s = entry["squash_10_seeds"]
    g = entry["grid_10_seeds"]
    print(f"{label:26s} base {b['diff']:+.3f} | squash {s['diff']:+.3f} (p={s['p']:.2g}) "
          f"| grid{s['n'] and entry['grid_range']} {g['diff']:+.3f} (p={g['p']:.2g})")

with open(os.path.join(KAN, "rev_bs_support_summary.json"), "w", encoding="utf-8",
          newline="\n") as fo:
    json.dump(out, fo, indent=2)
    fo.write("\n")
print("wrote rev_bs_support_summary.json")