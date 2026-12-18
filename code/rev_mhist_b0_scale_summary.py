# -*- coding: utf-8 -*-
"""Summarise the MHIST rescaling sweep on the second compressed source (EfficientNet-B0).

This is the companion of `rev_mhist_phikon2_scale{1,2,4}.json` for the first source.
The same KAN/MLP pair is trained on the feature block multiplied by a global scale
s in {1, 2, 4}, 20 seeds per scale, and the Chebyshev deficit is tracked against the
s = 1 runs with a paired t-test over the same 20 seeds. The recovered share is

    (|delta at s=1| - |delta at s|) / |delta at s=1|

Inputs are the three per-scale result files written by

    python rerun_protocol_fm.py --feats mhist_feats_b0.npz \
           --train-file train_mhist.txt --val-file val_mhist.txt \
           --heads cheb,wide --seeds 20 --scale {1,2,4} \
           --out rev_mhist_b0_s{1,2,4}_n20.json

and the output feeds Table S12 of the supplement (Section S10).
"""
import os
import json
import argparse
import numpy as np
from scipy import stats

KAN = os.environ.get(
    "KAN_DATA",
    os.path.dirname(os.path.abspath(__file__)),
)

SCALES = [(1.0, "rev_mhist_b0_s1_n20.json"),
          (2.0, "rev_mhist_b0_s2_n20.json"),
          (4.0, "rev_mhist_b0_s4_n20.json")]


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, np.array(d["res"]["cheb"]["acc"], float), np.array(d["res"]["wide"]["acc"], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=str, default=KAN, help="directory holding the per-scale result files")
    ap.add_argument("--out", type=str, default="rev_mhist_b0_scale_summary.json", help="output file name")
    args = ap.parse_args()

    out = {"source": "efficientnet_b0", "dim": 1280, "seeds": 20, "scales": {}}
    base = None
    for s, fn in SCALES:
        _, c, w = load(os.path.join(args.dir, fn))
        if base is None:
            base = c
        t, p = stats.ttest_rel(c, base)
        out["scales"][str(s)] = dict(cheb=float(c.mean()), cheb_sd=float(c.std(ddof=1)),
                                     wide=float(w.mean()), wide_sd=float(w.std(ddof=1)),
                                     delta=float((c - w).mean()),
                                     t_vs_s1=float(t), p_vs_s1=float(p))
        print("s=%g  cheb %.3f +/- %.3f  wide %.3f +/- %.3f  delta %.3f  (vs s=1: t %.2f, p %.4f)"
              % (s, c.mean(), c.std(ddof=1), w.mean(), w.std(ddof=1), (c - w).mean(), t, p))

    d1 = out["scales"]["1.0"]["delta"]
    for s in ("2.0", "4.0"):
        rec = (abs(d1) - abs(out["scales"][s]["delta"])) / abs(d1) * 100
        out["scales"][s]["recovered_pct"] = float(rec)
        print("scale %s  recovered %.1f%% of the scale-1 deficit" % (s, rec))

    path = os.path.join(args.dir, args.out)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print("saved", os.path.basename(path))


if __name__ == "__main__":
    main()