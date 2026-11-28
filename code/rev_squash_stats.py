# -*- coding: utf-8 -*-
"""Squash-saturation statistics of the Chebyshev head's input mapping (review R8).

The Chebyshev edge maps its scalar input through u = 2*sigmoid(x) - 1 before
evaluating T_0..T_5(u).  For |x| > 3 the squash is within 5 % of its asymptote,
so most of the basis range is used by a narrow band of inputs, and the gradient
of u with respect to x is < 0.05.  This script measures, per dataset/source:
  frac_gt3        share of feature entries with |x| > 3
  frac_gt2        share with |x| > 2
  med_iqr_u       median over dimensions of the 5-95 % range of u
  frac_degen      share of dimensions whose u-range is < 0.10 (basis effectively
                  evaluated at a constant)
No training is involved: u depends on the input magnitude alone.
"""
import os, json
import numpy as np

KAN = os.path.dirname(os.path.abspath(__file__))
SETS = [
    ("LC25000", "lc25000_feats_{}.npz", ["resnet50", "efficientnet_b0", "phikon", "phikon2",
                                         "dinov2l", "uni", "uni2h", "virchow2"]),
    ("CRC", "crc9_feats_{}.npz", ["b0", "phikon", "phikon2", "dinov2l", "uni", "uni2h", "virchow2"]),
    ("CRC", "crc9_resnet50_feats.npz", []),
    ("MHIST", "mhist_feats_{}.npz", ["resnet50", "b0", "phikon", "phikon2", "dinov2l",
                                     "uni", "uni2h", "virchow2"]),
]


def stats(X):
    X = X.astype(np.float32)
    u = 2.0 / (1.0 + np.exp(-X)) - 1.0
    q = np.percentile(u, [5, 95], axis=0)
    iqr = q[1] - q[0]
    return dict(n=int(X.shape[0]), dim=int(X.shape[1]),
                frac_gt3=float((np.abs(X) > 3).mean() * 100),
                frac_gt2=float((np.abs(X) > 2).mean() * 100),
                med_iqr_u=float(np.median(iqr)),
                frac_degen=float((iqr < 0.10).mean() * 100))


def main():
    rows = []
    for ds, pat, srcs in SETS:
        if srcs:
            for s in srcs:
                fn = os.path.join(KAN, pat.format(s))
                if not os.path.exists(fn):
                    print("missing", fn)
                    continue
                d = np.load(fn, allow_pickle=True)
                X = d["X"] if "X" in d.files else np.vstack([d["Xtr"], d["Xva"]])
                r = stats(X)
                r.update(dataset=ds, source=s)
                rows.append(r)
                print("%-7s %-14s n=%5d dim=%4d  |x|>3 %5.1f%%  |x|>2 %5.1f%%  medIQR(u) %.3f  degen %5.1f%%"
                      % (ds, s, r["n"], r["dim"], r["frac_gt3"], r["frac_gt2"], r["med_iqr_u"], r["frac_degen"]))
        else:
            fn = os.path.join(KAN, pat)
            d = np.load(fn, allow_pickle=True)
            X = d["X"] if "X" in d.files else np.vstack([d["Xtr"], d["Xva"]])
            r = stats(X)
            r.update(dataset=ds, source="R50")
            rows.append(r)
            print("%-7s %-14s n=%5d dim=%4d  |x|>3 %5.1f%%  |x|>2 %5.1f%%  medIQR(u) %.3f  degen %5.1f%%"
                  % (ds, "R50", r["n"], r["dim"], r["frac_gt3"], r["frac_gt2"], r["med_iqr_u"], r["frac_degen"]))
    json.dump(rows, open(os.path.join(KAN, "rev_squash_stats.json"), "w", encoding="utf-8"), indent=2)
    print("saved rev_squash_stats.json")


if __name__ == "__main__":
    main()
