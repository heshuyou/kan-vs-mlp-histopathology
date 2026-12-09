# -*- coding: utf-8 -*-
"""Recompute the per-head summary of a result file with the correct matched reference.

Historically every head in the summary was compared against ``wide`` (the MLP matched to
the Chebyshev budget).  For the B-spline head that is the wrong reference: its budget is
matched by ``wide_bs``.  This script recomputes the summary from ``res`` and adds, for
every head, the fields

    matched_reference, diff_vs_matched, t_vs_matched, p_vs_matched

while leaving every pre-existing key in place.  ``res`` is copied through untouched, so
any table recomputed from the per-seed accuracies is unaffected.

Usage: python rev_resummarize.py <file.json> [more files]
"""
import json
import sys
import numpy as np
from scipy import stats

MATCHED = {"bspline": "wide_bs"}


def main(paths):
    for path in paths:
        d = json.load(open(path, encoding="utf-8"))
        res, summ = d["res"], d.get("summary", {})
        for h, s in summ.items():
            ref = MATCHED.get(h, "wide" if h != "wide" else None)
            s["matched_reference"] = ref
            if ref is None or ref not in res:
                continue
            a = np.array(res[h]["acc"], dtype=float)
            b = np.array(res[ref]["acc"], dtype=float)
            s["diff_vs_matched"] = float(a.mean() - b.mean())
            if len(a) > 1 and a.std(ddof=1) != 0 or b.std(ddof=1) != 0:
                t, p = stats.ttest_rel(a, b)
                s["t_vs_matched"] = float(t)
                s["p_vs_matched"] = float(p)
        with open(path, "w", encoding="utf-8", newline="\n") as fo:
            json.dump(d, fo, indent=2)
            fo.write("\n")
        print(path)
        for h in ("bspline",):
            if h in summ:
                s = summ[h]
                print("  %s: vs %s = %+.4f pp (p=%s) | legacy vs wide = %+.4f pp"
                      % (h, s.get("matched_reference"), s.get("diff_vs_matched", float("nan")),
                         ("%.3g" % s["p_vs_matched"]) if "p_vs_matched" in s else "-",
                         s.get("diff_vs_wide", float("nan"))))


if __name__ == "__main__":
    main(sys.argv[1:])