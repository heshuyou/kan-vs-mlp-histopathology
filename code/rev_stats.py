# -*- coding: utf-8 -*-
"""Revision statistics for manuscript v35 (review R1/R2/R3, roadmap R1-R3).

Reads the per-seed JSONs only (no retraining) and produces:
  rev_cells.csv        one row per (dataset, source): ceiling flag, cheb/wide and
                       bs/wide_bs margins, paired t, TOST at delta, MDD, Holm
  rev_stats_summary.json
CEILING rule (pre-registered here, stated in the manuscript):
  a cell is UNTESTABLE if the matched MLP's mean accuracy is >= 99.5 % or its
  seed sd is exactly 0.00 (both are reported by the authors themselves).
TOST: paired differences d_i; two one-sided tests against +/-delta with
  scipy.stats.ttest_1samp; p_tost = max(p_lower, p_upper).
"""
import os, json, math
import numpy as np
from scipy import stats

KAN = os.path.dirname(os.path.abspath(__file__))
DELTA = 0.3          # pp equivalence bound used in the manuscript
DELTA_ALT = 0.5

# (dataset, source, json, cheb_ref, bs_ref)
CELLS = [
    ("LC25000", "R50",        "lc25000_threeway_resnet50_n20.json",     "wide", "wide_bs"),
    ("LC25000", "B0",         "lc25000_threeway_efficientnet_b0_n20.json", "wide", "wide_bs"),
    ("LC25000", "Phikon",     "featsrc_phikon_20seed.json",   "wide", "wide_bs"),
    ("LC25000", "Phikon-v2",  "featsrc_phikon2_20seed.json",  "wide", "wide_bs"),
    ("LC25000", "DINOv2-L",   "featsrc_dinov2l_20seed.json",  "wide", "wide_bs"),
    ("LC25000", "UNI",        "featsrc_uni_20seed.json",      "wide", "wide_bs"),
    ("LC25000", "UNI2-h",     "featsrc_uni2h_20seed.json",    "wide", "wide_bs"),
    ("LC25000", "Virchow2",   "featsrc_virchow2_20seed.json", "wide", "wide_bs"),
    ("CRC",     "R50",        "crc9_threeway_n20.json",       "wide", "wide_bs"),
    ("CRC",     "B0",         "crc9_fm_b0_20seed.json",       "wide", "wide_bs"),
    ("CRC",     "Phikon",     "crc9_fm_phikon_20seed.json",   "wide", "wide_bs"),
    ("CRC",     "Phikon-v2",  "crc9_fm_phikon2_20seed.json",  "wide", "wide_bs"),
    ("CRC",     "DINOv2-L",   "crc9_fm_dinov2l_20seed.json",  "wide", "wide_bs"),
    ("CRC",     "UNI",        "crc9_fm_uni_20seed.json",      "wide", "wide_bs"),
    ("CRC",     "UNI2-h",     "crc9_fm_uni2h_20seed.json",    "wide", "wide_bs"),
    ("CRC",     "Virchow2",   "crc9_fm_virchow2_20seed.json", "wide", "wide_bs"),
    ("MHIST",   "R50",        "mhist_fm_resnet50_20seed.json",  "wide", "wide_bs"),
    ("MHIST",   "B0",         "mhist_fm_b0_20seed.json",        "wide", "wide_bs"),
    ("MHIST",   "Phikon",     "mhist_fm_phikon_20seed.json",    "wide", "wide_bs"),
    ("MHIST",   "Phikon-v2",  "mhist_fm_phikon2_20seed.json",   "wide", "wide_bs"),
    ("MHIST",   "DINOv2-L",   "mhist_fm_dinov2l_20seed.json",   "wide", "wide_bs"),
    ("MHIST",   "UNI",        "mhist_fm_uni_20seed.json",       "wide", "wide_bs"),
    ("MHIST",   "UNI2-h",     "mhist_fm_uni2h_20seed.json",     "wide", "wide_bs"),
    ("MHIST",   "Virchow2",   "mhist_fm_virchow2_20seed.json",  "wide", "wide_bs"),
]


def load(fn):
    with open(os.path.join(KAN, fn), encoding="utf-8") as f:
        return json.load(f)


def _acc(x):
    """Accept either a list of per-seed accuracies or a dict with an 'acc' list."""
    if isinstance(x, dict):
        return x.get("acc", x.get("accuracy"))
    return x


def paired(a, b, delta=DELTA):
    a, b = np.array(_acc(a), float), np.array(_acc(b), float)
    d = a - b
    n = len(d)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    t, p = stats.ttest_rel(a, b)
    # TOST
    se = sd / math.sqrt(n)
    t_low = (md + delta) / se          # H0: d <= -delta
    t_up = (md - delta) / se           # H0: d >= +delta
    p_low = float(1 - stats.t.cdf(t_low, n - 1))
    p_up = float(stats.t.cdf(t_up, n - 1))
    p_tost = max(p_low, p_up)
    # equivalently, the 90 % CI must fit inside +/-delta
    ci90 = stats.t.ppf(0.95, n - 1) * se
    lo, hi = md - ci90, md + ci90
    # minimum detectable difference at 80 % power
    mdd = (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * se
    return dict(n=n, mean_a=float(a.mean()), sd_a=float(a.std(ddof=1)),
                mean_b=float(b.mean()), sd_b=float(b.std(ddof=1)),
                diff=md, sd_diff=sd, t=float(t), p=float(p),
                ci_lo=float(lo), ci_hi=float(hi), p_tost=p_tost,
                tost_equiv=bool(p_tost < 0.05), mdd=float(mdd))


ALT_BS = {("CRC", "R50"): "crc9_threeway_bspline_n20.json"}


def main():
    rows = []
    for ds, src, fn, cref, bref in CELLS:
        j = load(fn)
        res, meta = j["res"], j.get("meta", {})
        for head, ref, kind in (("cheb", cref, "cheb"), ("bspline", bref, "bspline")):
            if head not in res and head == "bspline" and (ds, src) in ALT_BS:
                res = load(ALT_BS[(ds, src)])["res"]
            if head not in res or ref not in res:
                print("  MISSING", ds, src, head)
                continue
            s = paired(res[head], res[ref])
            mlp_mean = s["mean_b"]
            mlp_sd = s["sd_b"]
            ceiling = bool(mlp_mean >= 99.5 or mlp_sd == 0.0)
            rows.append(dict(dataset=ds, source=src, head=kind, ref=ref,
                             mlp_mean=mlp_mean, mlp_sd=mlp_sd, ceiling=ceiling,
                             **{k: v for k, v in s.items() if k not in ("mean_b", "sd_b")}))
            print("%-7s %-10s %-7s MLP %8.3f+-%.3f  d=%+7.3f  p=%.2e  TOST p=%.3f %s  MDD=%.3f %s"
                  % (ds, src, kind, mlp_mean, mlp_sd, s["diff"], s["p"], s["p_tost"],
                     "EQUIV" if s["tost_equiv"] else "not-equiv", s["mdd"],
                     "CEIL" if ceiling else ""))

    # Holm over the 16 B-spline cells of Tables 4-5 (as in the manuscript)
    fam = [r for r in rows if r["head"] == "bspline" and r["dataset"] in ("CRC", "MHIST")]
    fam_sorted = sorted(fam, key=lambda r: r["p"])
    m = len(fam_sorted)
    alive = True
    for i, r in enumerate(fam_sorted):
        thr = 0.05 / (m - i) if alive else 0.0
        r["holm_threshold"] = thr
        r["holm_survives"] = bool(alive and r["p"] <= thr)
        if not (alive and r["p"] <= thr):
            alive = False

    # headline counts, restricted to measurable cells
    cheb = [r for r in rows if r["head"] == "cheb"]
    meas = [r for r in cheb if not r["ceiling"]]
    cnt_not_better = sum(1 for r in meas if r["diff"] > -DELTA and not r["tost_equiv"] )  # placeholder
    # decision categories on measurable cells
    def cat(r):
        if r["tost_equiv"]:
            return "equivalent"
        if r["diff"] < 0 and r["p"] < 0.05:
            return "mlp_better"
        if r["diff"] > 0 and r["p"] < 0.05:
            return "kan_better"
        if r["ci_lo"] > DELTA or r["ci_hi"] < -DELTA:
            return "difference_unresolved"
        return "inconclusive"
    for r in cheb:
        r["category"] = "untestable" if r["ceiling"] else cat(r)
    for r in [x for x in rows if x["head"] == "bspline"]:
        r["category"] = "untestable" if r["ceiling"] else cat(r)

    counts = {}
    for r in cheb:
        counts[r["category"]] = counts.get(r["category"], 0) + 1

    summary = dict(delta=DELTA, delta_alt=DELTA_ALT, n_cells_cheb=len(cheb),
                   cheb_counts=counts,
                   n_ceiling=sum(1 for r in cheb if r["ceiling"]),
                   n_measurable=len(meas),
                   bs_holm_survivors=[f"{r['dataset']}/{r['source']}" for r in fam if r["holm_survives"]],
                   bs_holm_total=len(fam))
    with open(os.path.join(KAN, "rev_stats_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, cells=rows), f, indent=2, ensure_ascii=False)

    import csv
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(KAN, "rev_cells.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n== summary ==")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    # sensitivity at delta = 0.5
    eq2 = sum(1 for r in cheb if paired_from_row(r, DELTA_ALT)["tost_equiv"] and not r["ceiling"])
    print("equivalence at delta=%.1f (measurable cheb cells): %d" % (DELTA_ALT, eq2))


def paired_from_row(r, delta):
    # recompute TOST at another delta from the stored moments
    md, se, n = r["diff"], r["sd_diff"] / math.sqrt(r["n"]), r["n"]
    p_low = float(1 - stats.t.cdf((md + delta) / se, n - 1))
    p_up = float(stats.t.cdf((md - delta) / se, n - 1))
    return {"p_tost": max(p_low, p_up), "tost_equiv": max(p_low, p_up) < 0.05}


if __name__ == "__main__":
    main()
