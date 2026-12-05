"""Build the BreaKHis lists: official 5 folds (patient-level), per-fold magnification
subsets, and a strict variant that drops patient 13412.

Each output line is "relative/path label" (relative to the paper root), matching
train_mhist.txt.
"""
import os, sys, json, collections

BASE = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
ROOT = os.path.join(BASE, "BreaKHis_v1", "histology_slides", "breast")
FOLDS = os.path.join(BASE, "mkfold")
MAGS = ("40", "100", "200", "400")
LEAK_PT = "13412"


def scan():
    """Return {filename: (rel_path, mag, patient, bin_label)}"""
    idx = {}
    for dp, dn, fn in os.walk(ROOT):
        for f in fn:
            if not f.lower().endswith(".png"):
                continue
            full = os.path.join(dp, f)
            rel = os.path.relpath(full, BASE).replace("\\", "/")
            mag = os.path.basename(dp).rstrip("Xx")
            parts = f[:-4].split("-")
            patient = parts[2] if len(parts) >= 5 else "?"
            lab = 0 if "/benign/" in full.replace("\\", "/") else 1
            idx[f] = (rel, mag, patient, lab)
    return idx


def main():
    idx = scan()
    print(f"scanned {len(idx)} images")
    manifest = {}
    for f in range(1, 6):
        rec = []
        with open(os.path.join(FOLDS, f"dsfold{f}.txt"), encoding="utf-8") as fh:
            for line in fh:
                c = line.split("|")
                if len(c) < 4:
                    continue
                name = c[0].strip()
                grp = c[3].strip()
                if name not in idx:
                    print("  MISS", name)
                    continue
                rel, mag, pt, lab = idx[name]
                rec.append((rel, mag, pt, lab, grp))

        for tag, keep in (("", None), ("_strict", LEAK_PT)):
            def ok(r):
                return keep is None or r[2] != keep
            for mag in MAGS:
                tr = [f"{r[0]} {r[3]}" for r in rec if r[1] == mag and r[4] == "train" and ok(r)]
                te = [f"{r[0]} {r[3]}" for r in rec if r[1] == mag and r[4] == "test" and ok(r)]
                for sub, rows in (("tr", tr), ("te", te)):
                    p = os.path.join(BASE, f"bk_f{f}_{sub}{mag}{tag}.txt")
                    with open(p, "w", encoding="utf-8") as fh:
                        fh.write("\n".join(rows) + "\n")
            if keep is None:
                p = os.path.join(BASE, f"bk_f{f}_all200.txt")
                rows = [f"{r[0]} {r[3]}" for r in rec if r[1] == "200"]
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(rows) + "\n")

        pts_tr = sorted({r[2] for r in rec if r[4] == "train"})
        pts_te = sorted({r[2] for r in rec if r[4] == "test"})
        manifest[f"fold{f}"] = {
            "n_all": len(rec),
            "train_pts": len(pts_tr), "test_pts": len(pts_te),
            "overlap": sorted(set(pts_tr) & set(pts_te)),
            "per_mag": {m: {"train": sum(1 for r in rec if r[1] == m and r[4] == "train"),
                            "test": sum(1 for r in rec if r[1] == m and r[4] == "test")} for m in MAGS},
            "per_mag_200_lab": {
                "train_pos": sum(1 for r in rec if r[1] == "200" and r[4] == "train" and r[3] == 1),
                "train_neg": sum(1 for r in rec if r[1] == "200" and r[4] == "train" and r[3] == 0),
                "test_pos": sum(1 for r in rec if r[1] == "200" and r[4] == "test" and r[3] == 1),
                "test_neg": sum(1 for r in rec if r[1] == "200" and r[4] == "test" and r[3] == 0),
            },
        }

    # Full manifest (one feature extraction covers every experiment)
    allrows = [f"{v[0]} {v[3]}" for v in idx.values()]
    with open(os.path.join(BASE, "bk_all.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(allrows)) + "\n")

    with open(os.path.join(BASE, "KAN", "bk_folds_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
