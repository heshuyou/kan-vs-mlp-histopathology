# -*- coding: utf-8 -*-
"""Rebuild md5_lc25000.csv, the de-duplicated LC25000 inventory.

Reads the two split lists from $KAN_BASE, hashes every image once and writes
`md5_lc25000.csv` (relative path, md5, integer label, class name, partition).
23,720 rows: 18,976 train + 4,744 report. Two images with the same hash would
mean the de-duplication failed, so the script also reports the distinct-hash count.
"""
import csv
import hashlib
import os
import re

BASE = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "md5_lc25000.csv")

CLASS_NAME = {0: "Colon ACA", 1: "Colon benign", 2: "Lung ACA", 3: "Lung benign", 4: "Lung SCC"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_from_name(name):
    """LC25000 class from the file name, underscores stripped."""
    stem = re.sub(r"[^a-z]", "", os.path.basename(name).lower())
    stem = re.sub(r"\d+", "", stem)
    for prefix, lab in (("colonaca", 0), ("colonn", 1), ("lungaca", 2),
                        ("lungn", 3), ("lungscc", 4)):
        if stem.startswith(prefix):
            return lab
    raise ValueError("unknown LC25000 class prefix: %r" % name)


def main():
    rows = []
    for part, fn in (("train", "train_clean.txt"), ("report", "val_clean.txt")):
        with open(os.path.join(BASE, fn), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rel = line.split()[0]
                lab = label_from_name(rel)
                rows.append((rel.replace("\\", "/"),
                             md5(os.path.join(BASE, rel)), lab, part))
    rows.sort()
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "md5", "label", "class", "partition"])
        for rel, h, lab, part in rows:
            w.writerow([rel, h, lab, CLASS_NAME[lab], part])
    print("rows:", len(rows), "unique hashes:", len({r[1] for r in rows}))
    for part in ("train", "report"):
        print(" ", part, sum(1 for r in rows if r[3] == part))
    print("written:", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
