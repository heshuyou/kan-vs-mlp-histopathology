# -*- coding: utf-8 -*-
"""Build the MHIST train/val lists (official split, 2,175 / 977; label: HP=0, SSA=1)."""
import csv, os
BASE = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
ANN = os.path.join(BASE, "MHIST", "MHIST", "annotations.csv")
rows = {"train": [], "test": []}
with open(ANN, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        part = r["Partition"].strip()
        lab = 1 if r["Majority Vote Label"].strip() == "SSA" else 0
        rel = f"MHIST/MHIST/images/{r['Image Name'].strip()}"
        rows["test" if part == "test" else "train"].append((rel, lab))
for k, fn in (("train", "train_mhist.txt"), ("test", "val_mhist.txt")):
    with open(os.path.join(BASE, fn), "w", encoding="utf-8") as f:
        for rel, lab in rows[k]:
            f.write(f"{rel} {lab}\n")
    from collections import Counter
    print(fn, len(rows[k]), Counter(l for _, l in rows[k]))
