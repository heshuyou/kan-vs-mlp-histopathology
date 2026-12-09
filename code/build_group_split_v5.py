# -*- coding: utf-8 -*-
"""Prototype-grouped split, v5 (final).

Cached 'thumbs' are float32 standardized 64x64 crops, so they are rescaled per image
to 8 bit before rotation (min-max), which keeps the per-image contrast normalization
that the NCC comparison relies on.

Candidates: cosine kNN within class on cached ResNet50 features (rank ~1 for true
copies) UNION the 67-dim rotation-invariant descriptor.
Verification: 64x64 NCC over the full dihedral group (8) x 9 rotations (+-50 deg),
transform applied to ONE member only; self-pairs excluded.
Grouping: scipy connected components; stratified split at component level.

Reproducibility note: this script documents how the pair/NCC table was produced. It
reads the 64x64 thumbnail cache and the ResNet50 feature cache, neither of which is
deposited (both are rebuilt from the images). The deposited table
`data/lc25000_dup_pairs_v5.npz` carries every candidate pair with its best NCC, so the
grouped split of Section 5.5 can be rebuilt from it with `build_group_split_final.py`
at any threshold, without this script.
"""
import os, json
import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

BASE = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
CACHE = os.path.join(BASE, "KAN", "lc25000_group_cache.npz")
FEATS = os.path.join(BASE, "KAN", "lc25000_feats_resnet50.npz")
ANGLES = [-50, -37.5, -25, -12.5, 0, 12.5, 25, 37.5, 50]
THR = 0.97
K_FEAT, K_DESC = 30, 30
PAIRS_NPZ = os.path.join(BASE, "KAN", "lc25000_dup_pairs_v5.npz")


def to_u8(thumbs, size=64):
    t = thumbs.reshape(len(thumbs), size, size).astype(np.float32)
    lo = t.min(axis=(1, 2), keepdims=True)
    hi = t.max(axis=(1, 2), keepdims=True)
    rng = np.maximum(hi - lo, 1e-6)
    return ((t - lo) / rng * 255.0).astype(np.uint8)


def transforms(u8, size=64):
    imgs = [Image.fromarray(x) for x in u8]
    n = len(imgs)
    for dih in range(4):
        base_imgs = [im.transpose(Image.ROTATE_90 * dih) if dih else im for im in imgs]
        for mirror in (False, True):
            src = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in base_imgs] if mirror else base_imgs
            for ang in ANGLES:
                out = np.empty((n, size * size), dtype=np.uint8)
                for i, im in enumerate(src):
                    out[i] = np.asarray(im.rotate(float(ang), resample=Image.BILINEAR)
                                        if ang else im, dtype=np.uint8).ravel()
                yield "d%d_m%d_a%+05.1f" % (dih, int(mirror), ang), out


def knn_pairs(X, labels, k):
    out = set()
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(idx)), metric="cosine").fit(X[idx])
        _, nb = nn.kneighbors(X[idx])
        for r, row in enumerate(nb):
            for j in row[1:]:
                a, b = int(idx[r]), int(idx[j])
                out.add((min(a, b), max(a, b)))
    return out


def main():
    os.makedirs(os.path.join(BASE, "KAN"), exist_ok=True)
    d = np.load(CACHE)
    thumbs, desc, labels = d["thumbs"], d["desc"], d["labels"]
    n = len(labels)
    f = np.load(FEATS)
    F = np.vstack([f["Xtr"], f["Xva"]]).astype(np.float32)
    F /= (np.linalg.norm(F, axis=1) + 1e-9)[:, None]
    u8 = to_u8(thumbs)
    print("images", n, "u8 range", u8.min(), u8.max(), flush=True)

    cand = knn_pairs(F, labels, K_FEAT) | knn_pairs(desc, labels, K_DESC)
    cand = np.array(sorted(cand), dtype=np.int64)
    print("candidate pairs", len(cand), flush=True)

    R = u8.reshape(len(u8), -1).astype(np.float32)
    R /= (np.linalg.norm(R, axis=1) + 1e-9)[:, None]

    best = np.zeros(len(cand), dtype=np.float32)
    for ti, (name, T) in enumerate(transforms(u8)):
        Tf = T.astype(np.float32)
        Tf /= (np.linalg.norm(Tf, axis=1) + 1e-9)[:, None]
        for s in range(0, len(cand), 40000):
            ch = cand[s:s + 40000]
            v = np.einsum("ij,ij->i", Tf[ch[:, 0]], R[ch[:, 1]])
            seg = best[s:s + 40000]
            np.maximum(seg, v, out=seg)
        print("  %-16s pairs>=%.2f : %d" % (name, THR, int((best >= THR).sum())), flush=True)

    keep = cand[best >= THR]
    np.savez(PAIRS_NPZ, pairs=cand, ncc=best, labels=labels)
    print("verified pairs", len(keep), "| median ncc %.4f" % float(np.median(best[best >= THR]),), flush=True)

    A = coo_matrix((np.ones(len(keep)), (keep[:, 0], keep[:, 1])), shape=(n, n))
    ncomp, roots = connected_components(A, directed=False)
    u, cnt = np.unique(roots, return_counts=True)
    print("components %d | multi %d | images in groups %d (%.1f%%) | max %d"
          % (ncomp, int((cnt > 1).sum()), int(cnt[cnt > 1].sum()),
             100.0 * cnt[cnt > 1].sum() / n, int(cnt.max())), flush=True)
    print("size hist", np.bincount(cnt)[:15], flush=True)

    rng = np.random.RandomState(0)
    tr_rows = [ln.split() for ln in open(os.path.join(BASE, "train_clean.txt"), encoding="utf-8") if ln.strip()]
    va_rows = [ln.split() for ln in open(os.path.join(BASE, "val_clean.txt"), encoding="utf-8") if ln.strip()]
    paths = [r[0] for r in tr_rows] + [r[0] for r in va_rows]
    y = np.array([int(r[1]) for r in tr_rows] + [int(r[1]) for r in va_rows])
    is_val = np.zeros(n, dtype=bool)
    for c in np.unique(y):
        g = np.unique(roots[y == c])
        rng.shuffle(g)
        is_val |= np.isin(roots, g[: int(round(0.20 * len(g)))])

    with open(os.path.join(BASE, "train_group2.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(paths[i] for i in range(n) if not is_val[i]) + "\n")
    with open(os.path.join(BASE, "val_group2.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(paths[i] for i in range(n) if is_val[i]) + "\n")
    np.save(os.path.join(BASE, "KAN", "lc25000_group2_labels.npy"), roots)

    stats = {"n_images": int(n), "n_pairs": int(len(keep)), "n_components": int(ncomp),
             "n_multi": int((cnt > 1).sum()), "images_in_groups": int(cnt[cnt > 1].sum()),
             "frac_in_groups": float(cnt[cnt > 1].sum() / n), "max_cluster": int(cnt.max()),
             "size_hist": np.bincount(cnt)[:15].tolist(),
             "threshold": THR, "k_feat": K_FEAT, "k_desc": K_DESC, "angles": ANGLES,
             "median_ncc_of_pairs": float(np.median(best[best >= THR])),
             "n_train": int((~is_val).sum()), "n_val": int(is_val.sum()),
             "val_frac": float(is_val.mean())}
    json.dump(stats, open(os.path.join(BASE, "KAN", "lc25000_group2_stats.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
