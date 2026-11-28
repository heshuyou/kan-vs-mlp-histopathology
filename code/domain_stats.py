"""Input-domain statistics of the frozen features on MHIST (for manuscript Table 3)."""
import json, os, numpy as np

K = os.environ.get(
    "KAN_DATA",
    os.path.dirname(os.path.abspath(__file__)),
)
SRC = ["resnet50", "phikon", "dinov2l", "b0", "phikon2", "uni", "uni2h", "virchow2"]
NAME = {"resnet50": "ResNet50", "phikon": "Phikon", "dinov2l": "DINOv2-L",
        "b0": "EfficientNet-B0", "phikon2": "Phikon-v2", "uni": "UNI",
        "uni2h": "UNI2-h", "virchow2": "Virchow2"}


def effrank(X, n=1500):
    X = X[:n]
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = s ** 2
    p = p / p.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


rows = []
for s in SRC:
    f = os.path.join(K, f"mhist_feats_{s}.npz")
    z = np.load(f)
    X = z["X"].astype(np.float32) if "X" in z else np.concatenate([z["Xtr"], z["Xva"]], axis=0).astype(np.float32)
    inside = float(np.mean((X >= -1) & (X <= 1)) * 100)
    medabs = float(np.median(np.abs(X)))
    frac_dim = float(np.mean(np.abs(X).mean(axis=0) > 1) * 100)
    rows.append(dict(src=NAME[s], dim=int(X.shape[1]), n=int(X.shape[0]),
                     std=float(X.std()), inside_1=inside, med_abs=medabs,
                     frac_dim_gt1=frac_dim, effrank=effrank(X)))
    print(f"{NAME[s]:16s} d={X.shape[1]:5d} sd={X.std():.3f} in[-1,1]={inside:5.2f}% "
          f"med|x|={medabs:.3f} dims>1={frac_dim:5.1f}% effrank={rows[-1]['effrank']:6.2f}")

with open(os.path.join(K, "mhist_domstats.json"), "w") as fh:
    json.dump(rows, fh, indent=2)
print("written")
