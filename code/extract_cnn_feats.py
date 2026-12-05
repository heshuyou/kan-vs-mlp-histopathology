# -*- coding: utf-8 -*-
"""Frozen features from ImageNet-pretrained CNNs (as in the paper: 224 px, ImageNet
normalization, global average pooling).
Used to complete the EfficientNet-B0 features for the nine-class CRC-VAL-HE-7K task (the
paper only had its LC25000 features).

python _extract_cnn_feats.py --backbone efficientnet_b0 --lists train_crc.txt val_crc.txt --out crc9_feats_b0
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

ROOT = os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def read_list(paths):
    rows, seen = [], set()
    for lp in paths:
        with open(lp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                rel, lab = (parts[0].strip(), int(parts[1])) if len(parts) == 2 and parts[1].lstrip("-").isdigit() else (line, -1)
                if rel in seen:
                    continue
                seen.add(rel)
                rows.append((os.path.join(ROOT, rel), lab))
    return rows


def build(name):
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        feat = m.features
        pool = nn.AdaptiveAvgPool2d(1)
        return nn.Sequential(feat, pool, nn.Flatten()).eval(), 1280
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    feat = nn.Sequential(*list(m.children())[:-2])
    return nn.Sequential(feat, nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval(), 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["efficientnet_b0", "resnet50"])
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    rows = read_list(args.lists)
    model, D = build(args.backbone)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).half()
    torch.set_grad_enabled(False)

    N = len(rows)
    X = np.zeros((N, D), dtype=np.float32)
    t0 = time.time()
    for i in range(0, N, args.batch):
        j = min(i + args.batch, N)
        arr = []
        for p, _ in rows[i:j]:
            im = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32) / 255.0
            a = (a - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
            arr.append(a.transpose(2, 0, 1))
        b = torch.from_numpy(np.stack(arr)).to(dev).half()
        X[i:j] = model(b).float().cpu().numpy()
        if j % 2000 == 0 or j == N:
            el = time.time() - t0
            print(f"  {j}/{N}  {j/max(el,1e-6):.1f} img/s", flush=True)

    labels = np.array([l for _, l in rows], dtype=np.int64)
    paths = np.array([p for p, _ in rows])
    np.savez(args.out + ".npz", X=X, labels=labels, paths=paths)
    print("saved", args.out + ".npz", X.shape, flush=True)


if __name__ == "__main__":
    main()
