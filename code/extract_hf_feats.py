# -*- coding: utf-8 -*-
"""
Generic feature extraction: cache frozen (pathology) foundation-model features to npz so that
head training can reuse them.

Supported:
  --model phikon        owkin/phikon        ViT-B/16  -> 768
  --model phikon2       owkin/phikon-v2     ViT-L/16  -> 1024
  --model dinov2l       facebook/dinov2-large ViT-L/16 -> 1024
    --model uni2h         MahmoodLab/UNI2-h   ViT-L/14@224 -> 1536 (loaded via timm)
    --model virchow2      paige-ai/Virchow2   ViT-H/14  -> 2560 (needs trust_remote_code; pending)

Input: a list file with one `relative/path [label]` per line (the label is optional), or
`class/file` for CRC.
Output: <out>.npz containing X (float32, N x D), paths (str) and labels (int, -1 by default).

Resumable: progress is written to <out>.npy (memmap) plus <out>.done and merged into npz at
the end.
"""
import os, sys, time, json, argparse
import numpy as np
import torch
from PIL import Image

TOK = os.environ.get("HF_TOKEN_FILE", os.path.expanduser("~/.cache/huggingface/token"))
if os.path.exists(TOK):
    with open(TOK, "r", encoding="ascii") as f:
        os.environ.setdefault("HF_TOKEN", f.read().strip())
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

MODELS = {
    "phikon":   {"repo": "owkin/phikon",        "dim": 768,  "size": 224, "kind": "hf"},
    "phikon2":  {"repo": "owkin/phikon-v2",     "dim": 1024, "size": 224, "kind": "hf"},
    "dinov2l":  {"repo": "facebook/dinov2-large", "dim": 1024, "size": 224, "kind": "hf"},
    "uni2h":    {"repo": "MahmoodLab/UNI2-h",   "dim": 1536, "size": 224, "kind": "timm_uni2h"},
    "uni":      {"repo": "MahmoodLab/UNI",      "dim": 1024, "size": 224, "kind": "timm_uni"},
    "virchow2": {"repo": "paige-ai/Virchow2",   "dim": 2560, "size": 224, "kind": "timm_virchow2"},
    "hibou":    {"repo": "histai/hibou-L",      "dim": 1024, "size": 224, "kind": "hf_remote"},
    "conch":    {"repo": "MahmoodLab/CONCH",    "dim": 512,  "size": 224, "kind": "conch"},
}


def read_list(paths, root):
    rows = []
    seen = set()
    for lp in paths:
        with open(lp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                    rel, lab = parts[0].strip(), int(parts[1])
                else:
                    rel, lab = line, -1
                if rel in seen:
                    continue
                seen.add(rel)
                rows.append((os.path.join(root, rel), lab))
    return rows


def build_hf(repo, kind):
    from transformers import AutoModel, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).eval()
    return model, proc, "hf"


def _build_timm_uni(repo, weight_file, **kw):
    """MahmoodLab models: timm architecture + official state_dict (current timm>=1.0 kwargs)."""
    import timm
    from functools import partial
    from huggingface_hub import hf_hub_download
    from torch import nn
    if "norm_eps" in kw:                       # local eps override (UNI uses 1e-6)
        eps = kw.pop("norm_eps")
        kw["norm_layer"] = partial(nn.LayerNorm, eps=eps)
    model = timm.create_model("vit_large_patch16_224", pretrained=False, **kw)
    sd = torch.load(hf_hub_download(repo, weight_file), map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval(), None, "timm"


def build_uni():
    return _build_timm_uni("MahmoodLab/UNI", "pytorch_model.bin",
                           img_size=224, patch_size=16, depth=24, num_heads=16,
                           init_values=1e-5, embed_dim=1024, num_classes=0,
                           no_embed_class=False, mlp_ratio=4, features_only=False,
                           dynamic_img_size=False, pos_embed="learn",
                           act_layer="gelu", norm_eps=1e-6)


def build_uni2h():
    import timm
    from huggingface_hub import hf_hub_download
    # ViT-H/14 (16 heads) + 8 registers + fused SwiGLU (fc1 8192 = 2x4096): int(1536*5.3333)=8192
    model = timm.create_model("vit_large_patch16_224", pretrained=False,
                              img_size=224, patch_size=14, depth=24, num_heads=24,
                              init_values=1e-5, embed_dim=1536, num_classes=0,
                              no_embed_class=True, reg_tokens=8, dynamic_img_size=False,
                              pos_embed="learn", mlp_layer=timm.layers.SwiGLUPacked,
                              mlp_ratio=5.33334)
    sd = torch.load(hf_hub_download("MahmoodLab/UNI2-h", "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval(), None, "timm"


def build_virchow2():
    """paige-ai/Virchow2: ViT-H/14 plus 4 register tokens; the official feature is
    [CLS || patch mean], 2560-d in total."""
    import timm
    from huggingface_hub import hf_hub_download
    # ViT-H/14 + 4 registers + fused SwiGLU (fc1 6832 = 2x3416): mlp_ratio 5.3375 gives hidden=6832
    model = timm.create_model("vit_huge_patch14_224", pretrained=False,
                              init_values=1e-4, num_classes=0, reg_tokens=4,
                              mlp_layer=timm.layers.SwiGLUPacked, mlp_ratio=5.3375)
    sd = torch.load(hf_hub_download("paige-ai/Virchow2", "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval(), None, "virchow2_tokens"


def build_hibou():
    import sys, types
    from transformers import AutoModel
    if "transformers.onnx" not in sys.modules:      # transformers>=5 removed this module but the remote code still imports it
        stub = types.ModuleType("transformers.onnx")
        stub.OnnxConfig = type("OnnxConfig", (), {})
        sys.modules["transformers.onnx"] = stub
    import transformers.utils.backbone_utils as _bu   # v5 slimmed down backbone_utils
    for _n in ("BackboneConfigMixin",):
        if not hasattr(_bu, _n):
            setattr(_bu, _n, type(_n, (), {}))
    if not hasattr(_bu, "get_aligned_output_features_output_indices"):
        setattr(_bu, "get_aligned_output_features_output_indices",
                lambda *a, **k: (None, None))
    model = AutoModel.from_pretrained("histai/hibou-L", trust_remote_code=True).eval()
    return model, None, "hf_remote"


def build_conch():
    """MahmoodLab/CONCH: a CLIP vision-language model; only the image encoder is used
    (448x448 ViT-B/16 -> 512-d)."""
    import open_clip
    from conch.open_clip_custom import create_model_from_pretrained
    model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=_hf_local("MahmoodLab/CONCH", "pytorch_model.bin"))
    return model.eval(), None, "conch"


def _hf_local(repo, fn):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fn)


def forward_feats(model, kind, batch, size):
    if kind == "hf":
        out = model(batch).last_hidden_state
        return out[:, 0]
    if kind == "hf_remote":
        out = model(batch)
        if getattr(out, "last_hidden_state", None) is not None:
            return out.last_hidden_state[:, 0]
        return out.pooler_output
    if kind == "virchow2_tokens":
        import torch as _t
        tok = model.forward_features(batch)          # [B, 1+4+256, 1280]
        return _t.cat([tok[:, 0], tok[:, 5:].mean(dim=1)], dim=1)   # 2560
    if kind == "conch":
        import torch as _t
        with _t.autocast("cuda", dtype=_t.float16):
            f = model.encode_image(batch, proj_contrast=False, normalize=False)
        return f
    return model(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--root", default=os.environ.get(
    "KAN_BASE",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    cfg = MODELS[args.model]
    rows = read_list(args.lists, args.root)
    if args.limit:
        rows = rows[:args.limit]
    N, D = len(rows), cfg["dim"]
    print(f"[{args.model}] {N} images -> dim {D}", flush=True)

    if cfg["kind"] == "hf":
        model, proc, kind = build_hf(cfg["repo"], cfg["kind"])
        size = cfg["size"]
    else:
        model, proc, kind = {"timm_uni": build_uni, "timm_uni2h": build_uni2h,
                             "timm_virchow2": build_virchow2, "hf_remote": build_hibou,
                             "conch": build_conch}[cfg["kind"]]()
        size = cfg["size"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        dev = args.device
    model = model.to(dev)
    if dev == "cuda":
        model = model.half()          # fp16 inference, required for 4 GB of VRAM
    torch.set_grad_enabled(False)
    if kind == "conch":               # CLIP normalization statistics
        m_, s_ = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    else:
        m_, s_ = MEAN, STD

    npy = args.out + ".npy"
    done_p = args.out + ".done"
    if os.path.exists(npy):
        X = np.lib.format.open_memmap(npy, mode="r+")
        got = int(open(done_p).read()) if os.path.exists(done_p) else 0
    else:
        X = np.lib.format.open_memmap(npy, mode="w+", dtype=np.float32, shape=(N, D))
        got = 0
    if X.shape != (N, D):
        sys.exit(f"shape mismatch: on-disk {X.shape} vs expected {(N, D)}")

    labels = np.array([lab for _, lab in rows], dtype=np.int32)
    paths = np.array([p for p, _ in rows])
    # Fully processed but the npz is missing or corrupt -> rebuild it from the memmap, do not re-run inference
    if got >= N:
        np.savez(args.out + ".npz", X=np.asarray(X), labels=labels, paths=paths)
        print("rebuild from memmap ->", args.out + ".npz", X.shape, flush=True)
        return

    t0 = time.time()
    i = got
    while i < N:
        j = min(i + args.batch, N)
        imgs = []
        for p, _ in rows[i:j]:
            im = Image.open(p)
            im = im.convert("RGB")
            if proc is not None:
                im = proc(images=im, return_tensors="pt")["pixel_values"][0]
            else:
                im = im.resize((size, size), Image.BILINEAR)
                a = np.asarray(im, dtype=np.float32) / 255.0
                a = (a - np.array(m_, dtype=np.float32)) / np.array(s_, dtype=np.float32)
                im = torch.from_numpy(a.transpose(2, 0, 1))
            imgs.append(im)
        batch = torch.stack(imgs).to(dev)
        if dev == "cuda":
            batch = batch.half()
        f = forward_feats(model, kind, batch, size)
        X[i:j] = f.detach().float().cpu().numpy()
        X.flush()
        i = j
        with open(done_p, "w") as fh:
            fh.write(str(i))
        if i % 2000 == 0 or i == N:
            el = time.time() - t0
            rate = (i - got) / max(el, 1e-6)
            eta = (N - i) / max(rate, 1e-6)
            print(f"  {i}/{N}  {rate:.1f} img/s  eta {eta/60:.1f} min", flush=True)

    labels = np.array([lab for _, lab in rows], dtype=np.int32)
    paths = np.array([p for p, _ in rows])
    np.savez(args.out + ".npz", X=np.asarray(X), labels=labels, paths=paths)
    print("saved:", args.out + ".npz", X.shape, flush=True)


if __name__ == "__main__":
    main()
