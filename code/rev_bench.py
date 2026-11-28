# -*- coding: utf-8 -*-
"""Batched throughput and peak memory for the five heads (review R3, roadmap R7).

Single-image latency is dominated by kernel-launch and framework overhead; a
slide-level pipeline would batch its patches.  For each head and batch size
{1, 8, 32} we report ms per batch, ms per patch, patches per second, and peak
CUDA memory, over three rounds of 20 warm-up + 100 timed forward passes.
"""
import os, sys, json, time
import numpy as np
import torch

KAN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KAN)
from rerun_protocol_fm import build_cheb_head, build_bspline_head

from clean_lc25000_heads import build_mlp_head, build_mlp_matched, n_params, DEVICE

DIMS = [1024, 2048, 2560]
BATCHES = [1, 8, 32]
ROUNDS = 3
WARM = 20
ITER = 100


def bench(head, dim, bs):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, dim, device=DEVICE)
    head = head.to(DEVICE).eval()
    with torch.no_grad():
        for _ in range(WARM):
            head(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITER):
            head(x)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / ITER * 1000
    peak = torch.cuda.max_memory_allocated() / 1e6
    return ms, peak


def main():
    out = {"device": torch.cuda.get_device_name(0), "rounds": ROUNDS, "warm": WARM, "iter": ITER, "rows": []}
    for dim in DIMS:
        ref_cheb = build_cheb_head(dim, 5)
        ref_bs = build_bspline_head(dim, 5)
        heads = {"narrow": lambda: build_mlp_head(dim, 5),
                 "cheb": lambda: build_cheb_head(dim, 5),
                 "wide": lambda: build_mlp_matched(dim, 5, n_params(ref_cheb))[0],
                 "bspline": lambda: build_bspline_head(dim, 5),
                 "wide_bs": lambda: build_mlp_matched(dim, 5, n_params(ref_bs))[0]}
        params = {k: n_params(v()) for k, v in heads.items()}
        print(dim, params, flush=True)
        for bs in BATCHES:
            for name, b in heads.items():
                vals = []
                peak = 0
                for r in range(ROUNDS):
                    ms, pk = bench(b(), dim, bs)
                    vals.append(ms); peak = max(peak, pk)
                med = float(np.median(vals))
                row = dict(dim=dim, batch=bs, head=name, params=params[name],
                           ms_batch=med, ms_patch=med / bs, patch_per_s=1000.0 / (med / bs),
                           ms_range=[float(min(vals)), float(max(vals))], peak_mb=peak)
                out["rows"].append(row)
                print(f"  dim {dim} bs {bs:>2d} {name:<8s} {med:8.2f} ms/batch "
                      f"({row['ms_patch']:6.2f} ms/patch, {row['patch_per_s']:8.1f} patch/s) "
                      f"peak {peak:6.0f} MB", flush=True)
    json.dump(out, open(os.path.join(KAN, "rev_bench.json"), "w", encoding="utf-8"), indent=2)
    print("saved rev_bench.json")


if __name__ == "__main__":
    main()
