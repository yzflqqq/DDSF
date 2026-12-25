#!/usr/bin/env python3
"""Profile DDSF parameters, optional fvcore MACs, peak GPU VRAM, and latency."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ddsf.archs import build_ddsf


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile DDSF model complexity and inference speed")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/ddsf_x4.yaml"))
    parser.add_argument("--h", type=int, default=180, help="LR input height (e.g. 180 for 720p x4)")
    parser.add_argument("--w", type=int, default=320, help="LR input width (e.g. 320 for 720p x4)")
    parser.add_argument("--repeats", type=int, default=30, help="Timed forward passes on GPU")
    parser.add_argument("--fp16", action="store_true", help="Benchmark with CUDA FP16 autocast")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ddsf(cfg["model"]).to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    n_stages = len(model.stages)
    s0 = model.stages[0]
    n_attn = len(s0.attn_layers) * n_stages
    pdse_p = sum(p.numel() for p in s0.pdse.parameters()) * n_stages
    attn_p = sum(sum(p.numel() for p in layer.mixer.parameters()) for layer in s0.attn_layers) * n_stages
    spec_p = sum(p.numel() for p in s0.pgwf.parameters()) * n_stages
    ffn_p = sum(sum(p.numel() for p in layer.ffn.parameters()) for layer in s0.attn_layers) * n_stages
    tail_p = sum(p.numel() for p in s0.stage_tail.parameters()) * n_stages

    prec = "FP16" if (args.fp16 and device.type == "cuda") else "FP32"
    print(f"Model        : DDSF (x{model.upscale})")
    print(f"Input Shape  : 1x3x{args.h}x{args.w} -> 1x3x{args.h * model.upscale}x{args.w * model.upscale}")
    print(f"Total Params : {total_params / 1e3:.2f} K")
    print("  Breakdown  :")
    print(f"    D-PDSE    x{n_stages:2d}      : {pdse_p / 1e3:6.2f}K ({pdse_p / total_params * 100:4.1f}%)")
    print(f"    PSA-RoPE  x{n_attn:2d}      : {attn_p / 1e3:6.2f}K ({attn_p / total_params * 100:4.1f}%)")
    print(f"    LW-PGWF   x{n_stages:2d}      : {spec_p / 1e3:6.2f}K ({spec_p / total_params * 100:4.1f}%)")
    print(f"    ConvGLU   x{n_attn:2d}      : {ffn_p / 1e3:6.2f}K ({ffn_p / total_params * 100:4.1f}%)")
    print(f"    StageTail x{n_stages:2d}      : {tail_p / 1e3:6.2f}K ({tail_p / total_params * 100:4.1f}%)")

    x = torch.randn(1, 3, args.h, args.w, device=device)
    try:
        from fvcore.nn import FlopCountAnalysis

        with torch.no_grad():
            macs = FlopCountAnalysis(model, x).total()
        print(f"MACs (fvcore, excl. SDPA/FFT): {macs / 1e9:.2f} G")
    except Exception as e:
        print(f"MACs check skipped: {e}")

    if device.type == "cuda":
        with torch.no_grad():
            for _ in range(10):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=args.fp16):
                    _ = model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=args.fp16):
                    out = model(x)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.repeats * 1000.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"Output Shape : {tuple(out.shape)}")
        print(f"Peak VRAM    : {peak_mb:.1f} MB ({prec})")
        print(f"Latency      : {dt:.2f} ms ({prec})")
    else:
        with torch.no_grad():
            out = model(x)
        print(f"Output Shape : {tuple(out.shape)} (CPU mode; GPU timing skipped)")


if __name__ == "__main__":
    main()
