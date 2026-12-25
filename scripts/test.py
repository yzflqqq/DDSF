#!/usr/bin/env python3
"""Evaluate a pretrained DDSF model across standard bicubic SR benchmarks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ddsf.data import SRBenchmarkDataset
from ddsf.utils import calc_psnr_ssim_y, load_ddsf_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DDSF on Set5/Set14/B100/Urban100/Manga109")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to pretrained DDSF .pth weights")
    parser.add_argument("--test_root", type=str, required=True, help="Root directory containing HR/<Set>/x<S> and LR/LRBI/<Set>/x<S>")
    parser.add_argument("--config", type=str, default="", help="Optional YAML model config path")
    parser.add_argument("--scale", type=int, default=0, help="Override upscale factor (2, 3, or 4)")
    parser.add_argument("--gamma_spec", type=float, default=1.0, help="LW-PGWF spectral residual strength (default: 1.0)")
    parser.add_argument("--save_dir", type=str, default="", help="Optional directory to save SR PNG outputs")
    parser.add_argument("--fp16", action="store_true", help="Enable CUDA FP16 autocast")
    parser.add_argument("--use_raw", action="store_true", help="Use raw model weights instead of EMA weights if both exist")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16 and device.type == "cuda")

    model, scale = load_ddsf_model(
        ckpt_path=args.ckpt,
        config_path=args.config or None,
        scale=args.scale,
        use_raw=args.use_raw,
        device=device,
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {args.ckpt} | Scale x{scale} | Params: {num_params / 1e3:.2f}K | gamma_spec={args.gamma_spec} | Device: {device}")
    print("-" * 74)

    test_root = Path(args.test_root)
    benchmarks = ["Set5", "Set14", "B100", "Urban100", "Manga109"]
    all_psnr, all_ssim = [], []

    for bname in benchmarks:
        hr_dir = test_root / "HR" / bname / f"x{scale}"
        lr_dir = test_root / "LR" / "LRBI" / bname / f"x{scale}"
        if not hr_dir.exists() or not lr_dir.exists():
            print(f"{bname:<10s} | SKIPPED (missing {hr_dir} or {lr_dir})")
            continue

        ds = SRBenchmarkDataset(str(hr_dir), str(lr_dir), scale=scale)
        psnrs, ssims = [], []

        out_b = (Path(args.save_dir) / bname) if args.save_dir else None
        if out_b is not None:
            out_b.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            for idx in range(len(ds)):
                item = ds[idx]
                lq = item["lq"].unsqueeze(0).to(device)
                gt_u8 = item["gt_rgb_u8"]
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                    sr = model(lq, gamma_spec=args.gamma_spec)
                sr_u8 = sr[0].float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                psnr, ssim = calc_psnr_ssim_y(sr_u8, gt_u8, crop_border=scale)
                psnrs.append(psnr)
                ssims.append(ssim)
                if out_b is not None:
                    cv2.imwrite(str(out_b / f"{item['name']}.png"), cv2.cvtColor(sr_u8, cv2.COLOR_RGB2BGR))

        mean_psnr = float(np.mean(psnrs))
        mean_ssim = float(np.mean(ssims))
        all_psnr.append(mean_psnr)
        all_ssim.append(mean_ssim)
        print(f"{bname:<10s} ({len(ds):>3d} imgs) | PSNR: {mean_psnr:6.2f} dB | SSIM: {mean_ssim:.4f}", flush=True)

    print("-" * 74)
    if all_psnr:
        print(f"{'Average':<10s} ({len(all_psnr):>3d} sets) | PSNR: {float(np.mean(all_psnr)):6.2f} dB | SSIM: {float(np.mean(all_ssim)):.4f}")


if __name__ == "__main__":
    main()
