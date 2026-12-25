#!/usr/bin/env python3
"""Run DDSF super-resolution inference on a single image or directory of images."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ddsf.utils import load_ddsf_model

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _collect_inputs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


@torch.no_grad()
def _forward_tiled(
    model: torch.nn.Module,
    lq: torch.Tensor,
    scale: int,
    tile: int,
    tile_overlap: int,
    gamma_spec: float,
    use_fp16: bool,
) -> torch.Tensor:
    b, c, h, w = lq.shape
    if tile <= 0 or (h <= tile and w <= tile):
        with torch.amp.autocast(device_type=lq.device.type, dtype=torch.float16, enabled=use_fp16):
            return model(lq, gamma_spec=gamma_spec)

    stride = tile - tile_overlap
    if stride <= 0:
        raise ValueError("tile must be larger than tile_overlap")

    out = torch.zeros((b, c, h * scale, w * scale), device=lq.device, dtype=torch.float32)
    weight = torch.zeros_like(out)

    h_idx_list = list(range(0, max(1, h - tile + 1), stride))
    if h_idx_list[-1] + tile < h:
        h_idx_list.append(max(0, h - tile))
    w_idx_list = list(range(0, max(1, w - tile + 1), stride))
    if w_idx_list[-1] + tile < w:
        w_idx_list.append(max(0, w - tile))

    for hi in h_idx_list:
        for wi in w_idx_list:
            patch = lq[:, :, hi : min(hi + tile, h), wi : min(wi + tile, w)]
            with torch.amp.autocast(device_type=lq.device.type, dtype=torch.float16, enabled=use_fp16):
                sr_patch = model(patch, gamma_spec=gamma_spec).float()
            out[:, :, hi * scale : (hi + patch.shape[2]) * scale, wi * scale : (wi + patch.shape[3]) * scale] += sr_patch
            weight[:, :, hi * scale : (hi + patch.shape[2]) * scale, wi * scale : (wi + patch.shape[3]) * scale] += 1.0

    return out / weight.clamp(min=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="DDSF single-image or folder super-resolution inference")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to pretrained DDSF .pth weights")
    parser.add_argument("--input", type=str, required=True, help="Input LR image file or folder")
    parser.add_argument("--output", type=str, required=True, help="Output SR image file or folder")
    parser.add_argument("--config", type=str, default="", help="Optional YAML model config path")
    parser.add_argument("--scale", type=int, default=0, help="Upscale factor override (2, 3, or 4)")
    parser.add_argument("--gamma_spec", type=float, default=1.0, help="LW-PGWF spectral residual strength (default: 1.0)")
    parser.add_argument("--tile", type=int, default=0, help="Optional LR tile size for high-resolution inputs (0 = full image)")
    parser.add_argument("--tile_overlap", type=int, default=32, help="Tile overlap in LR pixels when --tile > 0")
    parser.add_argument("--fp16", action="store_true", help="Enable CUDA FP16 autocast")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16 and device.type == "cuda")

    model, scale = load_ddsf_model(
        ckpt_path=args.ckpt,
        config_path=args.config or None,
        scale=args.scale,
        device=device,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded DDSF x{scale} | Params: {num_params / 1e3:.2f}K | gamma_spec={args.gamma_spec} | Device: {device}")

    in_path = Path(args.input)
    out_path = Path(args.output)
    inputs = _collect_inputs(in_path)

    single_file_out = in_path.is_file() and out_path.suffix.lower() in IMG_EXTS
    if single_file_out:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path.mkdir(parents=True, exist_ok=True)

    for img_p in inputs:
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lq = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

        sr = _forward_tiled(model, lq, scale, args.tile, args.tile_overlap, args.gamma_spec, use_fp16)
        sr_u8 = sr[0].float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

        save_p = out_path if single_file_out else (out_path / f"{img_p.stem}_DDSF_x{scale}.png")
        cv2.imwrite(str(save_p), cv2.cvtColor(sr_u8, cv2.COLOR_RGB2BGR))
        print(f"Saved: {save_p} ({sr_u8.shape[1]}x{sr_u8.shape[0]})")


if __name__ == "__main__":
    main()
