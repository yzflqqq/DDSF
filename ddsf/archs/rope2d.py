from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_pad_2d(x: torch.Tensor, pad_l: int, pad_r: int, pad_t: int, pad_b: int) -> torch.Tensor:
    if pad_l == 0 and pad_r == 0 and pad_t == 0 and pad_b == 0:
        return x
    _, _, h, w = x.shape
    mode = "reflect" if (pad_l < w and pad_r < w and pad_t < h and pad_b < h) else "replicate"
    return F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode=mode)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class PixelStepRoPE2D(nn.Module):
    """Translation-invariant 2D Axial RoPE using pixel-step coordinates."""

    def __init__(self, head_dim: int, theta: float = 100.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}")
        quarter = head_dim // 4
        inv_freq = 1.0 / (theta ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_sin_cos(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        key = (h, w, str(device), dtype)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        pos_h = torch.arange(h, device=device, dtype=torch.float32)
        pos_w = torch.arange(w, device=device, dtype=torch.float32)
        angles_h = pos_h[:, None, None] * inv_freq[None, None, :]
        angles_w = pos_w[None, :, None] * inv_freq[None, None, :]
        angles = torch.cat([angles_h.expand(h, w, -1), angles_w.expand(h, w, -1)], dim=-1)
        angles = torch.cat([angles, angles], dim=-1)  # [H, W, D]
        sin = angles.sin().to(dtype=dtype)[None, None, :, :, :]  # [1, 1, H, W, D]
        cos = angles.cos().to(dtype=dtype)[None, None, :, :, :]
        if len(self._cache) >= 8:
            self._cache.clear()
        self._cache[key] = (sin, cos)
        return sin, cos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2D RoPE to tensor of shape [B, heads, H, W, D]."""
        sin, cos = self._get_sin_cos(x.shape[2], x.shape[3], x.device, x.dtype)
        return (x * cos) + (_rotate_half(x) * sin)
