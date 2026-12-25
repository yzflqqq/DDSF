from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lw_pgwf import LocalPolarGaussianWienerFilter
from .psa_rope import ProgressiveSemanticRoPEAttention


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1),
            (int(self.weight.shape[0]),),
            self.weight,
            self.bias,
            self.eps,
        ).permute(0, 3, 1, 2)


class ConvGLU(nn.Module):
    """Depthwise Gated Feed-Forward Network."""

    def __init__(self, dim: int = 64, exp_ratio: float = 0.75):
        super().__init__()
        hidden = int(dim * exp_ratio)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, 1, 0)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)
        self.proj_out = nn.Conv2d(hidden, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.proj_in(x).chunk(2, dim=1)
        return self.proj_out(u * F.gelu(self.dwconv(v)))


class ChannelCalibrationTail(nn.Module):
    """Depthwise 3x3 + Pointwise 1x1 + Squeeze-Excitation stage calibration."""

    def __init__(self, dim: int = 64, se_reduction: int = 4):
        super().__init__()
        mid = max(12, dim // se_reduction)
        self.dw = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1, 1, 0)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(mid, dim, 1, 1, 0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw(x))
        return y * self.se(y)


class DecoupledProgressiveSemanticEstimator(nn.Module):
    """Gradient-Decoupled Progressive Dense Semantic Estimator (D-PDSE).

    Updates the recurrent semantic state S^(l) from detached trunk features and predicts
    a 4-regime structural posterior (Smooth, Texture, Directional Edge, Periodic Grid).
    """

    def __init__(self, dim: int, sem_dim: int, num_regimes: int = 4):
        super().__init__()
        self.update = nn.Sequential(
            nn.Conv2d(dim + sem_dim, sem_dim, 1, 1, 0),
            nn.Conv2d(sem_dim, sem_dim, 3, 1, 1, groups=sem_dim),
            nn.GELU(),
            nn.Conv2d(sem_dim, sem_dim, 1, 1, 0),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(dim + sem_dim, sem_dim, 1, 1, 0),
            nn.Sigmoid(),
        )
        self.regime_head = nn.Conv2d(sem_dim, num_regimes, 1, 1, 0)

    def forward(self, feat: torch.Tensor, prev_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cat = torch.cat([feat.detach(), prev_state], dim=1)
        state = prev_state + self.gate(cat) * self.update(cat)
        regime_prob = F.softmax(self.regime_head(state), dim=1)
        return state, regime_prob


class ProgressiveSpatialLayer(nn.Module):
    """Pre-LN + LayerScale dual-residual layer combining PSA-RoPE and ConvGLU."""

    def __init__(
        self,
        dim: int,
        mixer: ProgressiveSemanticRoPEAttention,
        ffn_ratio: float = 0.75,
        ls_init: float = 0.5,
    ):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.mixer = mixer
        self.ls1 = nn.Parameter(torch.full((1, dim, 1, 1), ls_init))

        self.norm2 = LayerNorm2d(dim)
        self.ffn = ConvGLU(dim=dim, exp_ratio=ffn_ratio)
        self.ls2 = nn.Parameter(torch.full((1, dim, 1, 1), ls_init))

    def forward(
        self,
        x: torch.Tensor,
        sem_state: torch.Tensor,
        sem_unit: torch.Tensor,
        regime_prob: torch.Tensor,
        prev_qk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mix_out, curr_qk = self.mixer(self.norm1(x), sem_state, sem_unit, regime_prob, prev_qk=prev_qk)
        x = x + self.ls1 * mix_out
        x = x + self.ls2 * self.ffn(self.norm2(x))
        return x, curr_qk


class DDSFStage(nn.Module):
    """Unified Progressive Dual-Domain Semantic Filtering Stage.

    Each stage consists of:
      - 1 x D-PDSE recurrent semantic estimator + unit-norm key projector
      - 2 x paired PSA-RoPE layers (4 spatial attention layers per stage):
          Even stages: (32, 32) unshifted pair + (32, 32) shifted (16, 16) pair
          Odd  stages: (16, 64) H-strip pair + (64, 16) V-strip pair with alternating shift
      - 1 x LW-PGWF shifted 32x32 local Polar-Gaussian spectral filter
      - 1 x ChannelCalibrationTail + stage residual skip
    """

    def __init__(
        self,
        stage_idx: int,
        dim: int = 64,
        sem_dim: int = 16,
        freq_dim: int = 32,
        num_heads: int = 4,
        ffn_ratio: float = 0.75,
        spec_patch: int = 32,
        num_radial: int = 6,
        num_angles: int = 4,
        ls_init: float = 0.5,
        strip_k: int = 11,
    ):
        super().__init__()
        self.pdse = DecoupledProgressiveSemanticEstimator(dim, sem_dim, num_regimes=4)
        self.sem_unit_proj = nn.Conv2d(sem_dim, sem_dim, 1, 1, 0)

        if stage_idx % 2 == 0:
            pair_specs = [
                ((32, 32), (0, 0)),
                ((32, 32), (16, 16)),
            ]
        else:
            strip_shift = ((stage_idx // 2) % 2 == 1)
            pair_specs = [
                ((16, 64), (8, 32) if strip_shift else (0, 0)),
                ((64, 16), (32, 8) if strip_shift else (0, 0)),
            ]

        layers: List[ProgressiveSpatialLayer] = []
        for (wh, ww), (sh, sw) in pair_specs:
            m0 = ProgressiveSemanticRoPEAttention(
                dim=dim,
                sem_dim=sem_dim,
                num_heads=num_heads,
                window_size=(wh, ww),
                shift_size=(sh, sw),
                adaptive_shift=True,
                inherit_prev=False,
                strip_k=strip_k,
            )
            layers.append(ProgressiveSpatialLayer(dim=dim, mixer=m0, ffn_ratio=ffn_ratio, ls_init=ls_init))

            m1 = ProgressiveSemanticRoPEAttention(
                dim=dim,
                sem_dim=sem_dim,
                num_heads=num_heads,
                window_size=(wh, ww),
                shift_size=(sh, sw),
                adaptive_shift=True,
                inherit_prev=True,
                strip_k=strip_k,
            )
            layers.append(ProgressiveSpatialLayer(dim=dim, mixer=m1, ffn_ratio=ffn_ratio, ls_init=ls_init))

        self.attn_layers = nn.ModuleList(layers)

        self.spec_norm = LayerNorm2d(dim)
        spec_shift = (spec_patch // 2) if (stage_idx % 2 == 1) else 0
        self.pgwf = LocalPolarGaussianWienerFilter(
            dim=dim,
            sem_dim=sem_dim,
            freq_dim=freq_dim,
            patch_size=spec_patch,
            shift_size=spec_shift,
            num_radial=num_radial,
            num_angles=num_angles,
        )
        self.spec_ls = nn.Parameter(torch.full((1, dim, 1, 1), ls_init))
        self.stage_tail = ChannelCalibrationTail(dim=dim, se_reduction=4)

    def forward(
        self,
        x: torch.Tensor,
        sem_state: torch.Tensor,
        gamma_spec: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = x
        sem_state, regime_prob = self.pdse(x, sem_state)
        sem_unit = F.normalize(self.sem_unit_proj(sem_state), dim=1, eps=1e-6)

        for i in range(0, len(self.attn_layers), 2):
            x, qk_prev = self.attn_layers[i](x, sem_state, sem_unit, regime_prob, prev_qk=None)
            x, _ = self.attn_layers[i + 1](x, sem_state, sem_unit, regime_prob, prev_qk=qk_prev)

        spec_res = self.pgwf(self.spec_norm(x), sem_state, regime_prob)
        spec_scale = self.spec_ls if gamma_spec == 1.0 else (self.spec_ls * gamma_spec)
        x = x + spec_scale * spec_res

        return self.stage_tail(x) + skip, sem_state


class DDSF(nn.Module):
    """DDSF: Dual-Domain Semantic Filtering Network for Lightweight Image Super-Resolution.

    Architecture summary (~917K-938K parameters for x2/x3/x4):
      - 6 dual-domain stages (24 PSA-RoPE spatial layers + 6 shifted 32x32 LW-PGWF layers)
      - Gradient-decoupled online semantic estimator (D-PDSE) with zero external VFM at inference
      - Exact O(N)-memory paired attention score reuse and semantic affinity via Q/K concatenation
      - Training-free inference-time sharpness modulation via `gamma_spec`
    """

    def __init__(
        self,
        upscale: int = 2,
        in_chans: int = 3,
        dim: int = 64,
        sem_dim: int = 16,
        freq_dim: int = 32,
        num_stages: int = 6,
        num_heads: int = 4,
        ffn_ratio: float = 0.75,
        spec_patch: int = 32,
        num_radial: int = 6,
        num_angles: int = 4,
        ls_init: float = 0.5,
        strip_k: int = 11,
        upsample_interp: str = "bicubic",
    ):
        super().__init__()
        self.upscale = int(upscale)
        self.upsample_interp = upsample_interp
        self.dim = dim
        self.sem_dim = sem_dim
        self.num_stages = num_stages

        rgb_mean = torch.tensor([0.4488, 0.4371, 0.4040], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("rgb_mean", rgb_mean, persistent=False)

        self.shallow = nn.Conv2d(in_chans, dim, 3, 1, 1)
        self.sem_stem = nn.Sequential(
            nn.Conv2d(in_chans, sem_dim, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(sem_dim, sem_dim, 3, 1, 1, groups=sem_dim),
            nn.Conv2d(sem_dim, sem_dim, 1, 1, 0),
            nn.GELU(),
        )

        self.stages = nn.ModuleList([
            DDSFStage(
                stage_idx=i,
                dim=dim,
                sem_dim=sem_dim,
                freq_dim=freq_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio,
                spec_patch=spec_patch,
                num_radial=num_radial,
                num_angles=num_angles,
                ls_init=ls_init,
                strip_k=strip_k,
            )
            for i in range(num_stages)
        ])

        self.norm_trunk = LayerNorm2d(dim)
        self.trunk_tail = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.Conv2d(dim, dim, 1, 1, 0),
        )
        self.to_img = nn.Conv2d(dim, in_chans * (self.upscale ** 2), 3, 1, 1)

    def clear_runtime_caches(self) -> None:
        for m in self.modules():
            if hasattr(m, "_cache") and isinstance(m._cache, dict):
                m._cache.clear()

    def forward(self, x: torch.Tensor, gamma_spec: float = 1.0) -> torch.Tensor:
        mean = self.rgb_mean.to(device=x.device, dtype=x.dtype)
        x_norm = x - mean

        feat = self.shallow(x_norm)
        skip = feat
        sem_state = self.sem_stem(x_norm)

        for stage in self.stages:
            feat, sem_state = stage(feat, sem_state, gamma_spec=gamma_spec)

        feat = self.trunk_tail(self.norm_trunk(feat)) + skip
        res = F.pixel_shuffle(self.to_img(feat), self.upscale)
        base = F.interpolate(x_norm, scale_factor=self.upscale, mode=self.upsample_interp, align_corners=False)
        return res + base + mean


def build_ddsf(cfg: dict) -> DDSF:
    return DDSF(
        upscale=int(cfg.get("upscale", 2)),
        in_chans=int(cfg.get("in_chans", 3)),
        dim=int(cfg.get("dim", 64)),
        sem_dim=int(cfg.get("sem_dim", 16)),
        freq_dim=int(cfg.get("freq_dim", 32)),
        num_stages=int(cfg.get("num_stages", 6)),
        num_heads=int(cfg.get("num_heads", 4)),
        ffn_ratio=float(cfg.get("ffn_ratio", 0.75)),
        spec_patch=int(cfg.get("spec_patch", 32)),
        num_radial=int(cfg.get("num_radial", 6)),
        num_angles=int(cfg.get("num_angles", 4)),
        ls_init=float(cfg.get("ls_init", 0.5)),
        strip_k=int(cfg.get("strip_k", 11)),
        upsample_interp=str(cfg.get("upsample_interp", "bicubic")),
    )
