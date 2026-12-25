from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope2d import PixelStepRoPE2D, _safe_pad_2d


class ProgressiveSemanticRoPEAttention(nn.Module):
    """Progressive Semantic-Augmented 2D-RoPE Window Attention (PSA-RoPE).

    Unifies semantic affinity guidance and paired cross-layer attention score reuse inside
    standard scaled dot-product attention via exact Q/K concatenation:
      - Score^(l) = (Q_l K_l^T) / sqrt(d)
                    + beta_{l,h} * (Q_{l-1} K_{l-1}^T) / sqrt(d)
                    + alpha_{l,h} * CosSim(S_i, S_j)
      - Multi-geometry 1024-token windows: (32, 32) square, (16, 64) H-strip, and (64, 16) V-strip
        with adaptive half-window reflect-padded shift.
      - Parallel regime-routed signed anisotropic high-pass branch on V.
    """

    def __init__(
        self,
        dim: int = 64,
        sem_dim: int = 16,
        num_heads: int = 4,
        window_size: Tuple[int, int] = (32, 32),
        shift_size: Tuple[int, int] = (0, 0),
        rope_theta: float = 100.0,
        adaptive_shift: bool = True,
        inherit_prev: bool = False,
        strip_k: int = 11,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.sem_dim = sem_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for 2D RoPE")

        self.wh, self.ww = int(window_size[0]), int(window_size[1])
        self.sh, self.sw = int(shift_size[0]), int(shift_size[1])
        self.adaptive_shift = bool(adaptive_shift)
        self.inherit_prev = bool(inherit_prev)
        self.qk_scale = self.head_dim ** -0.5

        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3)

        # Per-head semantic affinity weight alpha_h = softplus(logit) > 0
        self.sem_alpha_logit = nn.Parameter(torch.full((1, num_heads, 1, 1), -2.0))

        # Per-head cross-layer progressive inheritance weight beta_h = softplus(logit) > 0
        if self.inherit_prev:
            self.prog_beta_logit = nn.Parameter(torch.zeros(1, num_heads, 1, 1))
        else:
            self.register_parameter("prog_beta_logit", None)

        self.rope_2d = PixelStepRoPE2D(self.head_dim, theta=rope_theta)

        # Parallel regime-routed signed anisotropic high-pass branch on half of V
        half = dim // 2
        self.half = half
        pad_s = strip_k // 2
        self.hp_tex = nn.Conv2d(half, half, 3, 1, 1, groups=half)
        self.hp_dir_h = nn.Conv2d(half, half, (1, strip_k), 1, (0, pad_s), groups=half)
        self.hp_dir_v = nn.Conv2d(half, half, (strip_k, 1), 1, (pad_s, 0), groups=half)
        self.hp_per = nn.Conv2d(half, half, 3, 1, 2, dilation=2, groups=half)
        self.hp_loc = nn.Conv2d(dim - half, dim - half, 3, 1, 1, groups=dim - half)

        # Semantic output gate
        self.sem_gate = nn.Conv2d(sem_dim, dim, 1, 1, 0)
        nn.init.zeros_(self.sem_gate.weight)
        nn.init.zeros_(self.sem_gate.bias)

        self.out_proj = nn.Conv2d(dim, dim, 1, 1, 0)

    def _psa_rope_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sem_unit: torch.Tensor,
        prev_qk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b, c, h, w = q.shape
        wh, ww = self.wh, self.ww
        if self.adaptive_shift:
            sh = self.sh if h > wh else 0
            sw = self.sw if w > ww else 0
        else:
            sh, sw = self.sh, self.sw

        pad_t = sh
        pad_l = sw
        pad_b = (wh - ((h + pad_t) % wh)) % wh
        pad_r = (ww - ((w + pad_l) % ww)) % ww

        if pad_l or pad_r or pad_t or pad_b:
            q = _safe_pad_2d(q, pad_l, pad_r, pad_t, pad_b)
            k = _safe_pad_2d(k, pad_l, pad_r, pad_t, pad_b)
            v = _safe_pad_2d(v, pad_l, pad_r, pad_t, pad_b)
            s = _safe_pad_2d(sem_unit, pad_l, pad_r, pad_t, pad_b)
        else:
            s = sem_unit

        _, _, hp, wp = q.shape
        nh = hp // wh
        nw = wp // ww
        bn = b * nh * nw
        n_tok = wh * ww

        q_w = (
            q.view(b, self.num_heads, self.head_dim, nh, wh, nw, ww)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(bn, self.num_heads, wh, ww, self.head_dim)
        )
        k_w = (
            k.view(b, self.num_heads, self.head_dim, nh, wh, nw, ww)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(bn, self.num_heads, wh, ww, self.head_dim)
        )
        v_w = (
            v.view(b, self.num_heads, self.head_dim, nh, wh, nw, ww)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(bn, self.num_heads, n_tok, self.head_dim)
        )
        s_w = (
            s.view(b, 1, self.sem_dim, nh, wh, nw, ww)
            .permute(0, 3, 5, 1, 4, 6, 2)
            .reshape(bn, 1, n_tok, self.sem_dim)
        )

        q_w = self.rope_2d(q_w).reshape(bn, self.num_heads, n_tok, self.head_dim)
        k_w = self.rope_2d(k_w).reshape(bn, self.num_heads, n_tok, self.head_dim)
        q_scaled = q_w * self.qk_scale

        q_parts = [q_scaled]
        k_parts = [k_w]
        extra_d = 0
        if self.inherit_prev and prev_qk is not None:
            q_prev, k_prev = prev_qk
            sqrt_beta = torch.sqrt(F.softplus(self.prog_beta_logit)).to(dtype=q_w.dtype)
            q_parts.append(q_prev * sqrt_beta)
            k_parts.append(k_prev * sqrt_beta)
            extra_d += self.head_dim

        sqrt_alpha = torch.sqrt(F.softplus(self.sem_alpha_logit)).to(dtype=q_w.dtype)
        s_aug = (s_w.to(dtype=q_w.dtype) * sqrt_alpha).expand(-1, self.num_heads, -1, -1)
        q_parts.append(s_aug)
        k_parts.append(s_aug)
        extra_d += self.sem_dim

        q_aug = torch.cat(q_parts, dim=-1)
        k_aug = torch.cat(k_parts, dim=-1)
        v_pad = F.pad(v_w, (0, extra_d))
        out = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, scale=1.0)[..., : self.head_dim]

        out = (
            out.view(b, nh, nw, self.num_heads, wh, ww, self.head_dim)
            .permute(0, 3, 6, 1, 4, 2, 5)
            .reshape(b, c, hp, wp)
        )
        if pad_l or pad_r or pad_t or pad_b:
            out = out[:, :, pad_t : pad_t + h, pad_l : pad_l + w]
        return out, (q_scaled, k_w)

    def forward(
        self,
        x: torch.Tensor,
        sem_state: torch.Tensor,
        sem_unit: torch.Tensor,
        regime_prob: torch.Tensor,
        prev_qk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        qkv = self.qkv_dw(self.to_qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        attn_out, curr_qk = self._psa_rope_attention(q, k, v, sem_unit, prev_qk=prev_qk)

        v_r, v_l = v.split([self.half, self.dim - self.half], dim=1)
        hp_r = (
            regime_prob[:, 0:1] * v_r
            + regime_prob[:, 1:2] * self.hp_tex(v_r)
            + regime_prob[:, 2:3] * (self.hp_dir_h(v_r) + self.hp_dir_v(v_r))
            + regime_prob[:, 3:4] * self.hp_per(v_r)
        )
        hp_out = torch.cat([hp_r, self.hp_loc(v_l)], dim=1)

        y = attn_out + hp_out
        y = y * (1.0 + 0.25 * torch.tanh(self.sem_gate(sem_state)))
        return self.out_proj(y), curr_qk
