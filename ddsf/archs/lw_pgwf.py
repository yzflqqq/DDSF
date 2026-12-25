from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope2d import _safe_pad_2d


class LocalPolarGaussianWienerFilter(nn.Module):
    """Local-Windowed Semantic Polar-Gaussian Spectral Wiener Filter (LW-PGWF).

    Operates over fixed-size local spectral tiles (P x P, e.g., 32 x 32) with alternating
    half-tile shift across stages to preserve a resolution-invariant frequency grid and
    apply spatially varying orientation-selective spectral modulation.
    """

    def __init__(
        self,
        dim: int = 64,
        sem_dim: int = 16,
        freq_dim: int = 32,
        patch_size: int = 32,
        shift_size: int = 0,
        num_radial: int = 6,
        num_angles: int = 4,
        kappa: float = 2.0,
        gain_scale: float = 0.5,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = min(freq_dim, dim)
        self.patch_size = int(patch_size)
        self.shift_size = int(shift_size)
        self.num_radial = num_radial
        self.num_angles = num_angles
        self.num_bases = 1 + num_radial * num_angles
        self.kappa = kappa
        self.gain_scale = gain_scale

        basis_bank = self._build_polar_bases(self.patch_size, num_radial, num_angles, kappa)
        self.register_buffer("basis_bank", basis_bank, persistent=False)  # [K, P, P//2 + 1]

        self.num_groups = 4
        if self.freq_dim % self.num_groups != 0:
            raise ValueError(f"freq_dim ({self.freq_dim}) must be divisible by num_groups ({self.num_groups})")

        cond_in = sem_dim + 4 + 1
        hidden = max(48, dim)
        self.coeff_mlp = nn.Sequential(
            nn.Conv2d(cond_in, hidden, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(hidden, self.num_groups * self.num_bases, 1, 1, 0),
        )
        nn.init.zeros_(self.coeff_mlp[-1].weight)
        nn.init.zeros_(self.coeff_mlp[-1].bias)

        self.in_proj = nn.Conv2d(dim, self.freq_dim, 1, 1, 0)
        self.out_proj = nn.Conv2d(self.freq_dim, dim, 1, 1, 0)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(4 + sem_dim, dim, 1, 1, 0),
            nn.Sigmoid(),
        )

    @staticmethod
    def _build_polar_bases(p: int, num_radial: int, num_angles: int, kappa: float) -> torch.Tensor:
        fy = torch.fft.fftfreq(p, dtype=torch.float32) * 2.0
        fx = torch.fft.rfftfreq(p, dtype=torch.float32) * 2.0
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rho = torch.sqrt(xx * xx + yy * yy).clamp(0.0, 1.4142) / 1.4142
        theta = torch.atan2(yy, xx)

        mus = torch.linspace(0.14, 0.90, num_radial, dtype=torch.float32)
        sig = 0.16
        angles = torch.linspace(0.0, math.pi * (1.0 - 1.0 / num_angles), num_angles, dtype=torch.float32)

        bases = [torch.exp(-0.5 * (rho / 0.15) ** 2)]
        for mu in mus:
            radial = torch.exp(-0.5 * ((rho - mu) / sig) ** 2)
            for th0 in angles:
                angular = torch.exp(kappa * (torch.cos(2.0 * (theta - th0)) - 1.0))
                bases.append(radial * angular)
        return torch.stack(bases, dim=0)  # [K, P, P//2 + 1]

    def forward(
        self,
        x: torch.Tensor,
        sem_state: torch.Tensor,
        regime_prob: torch.Tensor,
        lambda_ctrl: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        p = self.patch_size
        sh = self.shift_size

        pad_t = sh
        pad_l = sh
        pad_b = (p - ((h + pad_t) % p)) % p
        pad_r = (p - ((w + pad_l) % p)) % p

        xf = self.in_proj(x)
        if pad_l or pad_r or pad_t or pad_b:
            xf_p = _safe_pad_2d(xf, pad_l, pad_r, pad_t, pad_b)
            sem_p = _safe_pad_2d(sem_state, pad_l, pad_r, pad_t, pad_b)
            reg_p = _safe_pad_2d(regime_prob, pad_l, pad_r, pad_t, pad_b)
        else:
            xf_p, sem_p, reg_p = xf, sem_state, regime_prob

        _, _, hp, wp = xf_p.shape
        nh, nw = hp // p, wp // p

        s_tile = F.avg_pool2d(sem_p, kernel_size=p, stride=p)
        r_tile = F.avg_pool2d(reg_p, kernel_size=p, stride=p)
        if isinstance(lambda_ctrl, torch.Tensor):
            lam = lambda_ctrl.to(device=x.device, dtype=x.dtype).view(b, 1, 1, 1).expand(b, 1, nh, nw)
        else:
            lam = x.new_full((b, 1, nh, nw), float(lambda_ctrl))

        cond = torch.cat([s_tile, r_tile, lam], dim=1)
        coeffs = (
            self.coeff_mlp(cond)
            .view(b, self.num_groups, self.num_bases, nh, nw)
            .permute(0, 3, 4, 1, 2)
            .reshape(b * nh * nw, self.num_groups, self.num_bases)
        )

        tiles = (
            xf_p.view(b, self.freq_dim, nh, p, nw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b * nh * nw, self.freq_dim, p, p)
        )

        c_per_g = self.freq_dim // self.num_groups
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            basis = self.basis_bank.to(device=x.device, dtype=torch.float32)
            raw_gain = torch.einsum("ngk,kuv->nguv", coeffs.float(), basis)
            polar_gain = 1.0 + self.gain_scale * torch.tanh(raw_gain)
            polar_gain = polar_gain.repeat_interleave(c_per_g, dim=1)

            fft_tiles = torch.fft.rfft2(tiles.float(), norm="ortho")
            fft_mod = fft_tiles * polar_gain
            out_tiles = torch.fft.irfft2(fft_mod, s=(p, p), norm="ortho")

        out = (
            out_tiles.view(b, nh, nw, self.freq_dim, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(b, self.freq_dim, hp, wp)
        )
        if pad_l or pad_r or pad_t or pad_b:
            out = out[:, :, pad_t : pad_t + h, pad_l : pad_l + w]

        out = self.out_proj(out.to(dtype=x.dtype))
        gate = self.spatial_gate(torch.cat([regime_prob, sem_state], dim=1))
        return gate * out
