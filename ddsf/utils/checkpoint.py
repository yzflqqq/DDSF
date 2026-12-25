from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import yaml

from ddsf.archs import DDSF, build_ddsf

_AUX_ONLY_KEYS = {"sem_align_head.weight", "sem_align_head.bias"}


def _extract_state_dict(ckpt: dict, use_raw: bool = False) -> Dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint object type: {type(ckpt)}")
    if use_raw:
        for key in ("model", "params", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    for key in ("params_ema", "ema_model", "model", "params", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    return ckpt


def load_ddsf_model(
    ckpt_path: str,
    config_path: Optional[str] = None,
    scale: int = 0,
    use_raw: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[DDSF, int]:
    """Instantiate DDSF and load pretrained inference weights cleanly."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg: Dict[str, object] = {}

    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = yaml.safe_load(f) or {}
        model_cfg.update(raw_cfg.get("model", raw_cfg))
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        model_cfg.update(ckpt["config"].get("model", {}))

    if scale > 0:
        model_cfg["upscale"] = int(scale)

    sd = dict(_extract_state_dict(ckpt, use_raw=use_raw))
    for k in list(sd.keys()):
        if k in _AUX_ONLY_KEYS:
            del sd[k]

    if "upscale" not in model_cfg and "to_img.weight" in sd:
        out_ch = int(sd["to_img.weight"].shape[0])
        in_ch = int(model_cfg.get("in_chans", 3))
        inferred = int(round((out_ch / in_ch) ** 0.5))
        if in_ch * inferred * inferred == out_ch:
            model_cfg["upscale"] = inferred

    upscale = int(model_cfg.get("upscale", 2))
    model_cfg["upscale"] = upscale

    model = build_ddsf(model_cfg)
    model.load_state_dict(sd, strict=True)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, upscale
