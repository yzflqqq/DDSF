from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path) -> List[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class SRBenchmarkDataset(Dataset):
    """Standard SR benchmark evaluation dataset (Set5, Set14, B100, Urban100, Manga109)."""

    def __init__(self, hr_dir: str, lr_dir: str, scale: int = 2):
        super().__init__()
        self.scale = int(scale)
        hr_files = _list_images(Path(hr_dir))
        lr_files = _list_images(Path(lr_dir))
        lr_map = {p.name: p for p in lr_files}
        lr_stem_map = {p.stem: p for p in lr_files}

        self.pairs: List[Tuple[Path, Path, str]] = []
        for hr_p in hr_files:
            lr_p = lr_map.get(hr_p.name)
            if lr_p is None:
                lr_p = lr_stem_map.get(f"{hr_p.stem}x{self.scale}")
            if lr_p is not None:
                self.pairs.append((lr_p, hr_p, hr_p.stem))

        if not self.pairs:
            raise RuntimeError(f"No matched benchmark images found in HR={hr_dir}, LR={lr_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        lr_p, hr_p, name = self.pairs[idx]
        lr = _read_rgb(lr_p)
        hr = _read_rgb(hr_p)
        lr_t = torch.from_numpy(np.ascontiguousarray(lr)).permute(2, 0, 1).float().div_(255.0)
        return {"lq": lr_t, "gt_rgb_u8": hr, "name": name}
