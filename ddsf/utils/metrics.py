from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def rgb2y_matlab(img_rgb: np.ndarray) -> np.ndarray:
    """Exact MATLAB / BasicSR Y-channel conversion for RGB image in [0, 255] float64."""
    img = img_rgb.astype(np.float64) / 255.0
    return img[:, :, 0] * 65.481 + img[:, :, 1] * 128.553 + img[:, :, 2] * 24.966 + 16.0


def _ssim_2d(img1: np.ndarray, img2: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


def calc_psnr_ssim_y(pred_rgb_u8: np.ndarray, gt_rgb_u8: np.ndarray, crop_border: int) -> Tuple[float, float]:
    """Compute standard bicubic SR Y-channel PSNR and SSIM after border cropping.

    Args:
        pred_rgb_u8: Predicted RGB uint8 image [H, W, 3] in [0, 255].
        gt_rgb_u8: Ground-truth RGB uint8 image [H, W, 3] in [0, 255].
        crop_border: Pixels to crop from each border (equal to upscale factor).
    """
    h = min(pred_rgb_u8.shape[0], gt_rgb_u8.shape[0])
    w = min(pred_rgb_u8.shape[1], gt_rgb_u8.shape[1])
    pred = pred_rgb_u8[:h, :w, :]
    gt = gt_rgb_u8[:h, :w, :]

    y1 = rgb2y_matlab(pred)
    y2 = rgb2y_matlab(gt)

    if crop_border > 0:
        y1 = y1[crop_border:-crop_border, crop_border:-crop_border]
        y2 = y2[crop_border:-crop_border, crop_border:-crop_border]

    mse = float(np.mean((y1 - y2) ** 2))
    psnr = float("inf") if mse == 0 else float(20.0 * np.log10(255.0 / np.sqrt(mse)))
    ssim = _ssim_2d(y1, y2)
    return psnr, ssim
