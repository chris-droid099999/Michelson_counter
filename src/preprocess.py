#!/usr/bin/env python3
"""
Shared preprocessing and Stage 1 v0 heuristic spot tracker for Michelson
interferometer fringe counting.

Both real video ROIs and MichelsonSim-Phone synthetic batches pass through
mathematically matched normalization so Zero-Shot Sim-Only transfer is clean.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def extract_laser_channel(bgr: np.ndarray, mode: str = "green") -> np.ndarray:
    """
    Extract dominant laser intensity map as float32 in [0, 255].
    mode: "green" | "red" | "gray" | "auto"
    """
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    if mode == "green":
        return np.maximum(0.0, g - 0.5 * (r + b))
    if mode == "red":
        return np.maximum(0.0, r - 0.5 * (g + b))
    if mode == "gray":
        return 0.114 * b + 0.587 * g + 0.299 * r
    if mode == "auto":
        g_ex = np.maximum(0.0, g - 0.5 * (r + b))
        r_ex = np.maximum(0.0, r - 0.5 * (g + b))
        g_p = float(np.percentile(g_ex, 99.5))
        r_p = float(np.percentile(r_ex, 99.5))
        if max(g_p, r_p) < 12.0:
            return 0.114 * b + 0.587 * g + 0.299 * r
        return g_ex if g_p >= r_p else r_ex
    raise ValueError(f"Unsupported channel mode: {mode}")


def normalize_roi_np(
    roi_f32: np.ndarray,
    bg_sigma: float = 24.0,
    bg_blend: float = 0.35,
    min_contrast: float = 3.0,
) -> np.ndarray:
    """
    Gentle local low-frequency subtraction + robust [2%, 98%] percentile scaling.
    Returns float32 in [0, 1]. Flat/blackout frames stay near zero to preserve washout cue.
    """
    roi = roi_f32.astype(np.float32)
    p2, p98 = float(np.percentile(roi, 2.0)), float(np.percentile(roi, 98.0))
    if p98 - p2 < min_contrast:
        return np.zeros_like(roi, dtype=np.float32)

    bg = cv2.GaussianBlur(roi, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    hp = roi - bg_blend * bg
    q2, q98 = float(np.percentile(hp, 2.0)), float(np.percentile(hp, 98.0))
    span = q98 - q2
    if span < 1e-4:
        return np.zeros_like(roi, dtype=np.float32)
    return np.clip((hp - q2) / span, 0.0, 1.0).astype(np.float32)


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = int(max(3, round(sigma * 2.0)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def normalize_roi_torch(
    x: torch.Tensor,
    bg_sigma: float = 24.0,
    bg_blend: float = 0.35,
    min_contrast: float = 0.015,
) -> torch.Tensor:
    """
    Vectorized PyTorch equivalent of normalize_roi_np for [B, T, H, W] tensors in [0, 1].
    Uses average-pool approximation at 4x downsample for fast GPU low-frequency estimation.
    """
    orig_dtype = x.dtype
    xf = x.float()
    b, t, h, w = xf.shape
    flat = xf.view(b * t, 1, h, w)

    # Low-frequency background estimate (downsample -> Gaussian blur -> upsample)
    ds = F.avg_pool2d(flat, kernel_size=4, stride=4)
    k1d = _gaussian_kernel_1d(max(1.5, bg_sigma / 4.0), xf.device, torch.float32)
    pad = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    ds_b = F.conv2d(F.pad(ds, (pad, pad, 0, 0), mode="replicate"), kh)
    ds_b = F.conv2d(F.pad(ds_b, (0, 0, pad, pad), mode="replicate"), kv)
    bg = F.interpolate(ds_b, size=(h, w), mode="bilinear", align_corners=False)

    # Check raw contrast to preserve blackout/flat washout (stride-4 subsample for 4x GPU quantile speed!)
    raw_flat = flat.view(b * t, -1)[:, ::4]
    raw_p2 = torch.quantile(raw_flat, 0.02, dim=1, keepdim=True)
    raw_p98 = torch.quantile(raw_flat, 0.98, dim=1, keepdim=True)
    has_contrast = ((raw_p98 - raw_p2) >= min_contrast).float().view(b * t, 1, 1, 1)

    hp = flat - bg_blend * bg
    hp_flat = hp.view(b * t, -1)[:, ::4]
    q2 = torch.quantile(hp_flat, 0.02, dim=1, keepdim=True).view(b * t, 1, 1, 1)
    q98 = torch.quantile(hp_flat, 0.98, dim=1, keepdim=True).view(b * t, 1, 1, 1)
    span = (q98 - q2).clamp_min(1e-4)
    out = ((hp - q2) / span).clamp(0.0, 1.0) * has_contrast
    return out.view(b, t, h, w).to(orig_dtype)


class HeuristicSpotTracker:
    """
    Stage 1 v0 anti-ghost main interference spot tracker.
    Scores bright connected components by sqrt(area) * (mean_gradient + 0.25 * mean_val)
    so fringed interference spots beat smooth unfringed ghost disks.
    """

    def __init__(self, ema_alpha: float = 0.22, lost_gmax_thr: float = 15.0):
        self.ema_alpha = ema_alpha
        self.lost_gmax_thr = lost_gmax_thr
        self.reset()

    def reset(self) -> None:
        self.smooth_cx: Optional[float] = None
        self.smooth_cy: Optional[float] = None
        self.smooth_half: Optional[float] = None
        self.last_valid_c: Optional[Tuple[float, float]] = None
        self.lost_streak: int = 0

    def _detect(self, g_ex: np.ndarray) -> Tuple[Optional[Tuple[float, float, float, float]], float]:
        h, w = g_ex.shape
        g_max = float(np.percentile(g_ex, 99.5))
        if g_max < self.lost_gmax_thr:
            return None, g_max

        thr = max(12.0, g_max * 0.32)
        mask = (g_ex > thr).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 1:
            return None, g_max

        gx = cv2.Sobel(g_ex, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_ex, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

        min_area = max(150, int(w * h * 0.004))
        best_score = -1.0
        best_box = None
        diag = float(np.hypot(w, h))

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

            comp_mask = labels[y:y + bh, x:x + bw] == lbl
            mean_grad = float(grad[y:y + bh, x:x + bw][comp_mask].mean())
            mean_val = float(g_ex[y:y + bh, x:x + bw][comp_mask].mean()) + 1e-3

            score = float(np.sqrt(area)) * (mean_grad + 0.25 * mean_val)
            if self.last_valid_c is not None:
                dist = float(np.hypot(cx - self.last_valid_c[0], cy - self.last_valid_c[1]))
                prox = max(0.35, 1.0 - 0.65 * min(1.0, dist / (0.35 * diag)))
                score *= prox

            if score > best_score:
                best_score = score
                best_box = (cx, cy, float(bw), float(bh))

        return best_box, g_max

    def update(self, g_ex: np.ndarray) -> Tuple[float, float, int, bool, float]:
        """
        Update tracker with single-frame extracted laser intensity map.
        Returns (cx, cy, crop_half, is_lost, g_max).
        """
        h, w = g_ex.shape
        box, g_max = self._detect(g_ex)
        is_lost = False

        if box is not None:
            cx, cy, bw, bh = box
            half = float(np.clip(max(bw, bh) * 0.65, 64.0, max(w, h) * 0.5))
            if self.smooth_cx is None:
                self.smooth_cx, self.smooth_cy, self.smooth_half = cx, cy, half
                self.last_valid_c = (cx, cy)
                self.lost_streak = 0
            else:
                jump = float(np.hypot(cx - self.smooth_cx, cy - self.smooth_cy))
                if jump > 0.35 * min(w, h) and self.lost_streak < 5:
                    # Likely transient AE bloom / whip-pan jump
                    is_lost = True
                    self.lost_streak += 1
                else:
                    a = self.ema_alpha if jump <= 0.35 * min(w, h) else 0.7
                    self.smooth_cx = (1.0 - a) * self.smooth_cx + a * cx
                    self.smooth_cy = (1.0 - a) * self.smooth_cy + a * cy
                    self.smooth_half = 0.92 * self.smooth_half + 0.08 * half
                    self.last_valid_c = (self.smooth_cx, self.smooth_cy)
                    self.lost_streak = 0
        else:
            is_lost = True
            self.lost_streak += 1
            if self.smooth_cx is None:
                self.smooth_cx, self.smooth_cy = w * 0.5, h * 0.5
                self.smooth_half = min(w, h) * 0.35

        return float(self.smooth_cx), float(self.smooth_cy), int(round(self.smooth_half)), is_lost, g_max


def crop_square_roi(img: np.ndarray, cx: float, cy: float, half: int, out_size: int = 192) -> np.ndarray:
    """Crop square ROI centered at (cx, cy) with zero-padding and resize to out_size."""
    h, w = img.shape[:2]
    icx, icy = int(round(cx)), int(round(cy))
    x0, x1 = icx - half, icx + half
    y0, y1 = icy - half, icy + half
    px0, py0 = max(0, -x0), max(0, -y0)
    px1, py1 = max(0, x1 - w), max(0, y1 - h)
    sx0, sx1 = max(0, x0), min(w, x1)
    sy0, sy1 = max(0, y0), min(h, y1)
    roi = img[sy0:sy1, sx0:sx1]
    if px0 or py0 or px1 or py1:
        val = (0, 0, 0) if img.ndim == 3 else 0
        roi = cv2.copyMakeBorder(roi, py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=val)
    if roi.size == 0:
        shape = (out_size, out_size, img.shape[2]) if img.ndim == 3 else (out_size, out_size)
        return np.zeros(shape, dtype=img.dtype)
    return cv2.resize(roi, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
