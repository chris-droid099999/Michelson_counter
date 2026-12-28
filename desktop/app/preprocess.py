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


def extract_yellow_excess(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return np.maximum(0.0, 0.5 * (r + g) - b)


def extract_laser_channel(bgr: np.ndarray, mode: str = "green") -> np.ndarray:
    """
    Extract dominant laser intensity map as float32 in [0, 255].
    mode: "green" | "red" | "yellow" | "gray" | "auto"
    """
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    if mode == "green":
        return np.maximum(0.0, g - 0.5 * (r + b))
    if mode == "red":
        return np.maximum(0.0, r - 0.5 * (g + b))
    if mode == "yellow":
        return np.maximum(0.0, 0.5 * (r + g) - b)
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


def _excess_laser_map(bgr: np.ndarray, laser_mode: str = "auto") -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    if laser_mode == "green":
        return np.maximum(0.0, g - 0.5 * (r + b))
    r_ex = r - 0.5 * (g + b)
    g_ex = g - 0.5 * (r + b)
    y_ex = 0.5 * (r + g) - b
    return np.maximum(0.0, np.maximum(np.maximum(r_ex, g_ex), y_ex))


def detect_clip_laser_mode(sample_bgrs, requested_mode: str = "auto") -> Tuple[str, str]:
    """
    Determine (infer_channel, roi_laser_mode) for a video clip.

    - Green laser clips keep excess-green extraction ("green", "green") for 100%
      compatibility with the calibrated green-laser pipeline.
    - Red He-Ne / yellow Na / grayscale clips use monotonic grayscale luminance
      ("gray", "red_yellow") for model inference so saturated bright-red fringe
      cores never split into fake double-frequency valleys.
    """
    if requested_mode == "green":
        return "green", "green"
    if requested_mode in ("red", "gray"):
        return "gray", "red_yellow"

    g_vals, r_vals = [], []
    for fr in sample_bgrs:
        b = fr[:, :, 0].astype(np.float32)
        g = fr[:, :, 1].astype(np.float32)
        r = fr[:, :, 2].astype(np.float32)
        g_vals.append(float(np.percentile(np.maximum(0.0, g - 0.5 * (r + b)), 99.5)))
        r_vals.append(float(np.percentile(np.maximum(0.0, r - 0.5 * (g + b)), 99.5)))
    g_med = float(np.median(g_vals)) if g_vals else 0.0
    r_med = float(np.median(r_vals)) if r_vals else 0.0
    if g_med > max(12.0, r_med * 1.15):
        return "green", "green"
    return "gray", "red_yellow"


def locate_moving_ring_prior(
    sample_bgrs,
    roi_laser_mode: str = "auto",
    region_hint: Optional[Tuple[float, float, float, float]] = None,
) -> dict:
    """
    Locate active moving interference rings via clip-level laser_weight * temporal_oscillation
    and compare against frame-by-frame HeuristicSpotTracker to decide between handheld
    spot tracking and static-camera anchored moving-fringe ROI locking.
    """
    h, w = sample_bgrs[0].shape[:2]
    prev_g = None
    tdiff_acc = np.zeros((h, w), dtype=np.float32)
    laser_acc = np.zeros((h, w), dtype=np.float32)
    cnt_g = 0

    trk = HeuristicSpotTracker(ema_alpha=0.22, lost_gmax_thr=15.0)
    spot_pts = []
    spot_halves = []

    for fr in sample_bgrs:
        g = extract_laser_channel(fr, mode="gray")
        lex = _excess_laser_map(fr, laser_mode=roi_laser_mode)
        laser_acc += lex
        if prev_g is not None:
            tdiff_acc += np.abs(g - prev_g)
            cnt_g += 1
        prev_g = g

        scx, scy, shalf, is_lost, _ = trk.update(lex if roi_laser_mode == "green" else g)
        if not is_lost:
            spot_pts.append((scx, scy))
            spot_halves.append(shalf)

    tdiff = tdiff_acc / max(1, cnt_g)
    laser = laser_acc / max(1, len(sample_bgrs))
    l_p99 = float(np.percentile(laser, 99.5)) + 1e-3
    l_wt = np.clip((laser - 10.0) / max(10.0, l_p99 * 0.65), 0.0, 1.0)
    l_wt = cv2.GaussianBlur(l_wt, (0, 0), sigmaX=max(3.0, min(w, h) * 0.01))
    score = l_wt * tdiff

    valid_mask = np.ones((h, w), dtype=np.float32)
    if region_hint is not None:
        rx0 = int(round(max(0.0, min(1.0, region_hint[0])) * w))
        ry0 = int(round(max(0.0, min(1.0, region_hint[1])) * h))
        rx1 = int(round(max(0.0, min(1.0, region_hint[2])) * w))
        ry1 = int(round(max(0.0, min(1.0, region_hint[3])) * h))
        valid_mask[:, :] = 0.0
        valid_mask[ry0:ry1, rx0:rx1] = 1.0
    elif w > h:
        sub_y = int(round(h * 0.88))
        if float(score[:sub_y, :].sum()) > 0.35 * (float(score.sum()) + 1e-6):
            valid_mask[sub_y:, :] = 0.0

    score = score * valid_mask
    sigma = max(10.0, 0.03 * min(w, h))
    s_blur = cv2.GaussianBlur(score, (0, 0), sigmaX=sigma)
    osc_peak = float(s_blur.max())

    if spot_pts:
        pts_arr = np.array(spot_pts, dtype=np.float32)
        smx, smy = float(np.median(pts_arr[:, 0])), float(np.median(pts_arr[:, 1]))
        spot_drift_px = float(np.percentile(np.hypot(pts_arr[:, 0] - smx, pts_arr[:, 1] - smy), 90))
        spot_half_med = int(round(float(np.median(spot_halves))))
        spot_box = (smx, smy, spot_half_med)
    else:
        spot_box = (w * 0.5, h * 0.5, int(min(w, h) * 0.35))
        spot_drift_px = 0.0
        spot_half_med = spot_box[2]

    if osc_peak < 1e-4:
        osc_box = spot_box
    else:
        mask = (s_blur >= 0.35 * osc_peak).astype(np.uint8)
        n_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        best_sc = -1.0
        osc_box = spot_box
        for lbl in range(1, n_l):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 50:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_w = s_blur[labels == lbl]
            sc = float(comp_w.sum())
            if sc > best_sc:
                best_sc = sc
                ys, xs = np.where(labels == lbl)
                cx = float(np.average(xs, weights=comp_w))
                cy = float(np.average(ys, weights=comp_w))
                half = int(np.clip(max(bw, bh) * 0.65, 64, 0.45 * min(w, h)))
                osc_box = (cx, cy, half)

    dist = float(np.hypot(osc_box[0] - spot_box[0], osc_box[1] - spot_box[1]))
    min_dim = float(min(w, h))
    use_anchored = (
        osc_peak > 1.2
        and spot_drift_px < 0.08 * min_dim
        and (dist > 0.12 * min_dim or osc_box[2] < 0.85 * spot_half_med)
    )
    return {
        "osc_box": osc_box,
        "osc_peak": osc_peak,
        "spot_box": spot_box,
        "spot_drift_px": spot_drift_px,
        "use_anchored_roi": use_anchored,
    }


def detect_scene_route(
    sample_bgrs,
    prior: dict,
    requested_channel: str = "auto",
    use_anchored: bool = True,
) -> dict:
    """
    Zero-training automatic backend router selecting the optimal preprocessing route
    from lighting (dark vs bright room), laser color (green / red / yellow / mono),
    white-out clipping, and moving-fringe oscillation amplitude.

    Routes:
      1. green_excess          : green laser (dark & bright rooms) -> calibrated green pipeline
      2. bright_room_flatfield : open-lights red/yellow/mono moving spot -> gray / temporal_median * chroma_env
      3. bright_room_chroma    : open-lights red/yellow static/slow spot -> excess-color channel (strips white paper & black grid)
      4. dark_room_gray        : dark/medium-room red/yellow/mono (or --channel gray) -> monotonic luminance
    """
    src_h, src_w = sample_bgrs[0].shape[:2]
    idxs = np.linspace(0, len(sample_bgrs) - 1, min(40, len(sample_bgrs)), dtype=int)
    sub_bgrs = [sample_bgrs[int(i)] for i in idxs]

    g_vals, r_vals, y_vals = [], [], []
    for fr in sub_bgrs:
        b = fr[:, :, 0].astype(np.float32)
        g = fr[:, :, 1].astype(np.float32)
        r = fr[:, :, 2].astype(np.float32)
        g_vals.append(float(np.percentile(np.maximum(0.0, g - 0.5 * (r + b)), 99.5)))
        r_vals.append(float(np.percentile(np.maximum(0.0, r - 0.5 * (g + b)), 99.5)))
        y_vals.append(float(np.percentile(np.maximum(0.0, 0.5 * (r + g) - b), 99.5)))
    g_med = float(np.median(g_vals)) if g_vals else 0.0
    r_med = float(np.median(r_vals)) if r_vals else 0.0
    y_med = float(np.median(y_vals)) if y_vals else 0.0

    if requested_channel == "green" or (requested_channel == "auto" and g_med > max(12.0, r_med * 1.15)):
        laser_family = "green"
    elif requested_channel == "gray":
        laser_family = "mono"
    elif requested_channel == "auto" and y_med > max(20.0, r_med * 1.05) and g_med > 20.0:
        laser_family = "yellow"
    elif requested_channel == "red" or (requested_channel == "auto" and r_med >= 15.0):
        laser_family = "red"
    else:
        laser_family = "mono"

    # Profile lighting & reticle at the active interference screen (osc_box when detected)
    # so dark outer camera bezels on handheld/unanchored shots never skew bg_med downward.
    cx, cy, half = prior["osc_box"] if (use_anchored or prior.get("osc_peak", 0.0) > 1.2) else prior["spot_box"]
    arr = np.stack([crop_square_roi(fr, cx, cy, half, out_size=192) for fr in sub_bgrs], axis=0).astype(np.float32)
    B, G, R = arr[..., 0], arr[..., 1], arr[..., 2]
    gray = 0.114 * B + 0.587 * G + 0.299 * R
    bg_med = float(np.median(gray))
    chroma = arr.max(axis=-1) - arr.min(axis=-1)
    brt_neu = float(((gray >= 110.0) & (chroma <= 45.0)).mean())
    w_sat = float((arr.min(axis=-1) >= 235.0).mean())
    is_bright_room = (bg_med >= 125.0) and (brt_neu >= 0.25) and (w_sat < 0.08)

    if laser_family == "red":
        ch_ex = np.maximum(0.0, R - 0.5 * (G + B))
    elif laser_family == "yellow":
        ch_ex = np.maximum(0.0, 0.5 * (R + G) - B)
    else:
        ch_ex = gray

    g_med_img = np.median(gray, axis=0).astype(np.float32)
    c_med_img = np.median(ch_ex, axis=0).astype(np.float32)
    if laser_family in ("red", "yellow"):
        env_blur = cv2.GaussianBlur(c_med_img, (0, 0), sigmaX=12.0)
        env = np.clip(env_blur / max(10.0, float(np.percentile(env_blur, 95))), 0.0, 1.0).astype(np.float32)
    else:
        env = np.ones((192, 192), dtype=np.float32)

    in_spot = env > 0.30
    c_osc = np.percentile(ch_ex, 90, axis=0) - np.percentile(ch_ex, 10, axis=0)
    spot_osc = float(np.median(c_osc[in_spot])) if in_spot.any() else 0.0
    stable_cam = use_anchored or (prior["spot_drift_px"] < 0.12 * min(src_h, src_w))

    if laser_family == "green":
        route, infer_ch, use_ff, use_cr, force_anch, is_gray_gate = "green_excess", "green", False, False, False, False
    elif requested_channel != "gray" and is_bright_room and spot_osc >= 14.0 and stable_cam:
        route, infer_ch, use_ff, use_cr, force_anch, is_gray_gate = "bright_room_flatfield", "gray", True, False, True, True
    elif laser_family in ("red", "yellow") and requested_channel != "gray" and is_bright_room:
        route, infer_ch, use_ff, use_cr, force_anch, is_gray_gate = (
            "bright_room_chroma",
            "red" if laser_family == "red" else "yellow",
            False,
            True,
            False,
            True,
        )
    else:
        route, infer_ch, use_ff, use_cr, force_anch, is_gray_gate = "dark_room_gray", "gray", False, False, False, True

    return {
        "route": route,
        "laser_family": laser_family,
        "infer_ch": infer_ch,
        "is_gray_gate": is_gray_gate,
        "use_flatfield": use_ff,
        "use_chroma_roi": use_cr,
        "force_anchored": force_anch,
        "g_med_img": g_med_img if use_ff else None,
        "env": env if use_ff else None,
        "bg_med": round(bg_med, 1),
        "brt_neu": round(brt_neu, 3),
        "w_sat": round(w_sat, 4),
        "spot_osc": round(spot_osc, 1),
    }


def apply_route_roi_preprocess(roi_ch: np.ndarray, route_info: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the selected zero-training preprocessing route to a 192x192 float32 ROI."""
    if route_info.get("use_flatfield"):
        g_ff = roi_ch / np.maximum(route_info["g_med_img"], 20.0)
        roi_sig = (np.clip((g_ff - 0.75) / 0.50, 0.0, 1.0) * route_info["env"]) * 255.0
        roi_norm = normalize_roi_np(roi_sig, min_contrast=1.5)
        return roi_sig.astype(np.float32), roi_norm
    roi_sig = roi_ch.astype(np.float32)
    return roi_sig, normalize_roi_np(roi_sig)
