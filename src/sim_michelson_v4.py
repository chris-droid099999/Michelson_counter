#!/usr/bin/env python3
"""
MichelsonSim-Phone v4.1 (Helium-Audited Zero-Shortcut Two-Beam Physics Simulator):
Surgical fixes from Gemini Helium v4 audit (5.5/10 -> target >= 8.5/10):
  1. Realistic framing: spot fills 68-95% of 192x192 ROI (ap_rx 0.56-0.80) with off-center
     jitter and border-hugging crops, matching real d04e/0ff7/c104/ac1e ROIs.
  2. Smooth hazy scatter/vignette background + H.264-softened dark read noise (no blazing
     isotropic Gaussian void noise) + strong asymmetric ghost lobes.
  3. Realistic DC scatter veil (eliminates textbook near-black troughs in clean/nyquist)
     + softer aperture shoulders (sigmoid 10-18) eliminating razor-sharp perimeter diffs.
  4. Multi-scale clumpy sandy speckle (sigma 0.8, 1.8, 3.0 px mixed with fine grain),
     strictly stronger inside the laser spot than the dark void.
  5. Fixed extreme_elliptic_edge: fringes span edge-to-edge across the full tilted ellipse
     (gentler beam shift 0.06-0.26, bull's-eye kept inside visible ellipse).
  6. Fixed near_nyquist: both temporally fast (0.28-0.47 r/f) AND spatially dense (6-14 rings).
  7. Fixed bright_lowres_handheld: authentic 32-56 px blocky/pixelated downsample with
     nearest/bilinear mix, mild quantization, and clipped core matching SAD35wg.
  8. Fixed washout_motion_ae & speckle_buried_uncountable:
     - Shared dark/bright ambient distribution (zero ambient shortcut!)
     - Elevated DC + bloom halo + faint smeared residual fringes on transient washout bursts
     - Mid-grey clumpy mottled texture (no flat white plateau) on speckle_buried_uncountable.
"""

import math
import os
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from preprocess import normalize_roi_torch


SLICE_NAMES_V4 = [
    "clean",
    "extreme_elliptic_edge",
    "heavy_speckle",
    "near_nyquist",
    "bright_lowres_handheld",
    "washout_motion_ae",
    "speckle_buried_uncountable",
]

SLICE_NAMES_GRID = [
    "grid_dark_clean",
    "grid_bright_low_contrast",
    "grid_tilted_elliptic_speckle",
    "crosshair_reticle_ticks",
    "grid_uncountable_buried",
]

MIXED_PROBS_V4 = [0.22, 0.20, 0.16, 0.10, 0.12, 0.12, 0.08]


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.25:
        return x
    radius = max(1, int(round(sigma * 2.2)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), kh, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="reflect"), kv, groups=c)
    return out


class MichelsonSimPhoneV4:
    def __init__(
        self,
        img_size: int = 192,
        num_frames: int = 4,
        subframes: int = 8,
        device: str = "cuda",
        grid_prob: float = 0.0,
        grid_bright_prob: float = 0.45,
    ):
        assert num_frames in (4, 6), f"num_frames must be 4 or 6, got {num_frames}"
        self.img_size = img_size
        self.num_frames = num_frames
        self.subframes = subframes
        self.grid_prob = float(grid_prob)
        self.grid_bright_prob = float(grid_bright_prob)
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        lin = torch.linspace(-1.0, 1.0, img_size, device=self.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.xx = xx.view(1, 1, img_size, img_size)
        self.yy = yy.view(1, 1, img_size, img_size)

    def _u(self, b: int, lo: float, hi: float) -> torch.Tensor:
        return torch.empty(b, device=self.device, dtype=torch.float32).uniform_(lo, hi)

    def _clumpy_speckle(self, b: int, weights=(0.22, 0.48, 0.30)) -> torch.Tensor:
        """Multi-scale correlated laser speckle (fine grain + 1.5-3.2 px clumps), zero-mean unit-std."""
        raw = torch.randn(b, 1, self.img_size, self.img_size, device=self.device, dtype=torch.float32)
        fine = _gaussian_blur_2d(raw, 0.70)
        med = _gaussian_blur_2d(raw, 1.75)
        coarse = _gaussian_blur_2d(raw, 3.00)
        mix = weights[0] * fine + weights[1] * med + weights[2] * coarse
        std = mix.flatten(1).std(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-4)
        return mix / std

    def _smooth_read_noise(self, b: int, h: int, w: int) -> torch.Tensor:
        """Mild H.264-smoothed camera read noise (avoids blazing high-freq black void)."""
        n = torch.randn(b, 1, h, w, device=self.device, dtype=torch.float32)
        return _gaussian_blur_2d(n, 0.90).squeeze(1)

    @torch.no_grad()
    def _sample_static_reticle(
        self,
        b: int,
        force_prob: Optional[float] = None,
        force_type: Optional[torch.Tensor] = None,
        force_strong_tilt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate physically static screen reticle / millimeter grid transmittance maps [b, H, W]
        in [0.15, 1.0]. Applied multiplicatively to the screen image BEFORE camera jitter warp,
        PSF blur, quantization, and normalization.

        Types:
          0: Millimeter square grid (~65%), optional darker/thicker major 5-cell lines
          1: Crosshair reticle + optional millimeter tick marks (~25%)
          2: Circular viewing-screen bezel / polar scale ring + crosshair/grid (~10%)
        """
        dev = self.device
        h = w = self.img_size
        xx = self.xx.squeeze(1)  # [1, H, W]
        yy = self.yy.squeeze(1)

        prob = self.grid_prob if force_prob is None else float(force_prob)
        if prob <= 0.0:
            return (
                torch.ones(b, h, w, device=dev, dtype=torch.float32),
                torch.zeros(b, dtype=torch.bool, device=dev),
                torch.full((b,), -1, dtype=torch.long, device=dev),
            )

        has_reticle = torch.rand(b, device=dev) < prob
        if force_type is not None:
            ret_type = force_type.to(device=dev, dtype=torch.long)
        else:
            probs_t = torch.tensor([0.65, 0.25, 0.10], device=dev)
            ret_type = torch.multinomial(probs_t, b, replacement=True)

        # Shared rotation & offset coordinates
        mild_rot = self._u(b, -12.0, 12.0) * (math.pi / 180.0)
        strong_rot = self._u(b, 15.0, 35.0) * (math.pi / 180.0) * torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        if force_strong_tilt is not None:
            is_strong = force_strong_tilt.to(device=dev, dtype=torch.bool)
        else:
            is_strong = torch.rand(b, device=dev) < 0.35
        rot_g = torch.where(is_strong, strong_rot, mild_rot)
        rot_c = self._u(b, -25.0, 25.0) * (math.pi / 180.0)
        rot = torch.where(ret_type == 1, rot_c, rot_g)
        ca = torch.cos(rot).view(b, 1, 1)
        sa = torch.sin(rot).view(b, 1, 1)

        cx_r = torch.where(ret_type == 0, torch.zeros(b, device=dev), self._u(b, -0.35, 0.35))
        cy_r = torch.where(ret_type == 0, torch.zeros(b, device=dev), self._u(b, -0.35, 0.35))
        dx = xx - cx_r.view(b, 1, 1)
        dy = yy - cy_r.view(b, 1, 1)
        xr = ca * dx + sa * dy
        yr = -sa * dx + ca * dy

        # --- Type 0: Millimeter square grid ---
        pitch = self._u(b, 0.10, 0.30).view(b, 1, 1)
        ox = (torch.rand(b, device=dev).view(b, 1, 1)) * pitch
        oy = (torch.rand(b, device=dev).view(b, 1, 1)) * pitch
        lw = self._u(b, 0.004, 0.013).view(b, 1, 1)
        op_g = self._u(b, 0.22, 0.72).view(b, 1, 1)

        # Signed distance to nearest minor grid line
        px_mod = torch.remainder(xr - ox + 0.5 * pitch, pitch) - 0.5 * pitch
        py_mod = torch.remainder(yr - oy + 0.5 * pitch, pitch) - 0.5 * pitch
        d_gx = px_mod.abs()
        d_gy = py_mod.abs()
        line_gx = torch.exp(-0.5 * (d_gx / lw) ** 2)
        line_gy = torch.exp(-0.5 * (d_gy / lw) ** 2)
        grid_dark = op_g * torch.maximum(line_gx, line_gy)

        # Optional major 5-cell lines (60% of Type 0 samples)
        has_major = (torch.rand(b, device=dev) < 0.60).float().view(b, 1, 1)
        maj_pitch = 5.0 * pitch
        mx_mod = torch.remainder(xr - ox + 0.5 * maj_pitch, maj_pitch) - 0.5 * maj_pitch
        my_mod = torch.remainder(yr - oy + 0.5 * maj_pitch, maj_pitch) - 0.5 * maj_pitch
        maj_lw = lw * self._u(b, 1.5, 1.9).view(b, 1, 1)
        maj_op = (op_g * self._u(b, 1.2, 1.5).view(b, 1, 1)).clamp_max(0.85)
        maj_line = torch.maximum(
            torch.exp(-0.5 * (mx_mod.abs() / maj_lw) ** 2),
            torch.exp(-0.5 * (my_mod.abs() / maj_lw) ** 2),
        )
        grid_dark = torch.maximum(grid_dark, has_major * maj_op * maj_line).clamp(0.0, 0.85)

        # --- Type 1: Crosshair reticle + optional millimeter tick marks ---
        lw_c = self._u(b, 0.005, 0.015).view(b, 1, 1)
        op_c = self._u(b, 0.30, 0.78).view(b, 1, 1)
        ch_x = torch.exp(-0.5 * (yr.abs() / lw_c) ** 2)
        ch_y = torch.exp(-0.5 * (xr.abs() / lw_c) ** 2)
        cross_dark = op_c * torch.maximum(ch_x, ch_y)

        has_ticks = (torch.rand(b, device=dev) < 0.70).float().view(b, 1, 1)
        tick_pitch = self._u(b, 0.08, 0.18).view(b, 1, 1)
        tick_len = self._u(b, 0.025, 0.065).view(b, 1, 1)
        tick_lw = (lw_c * 0.85).clamp_min(0.004)
        tx_mod = torch.remainder(xr + 0.5 * tick_pitch, tick_pitch) - 0.5 * tick_pitch
        ty_mod = torch.remainder(yr + 0.5 * tick_pitch, tick_pitch) - 0.5 * tick_pitch
        t5x_mod = torch.remainder(xr + 2.5 * tick_pitch, 5.0 * tick_pitch) - 2.5 * tick_pitch
        t5y_mod = torch.remainder(yr + 2.5 * tick_pitch, 5.0 * tick_pitch) - 2.5 * tick_pitch
        is_5x = torch.exp(-0.5 * (t5x_mod.abs() / (tick_lw * 1.3)) ** 2)
        is_5y = torch.exp(-0.5 * (t5y_mod.abs() / (tick_lw * 1.3)) ** 2)
        len_x = tick_len * (1.0 + 0.6 * (is_5x > 0.25).float())
        len_y = tick_len * (1.0 + 0.6 * (is_5y > 0.25).float())
        ticks_on_x = torch.exp(-0.5 * (tx_mod.abs() / tick_lw) ** 2) * (yr.abs() <= len_x).float()
        ticks_on_y = torch.exp(-0.5 * (ty_mod.abs() / tick_lw) ** 2) * (xr.abs() <= len_y).float()
        cross_dark = torch.maximum(cross_dark, has_ticks * op_c * 0.90 * torch.maximum(ticks_on_x, ticks_on_y)).clamp(0.0, 0.85)

        # --- Type 2: Circular viewing-screen bezel / polar scale ring + crosshair or grid ---
        bz_cx = self._u(b, -0.22, 0.22).view(b, 1, 1)
        bz_cy = self._u(b, -0.22, 0.22).view(b, 1, 1)
        bz_r = self._u(b, 0.72, 1.12).view(b, 1, 1)
        r_bz = torch.sqrt((xx - bz_cx) ** 2 + (yy - bz_cy) ** 2 + 1e-6)
        use_bezel_wall = (torch.rand(b, device=dev) < 0.50).view(b, 1, 1)
        bz_ring = torch.exp(-0.5 * ((r_bz - bz_r).abs() / self._u(b, 0.008, 0.022).view(b, 1, 1)) ** 2) * self._u(b, 0.40, 0.82).view(b, 1, 1)
        bz_wall = torch.sigmoid((r_bz - bz_r) * self._u(b, 18.0, 32.0).view(b, 1, 1)) * self._u(b, 0.55, 0.85).view(b, 1, 1)
        bz_dark = torch.where(use_bezel_wall, torch.maximum(bz_ring, bz_wall), bz_ring)
        use_grid_in_t2 = (torch.rand(b, device=dev) < 0.50).view(b, 1, 1)
        t2_overlay = torch.where(use_grid_in_t2, grid_dark * 0.85, cross_dark * 0.90)
        bezel_dark = torch.maximum(bz_dark, t2_overlay).clamp(0.0, 0.85)

        darkness = torch.where(
            (ret_type == 0).view(b, 1, 1),
            grid_dark,
            torch.where((ret_type == 1).view(b, 1, 1), cross_dark, bezel_dark),
        )
        darkness = torch.where(has_reticle.view(b, 1, 1), darkness, torch.zeros_like(darkness))
        transmittance = (1.0 - darkness).clamp(0.15, 1.0)
        return transmittance, has_reticle, ret_type

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        mode: str = "mixed",
        grid_slice: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        b = batch_size
        t_len = self.num_frames
        mid = t_len // 2
        h = w = self.img_size
        dev = self.device

        force_grid_prob: Optional[float] = None
        force_ret_type: Optional[torch.Tensor] = None
        force_strong_tilt: Optional[torch.Tensor] = None
        force_bright_low_c = torch.zeros(b, dtype=torch.bool, device=dev)
        force_dark_clean = torch.zeros(b, dtype=torch.bool, device=dev)

        if grid_slice is not None:
            if grid_slice not in SLICE_NAMES_GRID:
                raise ValueError(f"Unknown grid_slice: {grid_slice}")
            gs_id = SLICE_NAMES_GRID.index(grid_slice)
            force_grid_prob = 1.0
            if grid_slice == "grid_dark_clean":
                slice_id = torch.zeros(b, device=dev, dtype=torch.long)
                force_ret_type = torch.zeros(b, device=dev, dtype=torch.long)
                force_strong_tilt = torch.zeros(b, device=dev, dtype=torch.bool)
                force_dark_clean = torch.ones(b, device=dev, dtype=torch.bool)
            elif grid_slice == "grid_bright_low_contrast":
                slice_id = torch.zeros(b, device=dev, dtype=torch.long)
                force_ret_type = torch.zeros(b, device=dev, dtype=torch.long)
                force_strong_tilt = torch.zeros(b, device=dev, dtype=torch.bool)
                force_bright_low_c = torch.ones(b, device=dev, dtype=torch.bool)
            elif grid_slice == "grid_tilted_elliptic_speckle":
                slice_id = torch.where(torch.rand(b, device=dev) < 0.5, torch.ones(b, device=dev, dtype=torch.long), torch.full((b,), 2, device=dev, dtype=torch.long))
                force_ret_type = torch.zeros(b, device=dev, dtype=torch.long)
                force_strong_tilt = torch.ones(b, device=dev, dtype=torch.bool)
            elif grid_slice == "crosshair_reticle_ticks":
                slice_id = torch.where(torch.rand(b, device=dev) < 0.7, torch.zeros(b, device=dev, dtype=torch.long), torch.ones(b, device=dev, dtype=torch.long))
                force_ret_type = torch.where(torch.rand(b, device=dev) < 0.75, torch.ones(b, device=dev, dtype=torch.long), torch.full((b,), 2, device=dev, dtype=torch.long))
            else:  # grid_uncountable_buried
                slice_id = torch.where(torch.rand(b, device=dev) < 0.5, torch.full((b,), 5, device=dev, dtype=torch.long), torch.full((b,), 6, device=dev, dtype=torch.long))
                probs_t = torch.tensor([0.65, 0.25, 0.10], device=dev)
                force_ret_type = torch.multinomial(probs_t, b, replacement=True)
        else:
            gs_id = -1
            if mode == "mixed":
                probs = torch.tensor(MIXED_PROBS_V4, device=dev)
                slice_id = torch.multinomial(probs, b, replacement=True)
            elif mode in SLICE_NAMES_V4:
                slice_id = torch.full((b,), SLICE_NAMES_V4.index(mode), device=dev, dtype=torch.long)
            else:
                raise ValueError(f"Unknown slice mode: {mode}")

        is_ext = slice_id == 1
        is_spk = slice_id == 2
        is_nyq = slice_id == 3
        is_brt = slice_id == 4
        is_wo = slice_id == 5
        is_bur = slice_id == 6

        # --- 1. Larger Real-Matched Two-Beam Aperture Geometry (68-95% fill) ---
        aspect = self._u(b, 1.0, 1.48)
        aspect = torch.where(is_ext, self._u(b, 1.50, 2.15), aspect)
        aspect = torch.where(is_nyq, self._u(b, 1.0, 1.65), aspect)
        aspect = torch.where(is_brt, self._u(b, 1.0, 1.55), aspect)

        theta = self._u(b, 0.0, math.pi)
        n_rings = self._u(b, 3.0, 10.5)
        n_rings = torch.where(is_ext, self._u(b, 5.0, 14.0), n_rings)
        # Spatial + temporal near-Nyquist: genuinely dense rings!
        n_rings = torch.where(is_nyq, self._u(b, 6.5, 14.5), n_rings)
        n_rings = torch.where(is_brt, self._u(b, 3.5, 10.0), n_rings)

        # Larger spot radius filling 68-95% of 192x192 box with realistic off-center framing
        ap_rx = self._u(b, 0.56, 0.78)
        ap_rx = torch.where(is_ext, self._u(b, 0.46, 0.62), ap_rx)
        ap_ry = torch.clamp(ap_rx * aspect * self._u(b, 0.88, 1.04), 0.58, 0.96)
        ap_cx = self._u(b, -0.14, 0.14)
        ap_cy = self._u(b, -0.14, 0.14)
        ap_cos = torch.cos(theta).view(b, 1, 1)
        ap_sin = torch.sin(theta).view(b, 1, 1)

        xx = self.xx.squeeze(1)
        yy = self.yy.squeeze(1)

        # Softer realistic aperture edge roll-off (eliminates knife-sharp diff ring!)
        edge_sharp = self._u(b, 10.0, 17.0).view(b, 1, 1)

        dx1 = xx - ap_cx.view(b, 1, 1)
        dy1 = yy - ap_cy.view(b, 1, 1)
        xr1 = ap_cos * dx1 + ap_sin * dy1
        yr1 = -ap_sin * dx1 + ap_cos * dy1
        r1 = torch.sqrt((xr1 / ap_rx.view(b, 1, 1)) ** 2 + (yr1 / ap_ry.view(b, 1, 1)) ** 2 + 1e-6)
        a1 = torch.sigmoid((1.0 - r1) * edge_sharp) * torch.exp(-0.14 * (r1 ** 2))

        # Gentler beam shift so fringes fill the whole ellipse (stronger crescent separately via ghost lobe)
        has_shift = (torch.rand(b, device=dev) < 0.80).float()
        shift_dir = torch.where(torch.rand(b, device=dev) < 0.72, 1.0, -1.0)
        shift_x = has_shift * shift_dir * ap_rx * self._u(b, 0.06, 0.24)
        shift_y = has_shift * ap_ry * self._u(b, -0.06, 0.06)
        dx2 = xx - (ap_cx + shift_x).view(b, 1, 1)
        dy2 = yy - (ap_cy + shift_y).view(b, 1, 1)
        xr2 = ap_cos * dx2 + ap_sin * dy2
        yr2 = -ap_sin * dx2 + ap_cos * dy2
        r2 = torch.sqrt((xr2 / ap_rx.view(b, 1, 1)) ** 2 + (yr2 / ap_ry.view(b, 1, 1)) ** 2 + 1e-6)
        a2 = torch.sigmoid((1.0 - r2) * edge_sharp) * torch.exp(-0.14 * (r2 ** 2))

        overlap = a1 * a2
        # Soft union lobe used as realistic background illumination footprint
        union_ap = torch.clamp(a1 + a2 - overlap, 0.0, 1.0)

        # Bull's-eye center inside visible overlap (for ext_ellip, pushed toward edge but still modulated!)
        ov_cx = ap_cx + 0.5 * shift_x
        ov_cy = ap_cy + 0.5 * shift_y
        xc_0 = ov_cx + ap_rx * self._u(b, -0.26, 0.26)
        yc_0 = ov_cy + ap_ry * self._u(b, -0.26, 0.26)
        edge_side = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        xc_0 = torch.where(is_ext, ov_cx + edge_side * ap_rx * self._u(b, 0.28, 0.62), xc_0)
        yc_0 = torch.where(is_ext, ov_cy + ap_ry * self._u(b, -0.35, 0.35), yc_0)

        wobble_amp = self._u(b, 0.0, 0.010)
        wobble_amp = torch.where(is_ext, self._u(b, 0.010, 0.040), wobble_amp)

        eff_r = (ap_rx * 0.90).clamp_min(0.36)
        alpha_base = (2.0 * math.pi * n_rings) / (eff_r ** 2)
        ax = alpha_base
        ay = alpha_base / (aspect ** 2)

        # Asymmetric secondary ghost lobe (seen strongly in d04e, 0ff7, ac1e, SAQvt)
        has_ghost = (torch.rand(b, device=dev) < 0.72).float()
        gh_dir = torch.where(torch.rand(b, device=dev) < 0.65, 1.0, -1.0)
        gh_cx = ap_cx + gh_dir * ap_rx * self._u(b, 0.55, 1.15)
        gh_cy = ap_cy + ap_ry * self._u(b, -0.35, 0.35)
        gh_rx = ap_rx * self._u(b, 0.55, 0.85)
        gh_ry = ap_ry * self._u(b, 0.55, 0.85)
        d_gh = torch.sqrt(((xx - gh_cx.view(b, 1, 1)) / gh_rx.view(b, 1, 1)) ** 2 + ((yy - gh_cy.view(b, 1, 1)) / gh_ry.view(b, 1, 1)) ** 2 + 1e-6)
        gh_amp = (has_ghost * self._u(b, 0.08, 0.28)).view(b, 1, 1)
        ghost_lobe = gh_amp * torch.sigmoid((1.0 - d_gh) * 7.5) * torch.exp(-0.35 * (d_gh ** 2))

        # Optional dark hardware barrel edge intrusion for bright_lowres_handheld (35% prob)
        has_barrel = is_brt & (torch.rand(b, device=dev) < 0.35)
        bar_ang = self._u(b, 0.0, 2.0 * math.pi)
        bar_dist = self._u(b, 1.25, 1.58)
        bar_cx = bar_dist * torch.cos(bar_ang)
        bar_cy = bar_dist * torch.sin(bar_ang)
        bar_r = self._u(b, 0.55, 0.82)
        d_bar = torch.sqrt((xx - bar_cx.view(b, 1, 1)) ** 2 + (yy - bar_cy.view(b, 1, 1)) ** 2 + 1e-6)
        barrel_mask = torch.sigmoid((d_bar - bar_r.view(b, 1, 1)) * 18.0)
        barrel_gain = torch.where(has_barrel.view(b, 1, 1), 0.15 + 0.85 * barrel_mask, torch.ones_like(barrel_mask))

        # --- 2. Temporal Trajectory & Washout Sub-types ---
        phi0 = self._u(b, -math.pi, math.pi)
        sign = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        speed_rings = self._u(b, 0.015, 0.30)
        # Raise near-static probability to 25% so static SAG33 is cleanly q=1!
        is_static = (torch.rand(b, device=dev) < 0.25) & (~is_nyq) & (~is_wo) & (~is_bur)
        speed_rings = torch.where(is_static, self._u(b, 0.0, 0.015), speed_rings)
        speed_rings = torch.where(is_nyq, self._u(b, 0.28, 0.47), speed_rings)
        speed_rings = torch.where(is_brt, self._u(b, 0.015, 0.32), speed_rings)
        speed_rings = torch.where(is_bur, self._u(b, 0.005, 0.22), speed_rings)

        wo_sub = torch.rand(b, device=dev)
        is_wo_cont = is_wo & (wo_sub < 0.45)
        is_wo_trans = is_wo & (wo_sub >= 0.45) & (wo_sub < 0.70)
        is_wo_bloom = is_wo & (wo_sub >= 0.70) & (wo_sub < 0.85)
        is_blackout = is_wo & (wo_sub >= 0.85)

        is_trans_spd = is_wo_trans & (torch.rand(b, device=dev) < 0.65)
        is_trans_ae = is_wo_trans & (~is_trans_spd)
        trans_which = torch.randint(0, 3, (b,), device=dev)

        speed_rings = torch.where(is_wo_cont, self._u(b, 0.58, 2.20), speed_rings)
        speed_rings = torch.where(is_wo_trans, self._u(b, 0.05, 0.20), speed_rings)
        burst_speed = self._u(b, 0.60, 1.85)
        burst_duty = self._u(b, 0.78, 0.98)

        dphi_gt = sign * speed_rings * 2.0 * math.pi
        # 25% non-uniform hand-turned acceleration / reversal trajectories for 6f robustness!
        is_turn = (torch.rand(b, device=dev) < 0.25) & (~is_wo) & (~is_bur)
        accel_base = self._u(b, -0.05, 0.05) * 2.0 * math.pi
        accel_turn = self._u(b, -0.14, 0.14) * 2.0 * math.pi
        accel = torch.where(is_turn, accel_turn, accel_base)

        duty = self._u(b, 0.25, 0.70)
        duty = torch.where(is_wo_cont, self._u(b, 0.72, 0.98), duty)

        if t_len == 4:
            t_centers = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev, dtype=torch.float32)
        else:
            t_centers = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], device=dev, dtype=torch.float32)
        sub_offsets = torch.linspace(-0.5, 0.5, self.subframes, device=dev, dtype=torch.float32)

        # --- 3. Realistic DC Scatter Veil + Modulation Visibility (balanced headroom!) ---
        # Static reticle/grid sampled ONCE per sequence (shared across valid & uncountable slices!)
        reticle_trans, has_reticle, reticle_type = self._sample_static_reticle(
            b,
            force_prob=force_grid_prob,
            force_type=force_ret_type,
            force_strong_tilt=force_strong_tilt,
        )
        is_grid_bright = (
            (has_reticle & (~is_wo) & (~is_bur) & (~force_dark_clean) & (torch.rand(b, device=dev) < self.grid_bright_prob))
            | force_bright_low_c
        )
        if grid_slice == "grid_uncountable_buried":
            # Mirror bright-room low-contrast ambient on uncountable grid samples too (zero ambient shortcut!)
            is_grid_bright_unc = torch.rand(b, device=dev) < 0.45
        else:
            is_grid_bright_unc = torch.zeros(b, dtype=torch.bool, device=dev)

        # Keep pre-clip peak around 0.72-0.90 on valid frames so fringes stay crisp & unclipped!
        i1_1d = self._u(b, 0.16, 0.25)
        i1_1d = torch.where(is_grid_bright | is_grid_bright_unc, self._u(b, 0.08, 0.16), i1_1d)
        i1 = i1_1d.view(b, 1, 1)
        i2_ratio = self._u(b, 0.45, 0.90).view(b, 1, 1)
        i2 = i1 * i2_ratio
        dc_veil = self._u(b, 0.05, 0.14).view(b, 1, 1)
        dc_two_beam = i1 * a1 + i2 * a2 + dc_veil * union_ap

        # Visibility v4.3: wide countable heavy_speckle [0.05, 0.30] vs true zero-mod buried [0.00, 0.012]
        vis_mod_1d = self._u(b, 0.36, 0.85)
        vis_mod_1d = torch.where(is_spk, self._u(b, 0.05, 0.30), vis_mod_1d)
        vis_mod_1d = torch.where(is_brt, self._u(b, 0.26, 0.72), vis_mod_1d)
        vis_mod_1d = torch.where(is_grid_bright, self._u(b, 0.08, 0.42), vis_mod_1d)
        vis_mod_1d = torch.where(force_bright_low_c, self._u(b, 0.08, 0.28), vis_mod_1d)
        vis_mod_1d = torch.where(is_bur, self._u(b, 0.00, 0.012), vis_mod_1d)
        vis_mod = vis_mod_1d.view(b, 1, 1)
        mod_amp = 2.0 * torch.sqrt(i1 * i2) * vis_mod * 0.68

        # Multi-scale clumpy sandy speckle (97% static + 3% evolving -> matches real diff 0.006-0.026!)
        spk_strength = self._u(b, 0.04, 0.12).view(b, 1, 1)
        spk_strength = torch.where(is_spk.view(b, 1, 1), self._u(b, 0.12, 0.28).view(b, 1, 1), spk_strength)
        spk_strength = torch.where(is_brt.view(b, 1, 1), self._u(b, 0.05, 0.14).view(b, 1, 1), spk_strength)
        spk_strength = torch.where(is_bur.view(b, 1, 1), self._u(b, 0.18, 0.32).view(b, 1, 1), spk_strength)
        spk_static_norm = self._clumpy_speckle(b, weights=(0.22, 0.48, 0.30))
        spk_static_bur = self._clumpy_speckle(b, weights=(0.45, 0.40, 0.15))
        spk_static = torch.where(is_bur.view(b, 1, 1, 1), spk_static_bur, spk_static_norm)
        # Pre-generate all t_len dynamic speckle frames in ONE batched call (faster on RTX 4090!)
        spk_dyn_all = self._clumpy_speckle(b * t_len, weights=(0.30, 0.45, 0.25)).view(b, t_len, h, w)
        read_noise_all = self._smooth_read_noise(b * t_len, h, w).view(b, t_len, h, w)

        # Shared ambient distribution across valid & uncountable slices (NO ambient shortcut!)
        is_bright_amb = torch.rand(b, device=dev) < 0.30
        amb_shared = torch.where(is_bright_amb, self._u(b, 0.08, 0.18), self._u(b, 0.02, 0.07))
        amb_brt_slice = self._u(b, 0.10, 0.22)
        amb_1d = torch.where(is_brt, amb_brt_slice, amb_shared)
        amb_1d = torch.where(is_grid_bright | is_grid_bright_unc, self._u(b, 0.22, 0.44), amb_1d)
        amb_1d = torch.where(force_bright_low_c, self._u(b, 0.24, 0.44), amb_1d)
        amb_1d = torch.where(force_dark_clean, self._u(b, 0.02, 0.08), amb_1d)
        ambient = amb_1d.view(b, 1, 1)

        # Broad hazy scatter glow halo around the spot (eliminates harsh black void)
        halo_amp = self._u(b, 0.06, 0.16).view(b, 1, 1)
        halo_sig = self._u(b, 0.65, 1.20).view(b, 1, 1)
        bg_halo = halo_amp * torch.exp(-0.5 * ((xx - ap_cx.view(b, 1, 1)) ** 2 + (yy - ap_cy.view(b, 1, 1)) ** 2) / (halo_sig ** 2))

        # Balanced AE gain (valid frames NEVER blow out into white sun; bloom reserved for washout!)
        ae_gain = self._u(b, 0.78, 0.98)
        ae_gain = torch.where(is_bur, self._u(b, 0.70, 0.92), ae_gain)
        ae_gain = torch.where(is_grid_bright | is_grid_bright_unc, self._u(b, 0.72, 0.90), ae_gain)
        ae_gain = torch.where(is_wo_bloom, self._u(b, 1.75, 2.80), ae_gain)
        trans_ae_gain = self._u(b, 1.55, 2.40)

        # Mild natural camera motion (keeps frame-diff focused on fringe phase, not rigid border ring!)
        is_handheld = (torch.rand(b, device=dev) < 0.50) | is_brt
        drift_vx = torch.where(is_brt, self._u(b, -0.018, 0.018), torch.where(is_handheld, self._u(b, -0.010, 0.010), torch.zeros(b, device=dev)))
        drift_vy = torch.where(is_brt, self._u(b, -0.018, 0.018), torch.where(is_handheld, self._u(b, -0.010, 0.010), torch.zeros(b, device=dev)))
        jit_std = torch.where(is_brt, self._u(b, 0.005, 0.012), torch.where(is_handheld, self._u(b, 0.0025, 0.007), self._u(b, 0.0005, 0.002)))
        rot_v = torch.where(is_handheld, self._u(b, -0.004, 0.004), torch.zeros(b, device=dev))
        sc_jit = torch.where(is_handheld, self._u(b, 0.001, 0.006), torch.zeros(b, device=dev))

        # Mild gain lift on ~18% of valid frames (stays below clipping!) so brightness isn't a cheat cue
        valid_soft_bloom = (~is_wo) & (~is_bur) & (~is_grid_bright) & (torch.rand(b, device=dev) < 0.18)
        ae_gain = torch.where(valid_soft_bloom, self._u(b, 1.00, 1.14), ae_gain)

        frames_raw = torch.zeros(b, t_len, h, w, device=dev, dtype=torch.float32)
        quad_gt = torch.zeros(b, 4, h, w, device=dev, dtype=torch.float32)
        mask_f1 = None
        mask_f2 = None

        for fi in range(t_len):
            tc = t_centers[fi]
            tx = drift_vx * tc + jit_std * torch.randn(b, device=dev)
            ty = drift_vy * tc + jit_std * torch.randn(b, device=dev)
            sc = 1.0 + sc_jit * torch.randn(b, device=dev)
            ang = rot_v * tc + 0.002 * torch.randn(b, device=dev)
            ca, sa = torch.cos(ang) * sc, torch.sin(ang) * sc
            theta_mat = torch.zeros(b, 2, 3, device=dev, dtype=torch.float32)
            theta_mat[:, 0, 0] = ca
            theta_mat[:, 0, 1] = -sa
            theta_mat[:, 0, 2] = tx
            theta_mat[:, 1, 0] = sa
            theta_mat[:, 1, 1] = ca
            theta_mat[:, 1, 2] = ty
            grid = F.affine_grid(theta_mat, (b, 1, h, w), align_corners=False)

            wx = xc_0 + wobble_amp * torch.randn(b, device=dev)
            wy = yc_0 + wobble_amp * torch.randn(b, device=dev)
            dx = xx - wx.view(b, 1, 1)
            dy = yy - wy.view(b, 1, 1)
            xr = ap_cos * dx + ap_sin * dy
            yr = -ap_sin * dx + ap_cos * dy
            quad_term = ax.view(b, 1, 1) * (xr ** 2) + ay.view(b, 1, 1) * (yr ** 2)

            hit_frame = torch.zeros(b, dtype=torch.bool, device=dev)
            soft_hit_frame = torch.zeros(b, dtype=torch.bool, device=dev)
            if fi == mid - 1:
                hit_frame = (trans_which == 0) | (trans_which == 2)
                soft_hit_frame = (trans_which == 1)
            elif fi == mid:
                hit_frame = (trans_which == 1) | (trans_which == 2)
                soft_hit_frame = (trans_which == 0)

            eff_dphi = torch.where(is_trans_spd & hit_frame, sign * burst_speed * 2.0 * math.pi, dphi_gt)
            eff_dphi = torch.where(is_trans_spd & soft_hit_frame, sign * burst_speed * 0.55 * 2.0 * math.pi, eff_dphi)
            eff_duty = torch.where(is_trans_spd & (hit_frame | soft_hit_frame), burst_duty, duty)
            eff_gain = torch.where(is_trans_ae & hit_frame, trans_ae_gain, ae_gain)
            hard_clip_f = is_wo_bloom | (is_trans_ae & hit_frame)

            # Vectorized 8-subframe exposure integration (single batched cos + mean!)
            phi_center_base = phi0 + dphi_gt * tc + 0.5 * accel * (tc ** 2)
            tau_off = sub_offsets.view(1, self.subframes, 1, 1) * eff_duty.view(b, 1, 1, 1)
            phi_sub = phi_center_base.view(b, 1, 1, 1) + eff_dphi.view(b, 1, 1, 1) * tau_off
            acc_cos = torch.cos(phi_sub - quad_term.unsqueeze(1)).mean(dim=1)

            img_clean = dc_two_beam + overlap * mod_amp * acc_cos + ghost_lobe

            # Elevated DC + bloom haze during washout bursts (just like c104!)
            wo_haze = torch.where(
                (is_wo_cont | (is_wo_trans & hit_frame)).view(b, 1, 1),
                0.08 * union_ap + 0.05 * bg_halo,
                torch.zeros_like(union_ap),
            )
            img_clean = img_clean + wo_haze

            # 97% static + 3% slowly evolving clumpy speckle (matches real diff 0.006-0.026!)
            spk_f = 0.97 * spk_static.squeeze(1) + 0.03 * spk_dyn_all[:, fi]
            img_f = img_clean * (1.0 + spk_strength * spk_f).clamp(0.45, 1.55)
            img_f = img_f + bg_halo + ambient
            # Apply static screen millimeter grid / crosshair reticle multiplicatively BEFORE warp/blur/quantization
            img_f = img_f * reticle_trans
            img_f = img_f * barrel_gain

            # Quiet steady-cam AE flicker (±0.008) & mild H.264-smoothed read noise (0.006)
            frame_ae = eff_gain * (1.0 + self._u(b, -0.008, 0.008))
            img_f = img_f * frame_ae.view(b, 1, 1) + 0.006 * read_noise_all[:, fi]
            img_f = img_f.clamp_min(0.0)

            soft_f = torch.tanh(img_f * 1.15) / math.tanh(1.15)
            hard_f = img_f.clamp(0.0, 1.0)
            img_f = torch.where(hard_clip_f.view(b, 1, 1), hard_f, soft_f)
            img_f = torch.where(is_blackout.view(b, 1, 1), 0.015 * torch.rand_like(img_f), img_f)

            img_w = F.grid_sample(img_f.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1)
            frames_raw[:, fi] = img_w

            if fi in (mid - 1, mid):
                phi_map = phi_center_base.view(b, 1, 1) - quad_term
                sc_pair = torch.stack([torch.sin(phi_map), torch.cos(phi_map)], dim=1)
                sc_w = F.grid_sample(sc_pair, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                ov_w = F.grid_sample((overlap > 0.25).float().unsqueeze(1), grid, mode="nearest", padding_mode="zeros", align_corners=False)
                if fi == mid - 1:
                    quad_gt[:, 0:2] = sc_w
                    mask_f1 = ov_w
                else:
                    quad_gt[:, 2:4] = sc_w
                    mask_f2 = ov_w

        # --- 4. Per-Sample PSF & Realistic Low-Res Blockiness ---
        n_sub = min(4, b)
        for s_idx in range(n_sub):
            i0 = (s_idx * b) // n_sub
            i1_s = ((s_idx + 1) * b) // n_sub
            if i0 >= i1_s:
                continue
            psf_sigma = float(torch.empty(1).uniform_(0.40, 1.25).item())
            frames_raw[i0:i1_s] = _gaussian_blur_2d(frames_raw[i0:i1_s], psf_sigma)

            if torch.rand(1).item() < 0.30:
                ds_sz = int(torch.randint(104, 168, (1,)).item())
                sub_f = frames_raw[i0:i1_s]
                ds = F.interpolate(sub_f, size=(ds_sz, ds_sz), mode="bilinear", align_corners=False)
                frames_raw[i0:i1_s] = F.interpolate(ds, size=(h, w), mode="bilinear", align_corners=False)

        # Authentic spatial low-res for bright_lowres_handheld (28-44 px -> 192 px, NO intensity posterization!)
        brt_idx = torch.nonzero(is_brt, as_tuple=False).squeeze(-1)
        if brt_idx.numel() > 0:
            ds_brt = int(torch.randint(28, 45, (1,)).item())
            sub_b = frames_raw[brt_idx]
            ds = F.interpolate(sub_b, size=(ds_brt, ds_brt), mode="area")
            up_mode = "nearest" if torch.rand(1).item() < 0.45 else "bilinear"
            if up_mode == "nearest":
                up = F.interpolate(ds, size=(h, w), mode="nearest")
            else:
                up = F.interpolate(ds, size=(h, w), mode="bilinear", align_corners=False)
            frames_raw[brt_idx] = up.clamp(0.0, 1.0)

        frames_q = torch.round(frames_raw.clamp(0.0, 1.0) * 255.0) / 255.0
        frames_norm = normalize_roi_torch(frames_q, bg_sigma=24.0, bg_blend=0.35)

        dphi_wrap = torch.atan2(torch.sin(dphi_gt), torch.cos(dphi_gt))
        phys_blur = (torch.abs(dphi_gt) * duty) > (0.92 * math.pi)
        q_gt = (~(is_wo | is_bur | phys_blur | is_blackout)).float()
        mask_gt = mask_f1 * mask_f2

        return {
            "frames": frames_norm,
            "frames_raw_u8": (frames_q * 255.0).round().to(torch.uint8),
            "dphi_gt": dphi_wrap,
            "q_gt": q_gt,
            "quad_gt": quad_gt,
            "mask_gt": mask_gt,
            "meta": {
                "ellipticity": aspect,
                "speed_rings": torch.abs(dphi_gt) / (2.0 * math.pi),
                "slice_id": torch.full((b,), gs_id, device=dev, dtype=torch.long) if grid_slice is not None else slice_id,
                "n_rings": n_rings,
                "contrast": vis_mod.squeeze(-1).squeeze(-1),
                "speckle": spk_strength.squeeze(-1).squeeze(-1),
                "ambient": ambient.squeeze(-1).squeeze(-1),
                "has_reticle": has_reticle,
                "reticle_type": reticle_type,
                "is_grid_bright": is_grid_bright,
                "is_wo_trans": is_wo_trans,
                "is_wo_bloom": is_wo_bloom,
                "is_blackout": is_blackout,
            },
        }


def generate_fixed_val_v4(out_path: str, per_slice: int = 400, num_frames: int = 6, seed: int = 2027, device: str = "cuda") -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    sim = MichelsonSimPhoneV4(img_size=192, num_frames=num_frames, subframes=8, device=device)
    all_frames, all_dphi, all_q, all_quad, all_mask = [], [], [], [], []
    all_ell, all_spd, all_sid, all_nr, all_con, all_spk, all_amb = [], [], [], [], [], [], []

    bs = 40
    t0 = time.perf_counter()
    for sname in SLICE_NAMES_V4:
        rem = per_slice
        while rem > 0:
            cur = min(bs, rem)
            batch = sim.sample_batch(cur, mode=sname)
            all_frames.append((batch["frames"].cpu() * 255.0).round().to(torch.uint8))
            all_dphi.append(batch["dphi_gt"].cpu())
            all_q.append(batch["q_gt"].cpu())
            all_quad.append(batch["quad_gt"].cpu().half())
            all_mask.append(batch["mask_gt"].cpu().to(torch.uint8))
            m = batch["meta"]
            all_ell.append(m["ellipticity"].cpu())
            all_spd.append(m["speed_rings"].cpu())
            all_sid.append(m["slice_id"].cpu())
            all_nr.append(m["n_rings"].cpu())
            all_con.append(m["contrast"].cpu())
            all_spk.append(m["speckle"].cpu())
            all_amb.append(m["ambient"].cpu())
            rem -= cur
        print(f"  [SimVal v4.1] slice '{sname}' generated ({per_slice} samples)")

    payload = {
        "sim_version": "v4.3_cloud_calibrated_7slice",
        "num_frames": num_frames,
        "slice_names": SLICE_NAMES_V4,
        "frames_u8": torch.cat(all_frames, dim=0),
        "dphi_gt": torch.cat(all_dphi, dim=0),
        "q_gt": torch.cat(all_q, dim=0),
        "quad_gt_f16": torch.cat(all_quad, dim=0),
        "mask_gt_u8": torch.cat(all_mask, dim=0),
        "meta": {
            "ellipticity": torch.cat(all_ell, dim=0),
            "speed_rings": torch.cat(all_spd, dim=0),
            "slice_id": torch.cat(all_sid, dim=0),
            "n_rings": torch.cat(all_nr, dim=0),
            "contrast": torch.cat(all_con, dim=0),
            "speckle": torch.cat(all_spk, dim=0),
            "ambient": torch.cat(all_amb, dim=0),
        },
    }
    torch.save(payload, out_path)
    print(f"[SimVal v4.1] Saved {out_path} | shape={tuple(payload['frames_u8'].shape)} | elapsed={time.perf_counter()-t0:.1f}s")
    return out_path


def generate_fixed_val_grid(
    out_path: str,
    per_slice: int = 250,
    num_frames: int = 6,
    seed: int = 2028,
    device: str = "cuda",
) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    sim = MichelsonSimPhoneV4(
        img_size=192,
        num_frames=num_frames,
        subframes=8,
        device=device,
        grid_prob=1.0,
        grid_bright_prob=0.45,
    )
    all_frames, all_dphi, all_q, all_quad, all_mask = [], [], [], [], []
    all_ell, all_spd, all_sid, all_nr, all_con, all_spk, all_amb, all_rtype = [], [], [], [], [], [], [], []

    bs = 50
    t0 = time.perf_counter()
    for sname in SLICE_NAMES_GRID:
        rem = per_slice
        while rem > 0:
            cur = min(bs, rem)
            batch = sim.sample_batch(cur, mode="mixed", grid_slice=sname)
            all_frames.append((batch["frames"].cpu() * 255.0).round().to(torch.uint8))
            all_dphi.append(batch["dphi_gt"].cpu())
            all_q.append(batch["q_gt"].cpu())
            all_quad.append(batch["quad_gt"].cpu().half())
            all_mask.append(batch["mask_gt"].cpu().to(torch.uint8))
            m = batch["meta"]
            all_ell.append(m["ellipticity"].cpu())
            all_spd.append(m["speed_rings"].cpu())
            all_sid.append(m["slice_id"].cpu())
            all_nr.append(m["n_rings"].cpu())
            all_con.append(m["contrast"].cpu())
            all_spk.append(m["speckle"].cpu())
            all_amb.append(m["ambient"].cpu())
            all_rtype.append(m["reticle_type"].cpu())
            rem -= cur
        print(f"  [SimVal Grid-Hard] slice '{sname}' generated ({per_slice} samples)", flush=True)

    payload = {
        "sim_version": "v4.4_grid_hard_5slice",
        "num_frames": num_frames,
        "slice_names": SLICE_NAMES_GRID,
        "frames_u8": torch.cat(all_frames, dim=0),
        "dphi_gt": torch.cat(all_dphi, dim=0),
        "q_gt": torch.cat(all_q, dim=0),
        "quad_gt_f16": torch.cat(all_quad, dim=0),
        "mask_gt_u8": torch.cat(all_mask, dim=0),
        "meta": {
            "ellipticity": torch.cat(all_ell, dim=0),
            "speed_rings": torch.cat(all_spd, dim=0),
            "slice_id": torch.cat(all_sid, dim=0),
            "n_rings": torch.cat(all_nr, dim=0),
            "contrast": torch.cat(all_con, dim=0),
            "speckle": torch.cat(all_spk, dim=0),
            "ambient": torch.cat(all_amb, dim=0),
            "reticle_type": torch.cat(all_rtype, dim=0),
        },
    }
    torch.save(payload, out_path)
    print(f"[SimVal Grid-Hard] Saved {out_path} | shape={tuple(payload['frames_u8'].shape)} | elapsed={time.perf_counter()-t0:.1f}s")
    return out_path


if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out = os.path.join(root, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
    generate_fixed_val_v4(out, per_slice=400, num_frames=6, seed=2027, device="cuda")

    d = torch.load(out, map_location="cpu", weights_only=False)
    fr = d["frames_u8"].float() / 255.0
    sid = d["meta"]["slice_id"]
    q_gt = d["q_gt"]
    amb = d["meta"]["ambient"]
    print("\n=== Sim-Val v4.1-Hard Per-Slice Statistics ===")
    for i, name in enumerate(SLICE_NAMES_V4):
        m = sid == i
        f_s = fr[m]
        fd = (f_s[:, 3] - f_s[:, 2]).abs().mean().item()
        print(
            f"  {i}:{name:27s} | n={int(m.sum()):3d} | q=1:{q_gt[m].mean().item():.3f} | "
            f"mean={f_s.mean().item():.3f} std={f_s.std().item():.3f} diff={fd:.4f} | "
            f"amb={amb[m].mean().item():.3f} ({amb[m].min().item():.2f}-{amb[m].max().item():.2f})"
        )
