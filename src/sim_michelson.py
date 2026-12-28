#!/usr/bin/env python3
"""
MichelsonSim-Phone v3 (Helium-Audited Two-Beam Physics):
GPU-vectorized PyTorch optical simulator calibrated against real smartphone ROIs.

v3 fixes from Gemini Helium visual audit (4.5/10 -> target 8+/10):
  1. Soft camera shoulder / non-clipping exposure -> smooth sinusoidal rings & real washout haze
  2. Fine 1–2 px sandy speckle grain (sigma 0.35/0.70/1.10) + milder amplitude (no cow-spots)
  3. True two-beam shifted-aperture interference: I = I1*A1 + I2*A2 + 2*sqrt(I1*I2)*V*A1*A2*cos(phi)
     reproducing crisp lens overlap + flat-grey sharp right/left unmodulated crescents
  4. Broad diffuse charcoal scatter halo around spot + slightly larger spot footprint (ap_rx 0.44–0.62)
  5. Exact affine transform alignment on frames, quad_gt, and mask_gt; bg_sigma=24.0 matched to real
"""

import math
import os
from typing import Dict

import torch
import torch.nn.functional as F

from preprocess import normalize_roi_torch


SLICE_NAMES = [
    "clean",
    "extreme_elliptic_edge",
    "heavy_speckle",
    "near_nyquist",
    "washout",
]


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


class MichelsonSimPhone:
    def __init__(self, img_size: int = 192, subframes: int = 8, device: str = "cuda"):
        self.img_size = img_size
        self.subframes = subframes
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

        lin = torch.linspace(-1.0, 1.0, img_size, device=self.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.xx = xx.view(1, 1, img_size, img_size)
        self.yy = yy.view(1, 1, img_size, img_size)

    def _u(self, b: int, lo: float, hi: float) -> torch.Tensor:
        return torch.empty(b, device=self.device, dtype=torch.float32).uniform_(lo, hi)

    def _sandy_speckle(self, b: int, sigma_choices=(0.35, 0.70, 1.10)) -> torch.Tensor:
        """Fine 1–2 px sandy laser speckle [B, 1, H, W], zero-mean unit-std."""
        raw = torch.randn(b, 1, self.img_size, self.img_size, device=self.device, dtype=torch.float32)
        out = torch.empty_like(raw)
        n_c = len(sigma_choices)
        for idx, sig in enumerate(sigma_choices):
            sl = slice(idx * b // n_c, (idx + 1) * b // n_c if idx < n_c - 1 else b)
            if sl.start < sl.stop:
                sm = 0.45 * raw[sl] + 0.55 * _gaussian_blur_2d(raw[sl], sig)
                std = sm.flatten(1).std(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-4)
                out[sl] = sm / std
        return out

    @torch.no_grad()
    def sample_batch(self, batch_size: int, mode: str = "mixed") -> Dict[str, torch.Tensor]:
        b = batch_size
        h = w = self.img_size
        dev = self.device

        if mode == "mixed":
            probs = torch.tensor([0.35, 0.20, 0.20, 0.10, 0.15], device=dev)
            slice_id = torch.multinomial(probs, b, replacement=True)
        elif mode in SLICE_NAMES:
            slice_id = torch.full((b,), SLICE_NAMES.index(mode), device=dev, dtype=torch.long)
        else:
            raise ValueError(f"Unknown slice mode: {mode}")

        is_ext = slice_id == 1
        is_spk = slice_id == 2
        is_nyq = slice_id == 3
        is_wo = slice_id == 4

        # --- 1. Two-Beam Shifted-Aperture Geometry ---
        aspect = self._u(b, 1.0, 1.58)
        aspect = torch.where(is_ext, self._u(b, 1.58, 2.15), aspect)
        theta = self._u(b, 0.0, math.pi)
        n_rings = self._u(b, 2.0, 9.5)
        n_rings = torch.where(is_ext, self._u(b, 4.0, 14.0), n_rings)

        # Realistic larger spot footprint (matching real vertical fill in 192x192)
        ap_rx = self._u(b, 0.44, 0.62)
        ap_ry = torch.clamp(ap_rx * aspect * self._u(b, 0.85, 1.03), 0.46, 0.88)
        ap_cx = self._u(b, -0.05, 0.05)
        ap_cy = self._u(b, -0.05, 0.05)
        ap_cos = torch.cos(theta).view(b, 1, 1)
        ap_sin = torch.sin(theta).view(b, 1, 1)

        xx = self.xx.squeeze(1)
        yy = self.yy.squeeze(1)

        # Beam 1 aperture (crisp boundary!)
        dx1 = xx - ap_cx.view(b, 1, 1)
        dy1 = yy - ap_cy.view(b, 1, 1)
        xr1 = ap_cos * dx1 + ap_sin * dy1
        yr1 = -ap_sin * dx1 + ap_cos * dy1
        r1 = torch.sqrt((xr1 / ap_rx.view(b, 1, 1)) ** 2 + (yr1 / ap_ry.view(b, 1, 1)) ** 2 + 1e-6)
        a1 = torch.sigmoid((1.0 - r1) * 26.0) * torch.exp(-0.10 * (r1 ** 2))

        # Beam 2 slightly shifted aperture (favoring RIGHT crescent as seen in 6/8 real ROIs)
        has_shift = (torch.rand(b, device=dev) < 0.85).float()
        shift_dir = torch.where(torch.rand(b, device=dev) < 0.78, 1.0, -1.0)
        shift_x = has_shift * shift_dir * ap_rx * self._u(b, 0.14, 0.42)
        shift_y = has_shift * ap_ry * self._u(b, -0.08, 0.08)
        dx2 = xx - (ap_cx + shift_x).view(b, 1, 1)
        dy2 = yy - (ap_cy + shift_y).view(b, 1, 1)
        xr2 = ap_cos * dx2 + ap_sin * dy2
        yr2 = -ap_sin * dx2 + ap_cos * dy2
        r2 = torch.sqrt((xr2 / ap_rx.view(b, 1, 1)) ** 2 + (yr2 / ap_ry.view(b, 1, 1)) ** 2 + 1e-6)
        a2 = torch.sigmoid((1.0 - r2) * 26.0) * torch.exp(-0.10 * (r2 ** 2))

        # True interference only inside overlap A1 ∩ A2; non-overlapping wings are flat crescents!
        overlap = a1 * a2

        # Bull's-eye center inside overlap
        ov_cx = ap_cx + 0.5 * shift_x
        ov_cy = ap_cy + 0.5 * shift_y
        xc_0 = ov_cx + ap_rx * self._u(b, -0.28, 0.28)
        yc_0 = ov_cy + ap_ry * self._u(b, -0.28, 0.28)
        edge_side = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        xc_0 = torch.where(is_ext, ov_cx + edge_side * ap_rx * self._u(b, 0.42, 0.80), xc_0)
        yc_0 = torch.where(is_ext, ov_cy + ap_ry * self._u(b, -0.40, 0.40), yc_0)

        wobble_amp = self._u(b, 0.0, 0.012)
        wobble_amp = torch.where(is_ext, self._u(b, 0.012, 0.050), wobble_amp)

        eff_r = (ap_rx * 0.92).clamp_min(0.32)
        alpha_base = (2.0 * math.pi * n_rings) / (eff_r ** 2)
        ax = alpha_base
        ay = alpha_base / (aspect ** 2)

        # --- 2. Temporal Trajectory & Subframe Integration ---
        phi0 = self._u(b, -math.pi, math.pi)
        sign = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
        speed_rings = self._u(b, 0.015, 0.30)
        is_static = (torch.rand(b, device=dev) < 0.14) & (~is_nyq) & (~is_wo)
        speed_rings = torch.where(is_static, self._u(b, 0.0, 0.012), speed_rings)
        speed_rings = torch.where(is_nyq, self._u(b, 0.30, 0.46), speed_rings)

        wo_sub = torch.rand(b, device=dev)
        speed_rings = torch.where(is_wo & (wo_sub < 0.70), self._u(b, 0.65, 2.4), speed_rings)
        dphi_gt = sign * speed_rings * 2.0 * math.pi
        accel = self._u(b, -0.05, 0.05) * 2.0 * math.pi

        duty = self._u(b, 0.25, 0.72)
        duty = torch.where(is_wo & (wo_sub < 0.70), self._u(b, 0.75, 1.0), duty)

        t_centers = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev, dtype=torch.float32)
        sub_offsets = torch.linspace(-0.5, 0.5, self.subframes, device=dev, dtype=torch.float32)

        # Non-clipping realistic two-beam intensities (smooth sinusoidal bands!)
        i1 = self._u(b, 0.22, 0.36).view(b, 1, 1)
        i2_ratio = self._u(b, 0.35, 0.85).view(b, 1, 1)
        i2 = i1 * i2_ratio
        # Modulation visibility V inside overlap
        vis_mod = self._u(b, 0.32, 0.82).view(b, 1, 1)
        vis_mod = torch.where(is_spk.view(b, 1, 1), self._u(b, 0.10, 0.30).view(b, 1, 1), vis_mod)
        mod_amp = 2.0 * torch.sqrt(i1 * i2) * vis_mod * 0.55  # keeps max <= ~0.85 before soft knee

        # Fine sandy speckle: 85% static + 15% slowly evolving
        spk_strength = self._u(b, 0.05, 0.14).view(b, 1, 1)
        spk_strength = torch.where(is_spk.view(b, 1, 1), self._u(b, 0.14, 0.28).view(b, 1, 1), spk_strength)
        spk_static = self._sandy_speckle(b)

        # Diffuse charcoal scatter glow background (eliminates pitch-black #000000)
        halo_amp = self._u(b, 0.06, 0.18).view(b, 1, 1)
        halo_sig = self._u(b, 0.55, 1.05).view(b, 1, 1)
        bg_halo = halo_amp * torch.exp(-0.5 * ((xx - ap_cx.view(b, 1, 1)) ** 2 + (yy - ap_cy.view(b, 1, 1)) ** 2) / (halo_sig ** 2))
        ambient = self._u(b, 0.02, 0.10).view(b, 1, 1)
        ambient = torch.where(is_wo.view(b, 1, 1), self._u(b, 0.12, 0.28).view(b, 1, 1), ambient)

        # Mild AE gain (no hard 2.5-4.5x sticker-border clipping!)
        ae_gain = self._u(b, 0.85, 1.15)
        ae_gain = torch.where(is_wo & (wo_sub >= 0.85), self._u(b, 1.25, 1.85), ae_gain)
        is_blackout = is_wo & (wo_sub >= 0.70) & (wo_sub < 0.85)

        # Smooth camera motion: 50% static (0.05-0.3px), 50% smooth handheld drift
        is_handheld = torch.rand(b, device=dev) < 0.50
        drift_vx = torch.where(is_handheld, self._u(b, -0.014, 0.014), torch.zeros(b, device=dev))
        drift_vy = torch.where(is_handheld, self._u(b, -0.014, 0.014), torch.zeros(b, device=dev))
        jit_std = torch.where(is_handheld, self._u(b, 0.004, 0.011), self._u(b, 0.0005, 0.0025))
        rot_v = torch.where(is_handheld, self._u(b, -0.005, 0.005), torch.zeros(b, device=dev))
        sc_jit = torch.where(is_handheld, self._u(b, 0.002, 0.010), torch.zeros(b, device=dev))

        frames_raw = torch.zeros(b, 4, h, w, device=dev, dtype=torch.float32)
        quad_gt = torch.zeros(b, 4, h, w, device=dev, dtype=torch.float32)
        mask_f1 = None
        mask_f2 = None

        dc_two_beam = i1 * a1 + i2 * a2

        for fi in range(4):
            tc = t_centers[fi]
            tx = drift_vx * tc + jit_std * torch.randn(b, device=dev)
            ty = drift_vy * tc + jit_std * torch.randn(b, device=dev)
            sc = 1.0 + sc_jit * torch.randn(b, device=dev)
            ang = rot_v * tc + 0.0025 * torch.randn(b, device=dev)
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

            acc_cos = torch.zeros(b, h, w, device=dev, dtype=torch.float32)
            for si in range(self.subframes):
                tau = tc + sub_offsets[si] * duty
                phi_sub = phi0 + dphi_gt * tau + 0.5 * accel * (tau ** 2)
                acc_cos += torch.cos(phi_sub.view(b, 1, 1) - quad_term)
            acc_cos = acc_cos / float(self.subframes)

            # Two-beam interference strictly inside overlap A1 ∩ A2
            img_clean = dc_two_beam + overlap * mod_amp * acc_cos

            # Mild sandy speckle (clamped softly so no black ink-holes)
            spk_dyn = self._sandy_speckle(b, sigma_choices=(0.35, 0.80)).squeeze(1)
            spk_f = 0.85 * spk_static.squeeze(1) + 0.15 * spk_dyn
            img_f = img_clean * (1.0 + spk_strength * spk_f).clamp(0.45, 1.55)
            img_f = img_f + bg_halo * (1.0 + 0.06 * spk_f) + ambient

            # Frame AE flicker + soft camera shoulder roll-off (no razor-sharp hard clipping!)
            frame_ae = ae_gain * (1.0 + self._u(b, -0.035, 0.035))
            img_f = img_f * frame_ae.view(b, 1, 1)
            img_f = img_f + 0.020 * torch.randn_like(img_f)
            img_f = img_f.clamp_min(0.0)
            img_f = torch.tanh(img_f * 1.15) / math.tanh(1.15)
            img_f = torch.where(is_blackout.view(b, 1, 1), 0.015 * torch.rand_like(img_f), img_f)

            # Apply exact same affine transform to image AND dense targets
            img_w = F.grid_sample(img_f.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1)
            frames_raw[:, fi] = img_w

            if fi in (1, 2):
                phi_c_f = phi0 + dphi_gt * tc + 0.5 * accel * (tc ** 2)
                phi_map = phi_c_f.view(b, 1, 1) - quad_term
                sc_pair = torch.stack([torch.sin(phi_map), torch.cos(phi_map)], dim=1)
                sc_w = F.grid_sample(sc_pair, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
                ov_w = F.grid_sample((overlap > 0.25).float().unsqueeze(1), grid, mode="nearest", padding_mode="zeros", align_corners=False)
                if fi == 1:
                    quad_gt[:, 0:2] = sc_w
                    mask_f1 = ov_w
                else:
                    quad_gt[:, 2:4] = sc_w
                    mask_f2 = ov_w

        # Tighter realistic optical PSF blur
        psf_sigma = float(torch.empty(1).uniform_(0.40, 1.05).item())
        frames_raw = _gaussian_blur_2d(frames_raw, psf_sigma)

        # Mild smartphone compression softness (prob 0.25, >= 128 px)
        if torch.rand(1).item() < 0.25:
            ds_size = int(torch.randint(128, 168, (1,)).item())
            ds = F.interpolate(frames_raw, size=(ds_size, ds_size), mode="bilinear", align_corners=False)
            frames_raw = F.interpolate(ds, size=(h, w), mode="bilinear", align_corners=False)

        frames_q = torch.round(frames_raw.clamp(0.0, 1.0) * 255.0) / 255.0
        frames_norm = normalize_roi_torch(frames_q, bg_sigma=24.0, bg_blend=0.35)

        dphi_wrap = torch.atan2(torch.sin(dphi_gt), torch.cos(dphi_gt))
        phys_blur = (torch.abs(dphi_gt) * duty) > (0.92 * math.pi)
        q_gt = (~(is_wo | phys_blur | is_blackout)).float()
        mask_gt = mask_f1 * mask_f2

        return {
            "frames": frames_norm,
            "dphi_gt": dphi_wrap,
            "q_gt": q_gt,
            "quad_gt": quad_gt,
            "mask_gt": mask_gt,
            "meta": {
                "ellipticity": aspect,
                "speed_rings": torch.abs(dphi_gt) / (2.0 * math.pi),
                "slice_id": slice_id,
                "n_rings": n_rings,
                "contrast": vis_mod.squeeze(-1).squeeze(-1),
                "speckle": spk_strength.squeeze(-1).squeeze(-1),
            },
        }


def generate_fixed_val_set(out_path: str, per_slice: int = 400, seed: int = 42, device: str = "cuda") -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    sim = MichelsonSimPhone(img_size=192, subframes=8, device=device)
    all_frames, all_dphi, all_q, all_quad, all_mask = [], [], [], [], []
    all_ell, all_spd, all_sid, all_nr, all_con, all_spk = [], [], [], [], [], []

    bs = 50
    for sname in SLICE_NAMES:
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
            rem -= cur

    payload = {
        "sim_version": "v3_two_beam_helium_audited",
        "slice_names": SLICE_NAMES,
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
        },
    }
    torch.save(payload, out_path)
    return out_path
