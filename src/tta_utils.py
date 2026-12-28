#!/usr/bin/env python3
"""
Exact D4 x Z2_time Test-Time Augmentation (TTA) for FringeFlowNet v2 / v3.

Spatial dihedral group D4 (rotations by 0/90/180/270 deg + optional horizontal flip)
strictly preserves the sign of radial fringe expansion/contraction dphi.
Time reversal (flip along frame axis) strictly negates dphi -> -dphi, so the unit-circle
prediction (sin, cos) is conjugated to (-sin, cos).

Returns:
  - dphi: circularly averaged phase increment [B] (radians)
  - vec: averaged unit vector [B, 2]
  - R_cons: circular resultant length [B] in [0, 1] (1 = perfect agreement)
  - rev_err: exact forward vs time-reversal discrepancy [B] in rings/frame
  - q_prob: averaged quality probability [B]
  - mask_prob: inverse-warped averaged overlap foreground mask [B, 1, H, W]
"""

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_tta_views(tta_mode: str) -> List[Tuple[int, bool, bool]]:
    """Return list of (rot_k, hflip, time_flip)."""
    if tta_mode == "none":
        return [(0, False, False)]
    if tta_mode == "rev":
        return [(0, False, False), (0, False, True)]
    if tta_mode == "d4_4":
        # 4 views: id, rot180, time_rev, rot180+time_rev (fast & balanced)
        return [
            (0, False, False),
            (2, False, False),
            (0, False, True),
            (2, False, True),
        ]
    if tta_mode == "d4_8":
        # Full 4 rotations x 2 time directions
        return [(k, False, tf) for tf in (False, True) for k in range(4)]
    if tta_mode == "d4_16":
        # Full dihedral D4 (8) x Z2_time (2) = 16 views
        return [(k, hf, tf) for tf in (False, True) for hf in (False, True) for k in range(4)]
    raise ValueError(f"Unknown tta_mode: {tta_mode}")


def _apply_view(x: torch.Tensor, k: int, hf: bool, tf: bool) -> torch.Tensor:
    y = x
    if tf:
        y = torch.flip(y, dims=[1])
    if hf:
        y = torch.flip(y, dims=[-1])
    if k % 4 != 0:
        y = torch.rot90(y, k=k, dims=[-2, -1])
    return y


def _invert_spatial(m: torch.Tensor, k: int, hf: bool) -> torch.Tensor:
    y = m
    if k % 4 != 0:
        y = torch.rot90(y, k=(4 - (k % 4)) % 4, dims=[-2, -1])
    if hf:
        y = torch.flip(y, dims=[-1])
    return y


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    x: torch.Tensor,
    tta_mode: str = "d4_4",
    use_amp: bool = True,
    return_mask: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Run model on x [B, T, H, W] with exact D4 x Z2_time TTA.
    All views are stacked along batch dimension when possible for peak GPU throughput.
    """
    views = _get_tta_views(tta_mode)
    b = x.shape[0]
    dev = x.device
    amp_ok = use_amp and (dev.type == "cuda")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    vecs_fwd = []
    vecs_rev = []
    vecs_all = []
    qs_all = []
    masks_all = []

    for k, hf, tf in views:
        xv = _apply_view(x, k, hf, tf)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=amp_ok):
            out = model(xv)
        vec = out["vec"].float()
        if tf:
            # Conjugate: (sin(-dphi), cos(-dphi)) = (-sin, cos)
            vec = torch.stack([-vec[:, 0], vec[:, 1]], dim=-1)
            vecs_rev.append(vec)
        else:
            vecs_fwd.append(vec)
        vecs_all.append(vec)
        qs_all.append(torch.sigmoid(out["q_logit"].float()))
        if return_mask:
            mp = torch.sigmoid(out["mask_logit"].float())
            mp = _invert_spatial(mp, k, hf)
            masks_all.append(mp)

    vec_stack = torch.stack(vecs_all, dim=0)  # [V, B, 2]
    vec_sum = vec_stack.mean(dim=0)           # [B, 2]
    r_cons = torch.linalg.norm(vec_sum, dim=-1).clamp(0.0, 1.0)
    vec_mean = F.normalize(vec_sum + 1e-8, dim=-1)
    dphi = torch.atan2(vec_mean[:, 0], vec_mean[:, 1])
    q_prob = torch.stack(qs_all, dim=0).mean(dim=0)

    if vecs_fwd and vecs_rev:
        vf = F.normalize(torch.stack(vecs_fwd, dim=0).mean(dim=0) + 1e-8, dim=-1)
        vr = F.normalize(torch.stack(vecs_rev, dim=0).mean(dim=0) + 1e-8, dim=-1)
        # Discrepancy between aligned forward & reverse estimates (in rings/frame)
        sin_e = vf[:, 0] * vr[:, 1] - vf[:, 1] * vr[:, 0]
        cos_e = vf[:, 1] * vr[:, 1] + vf[:, 0] * vr[:, 0]
        rev_err = torch.atan2(sin_e, cos_e).abs() / (2.0 * math.pi)
    else:
        rev_err = torch.zeros(b, device=dev, dtype=torch.float32)

    res = {
        "vec": vec_mean,
        "dphi": dphi,
        "R_cons": r_cons,
        "rev_err": rev_err,
        "q_prob": q_prob,
    }
    if return_mask:
        res["mask_prob"] = torch.stack(masks_all, dim=0).mean(dim=0)
    return res
