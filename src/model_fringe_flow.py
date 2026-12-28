#!/usr/bin/env python3
"""
FringeFlowNet v2: Symmetric 4-frame ResUNet-Tiny (Option B: base_ch=32) with:
  - Explicit temporal-difference input channels [I_0..I_{T-1}, dI_0..dI_{T-2}]
    (cancels static coarse laser speckle while keeping exact time-reversal symmetry)
  - Foreground attention pooling via softmax(mask_logit) on decoder features
  - Unit-circle global head (direct), differentiable complex phasor head (phasor),
    or fused hybrid head (hybrid)
  - Washout/quality gate head with strict zero-gradient loss masking
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class FringeFlowNet(nn.Module):
    def __init__(
        self,
        in_frames: int = 4,
        base_ch: int = 32,
        head_mode: str = "direct",
        use_aux_quad: bool = True,
    ):
        super().__init__()
        self.in_frames = in_frames
        self.head_mode = head_mode
        self.use_aux_quad = use_aux_quad

        in_ch = in_frames + max(0, in_frames - 1)  # frames + temporal diffs = 7 for 4f, 3 for 2f
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        # Encoder
        self.enc1 = ResBlock(in_ch, c1)
        self.enc2 = ResBlock(c1, c2)
        self.enc3 = ResBlock(c2, c3)
        self.bot = ResBlock(c3, c4)
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.dec3 = ResBlock(c4 + c3, c3)
        self.dec2 = ResBlock(c3 + c2, c2)
        self.dec1 = ResBlock(c2 + c1, c1)

        # Dense heads
        self.quad_head = nn.Conv2d(c1, 4, 1)
        self.mask_head = nn.Conv2d(c1, 1, 1)
        self.weight_head = nn.Conv2d(c1, 1, 1)

        # Global summary: bottleneck avg + bottleneck max + decoder avg + foreground attention avg
        feat_dim = c4 * 2 + c1 * 2
        self.dphi_mlp = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 2),
        )
        self.q_mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Temporal differences cancel static coarse speckle directly
        if x.shape[1] > 1:
            diffs = x[:, 1:] - x[:, :-1]
            inp = torch.cat([x, diffs], dim=1)
        else:
            inp = x

        e1 = self.enc1(inp)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bt = self.bot(self.pool(e3))

        d3 = self.dec3(torch.cat([F.interpolate(bt, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1))

        # Dense aux heads
        quad = torch.tanh(self.quad_head(d1))    # [B, 4, H, W]
        mask_logit = self.mask_head(d1)          # [B, 1, H, W]

        # Global + foreground attention pooling (prevents black background dilution)
        bt_avg = bt.mean(dim=(2, 3))
        bt_max = bt.amax(dim=(2, 3))
        d1_avg = d1.mean(dim=(2, 3))
        att = torch.softmax(mask_logit.flatten(1), dim=-1)  # [B, H*W]
        d1_att = (d1.flatten(2) * att.unsqueeze(1)).sum(dim=-1)  # [B, c1]
        g_feat = torch.cat([bt_avg, bt_max, d1_avg, d1_att], dim=1)

        q_logit = self.q_mlp(g_feat).squeeze(-1)

        # Direct global unit-circle vector
        vec_raw = self.dphi_mlp(g_feat)
        vec_dir = F.normalize(vec_raw + 1e-6, dim=-1)

        # Physics complex-conjugate phasor head: z = sum w * Z2 * conj(Z1)
        if self.head_mode in ("phasor", "hybrid"):
            s1, c1p, s2, c2p = quad[:, 0], quad[:, 1], quad[:, 2], quad[:, 3]
            re = c2p * c1p + s2 * s1
            im = s2 * c1p - c2p * s1
            w_logits = (self.weight_head(d1) + mask_logit.detach()).flatten(1)
            w = torch.softmax(w_logits, dim=-1).view(-1, x.shape[2], x.shape[3])
            p_re = (w * re).sum(dim=(1, 2))
            p_im = (w * im).sum(dim=(1, 2))
            vec_phy = F.normalize(torch.stack([p_im, p_re], dim=-1) + 1e-6, dim=-1)
        else:
            vec_phy = vec_dir

        if self.head_mode == "direct":
            vec = vec_dir
        elif self.head_mode == "phasor":
            vec = vec_phy
        elif self.head_mode == "hybrid":
            vec = F.normalize(0.5 * (vec_dir + vec_phy) + 1e-6, dim=-1)
        else:
            raise ValueError(f"Unknown head_mode: {self.head_mode}")

        dphi = torch.atan2(vec[:, 0], vec[:, 1])

        return {
            "vec": vec,
            "dphi": dphi,
            "quad": quad,
            "mask_logit": mask_logit,
            "q_logit": q_logit,
        }


class FringeFlowLoss(nn.Module):
    def __init__(
        self,
        lambda_l1: float = 1.5,
        lambda_aux: float = 0.4,
        lambda_q: float = 0.5,
        mask_washout: bool = True,
        beta: float = 0.1,
    ):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_aux = lambda_aux
        self.lambda_q = lambda_q
        self.mask_washout = mask_washout
        self.beta = beta

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        dphi_gt: torch.Tensor,
        q_gt: torch.Tensor,
        quad_gt: Optional[torch.Tensor] = None,
        mask_gt: Optional[torch.Tensor] = None,
        use_aux_quad: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        vec = out["vec"].float()
        q_logit = out["q_logit"].float()
        dphi_gt = dphi_gt.float()
        q_gt = q_gt.float()

        s_p, c_p = vec[:, 0], vec[:, 1]
        s_g, c_g = torch.sin(dphi_gt), torch.cos(dphi_gt)
        sin_e = s_p * c_g - c_p * s_g
        cos_e = c_p * c_g + s_p * s_g
        err = torch.atan2(sin_e, cos_e)

        loss_ang_per = 1.0 - cos_e
        loss_l1_per = F.smooth_l1_loss(err, torch.zeros_like(err), beta=self.beta, reduction="none")

        valid_mask = (q_gt > 0.5).float() if self.mask_washout else torch.ones_like(q_gt)
        denom = valid_mask.sum().clamp_min(1.0)

        loss_ang = (loss_ang_per * valid_mask).sum() / denom
        loss_l1 = (loss_l1_per * valid_mask).sum() / denom

        loss_q = F.binary_cross_entropy_with_logits(q_logit, q_gt)

        loss_aux = torch.tensor(0.0, device=vec.device)
        if use_aux_quad and quad_gt is not None and mask_gt is not None:
            vm4 = valid_mask.view(-1, 1, 1, 1)
            m_f = mask_gt.float()
            quad_err = F.smooth_l1_loss(out["quad"].float(), quad_gt.float(), beta=0.1, reduction="none")
            w_pix = vm4 * (0.05 + 0.95 * m_f)
            loss_quad = (quad_err * w_pix).sum() / (w_pix.sum() * 4.0).clamp_min(1.0)

            mask_bce = F.binary_cross_entropy_with_logits(out["mask_logit"].float(), m_f, reduction="none")
            loss_mask = (mask_bce * vm4).sum() / (vm4.sum() * m_f.shape[2] * m_f.shape[3]).clamp_min(1.0)
            loss_aux = loss_quad + 0.5 * loss_mask

        total = loss_ang + self.lambda_l1 * loss_l1 + self.lambda_q * loss_q + self.lambda_aux * loss_aux

        with torch.no_grad():
            n_val = (q_gt > 0.5).sum().item()
            if n_val > 0:
                valid_mae_rings = (err.abs() * (q_gt > 0.5).float()).sum().item() / (n_val * 2.0 * math.pi)
            else:
                valid_mae_rings = 0.0
            q_acc = ((torch.sigmoid(q_logit) > 0.5).float() == (q_gt > 0.5).float()).float().mean().item()

        metrics = {
            "loss_total": float(total.item()),
            "loss_ang": float(loss_ang.item()),
            "loss_l1": float(loss_l1.item()),
            "loss_q": float(loss_q.item()),
            "loss_aux": float(loss_aux.item()),
            "valid_mae_rings": float(valid_mae_rings),
            "q_acc": float(q_acc),
        }
        return total, metrics


def sym_time_reversal_loss(model: FringeFlowNet, frames_4: torch.Tensor) -> torch.Tensor:
    out_fwd = model(frames_4)
    out_rev = model(torch.flip(frames_4, dims=[1]))
    s_f, c_f = out_fwd["vec"][:, 0], out_fwd["vec"][:, 1]
    s_r, c_r = out_rev["vec"][:, 0], out_rev["vec"][:, 1]
    s_sum = s_f * c_r + c_f * s_r
    c_sum = c_f * c_r - s_f * s_r
    sum_ang = torch.atan2(s_sum, c_sum)
    gate = (torch.sigmoid(out_fwd["q_logit"]).detach() > 0.7).float()
    if gate.sum() < 1.0:
        return torch.tensor(0.0, device=frames_4.device)
    return (F.smooth_l1_loss(sum_ang, torch.zeros_like(sum_ang), beta=0.1, reduction="none") * gate).sum() / gate.sum()


def stride2_cycle_loss(model: FringeFlowNet, frames_7: torch.Tensor) -> torch.Tensor:
    w23 = frames_7[:, [1, 2, 3, 4]]
    w34 = frames_7[:, [2, 3, 4, 5]]
    w24 = frames_7[:, [0, 2, 4, 6]]

    o23 = model(w23)
    o34 = model(w34)
    o24 = model(w24)

    d23, d34, d24 = o23["dphi"], o34["dphi"], o24["dphi"]
    d_sum = d23 + d34
    q_gate = (
        (torch.sigmoid(o23["q_logit"]).detach() > 0.7)
        & (torch.sigmoid(o34["q_logit"]).detach() > 0.7)
        & (torch.sigmoid(o24["q_logit"]).detach() > 0.7)
        & (d_sum.detach().abs() < 0.85 * math.pi)
    ).float()
    if q_gate.sum() < 1.0:
        return torch.tensor(0.0, device=frames_7.device)

    diff = torch.atan2(torch.sin(d24 - d_sum), torch.cos(d24 - d_sum))
    return (F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.1, reduction="none") * q_gate).sum() / q_gate.sum()
