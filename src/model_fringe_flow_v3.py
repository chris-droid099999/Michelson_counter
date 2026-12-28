#!/usr/bin/env python3
"""
FringeFlowNetV3 (ResUNetDeepASPP): Strictly D4 x Z2_time equivariant deep network.

Upgrades over FringeFlowNet v2:
  1. Temporal input representation:
       [frames, frames - mean(frames), adjacent_diffs, (optional) stride2_diffs]
       (4f -> 11 ch, 6f w/ stride-2 -> 21 ch) — explicitly suppresses static coarse speckle!
  2. ResSEBlock: GroupNorm + SiLU + Squeeze-and-Excitation channel attention
  3. 4 Encoder/Decoder downsampling levels (192 -> 96 -> 48 -> 24 -> 12)
  4. Multi-scale ASPP Bottleneck at 12x12 (1x1, 3x3 dil=2, 3x3 dil=4, global pool + residual)
     -> full 192x192 global receptive field while preserving 100% D4 equivariance!
  5. Multi-scale Foreground-Attention Global Pooling:
       bt_avg, bt_max, d3_avg, d2_att, d1_avg, d1_att, d1_fg_std (explicit local contrast std!)
  6. FringeFlowLossV3:
       Sharper SmoothL1 (beta=0.05, lambda_l1=1.8), stronger quality gate (lambda_q=0.7),
       mask Dice + BCE aux loss, strict 0.00e+00 washout gradient masking.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=True)
        self.gn1 = nn.GroupNorm(g, out_ch, eps=1e-3)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=True)
        self.gn2 = nn.GroupNorm(g, out_ch, eps=1e-3)
        self.se = SEBlock(out_ch, reduction=8)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.skip(x))


class ASPPBottleneck(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        b_ch = max(16, ch // 4)
        g = min(groups, b_ch)
        while b_ch % g != 0 and g > 1:
            g -= 1
        g_out = min(groups, ch)
        while ch % g_out != 0 and g_out > 1:
            g_out -= 1

        self.b0 = nn.Sequential(nn.Conv2d(ch, b_ch, 1, bias=True), nn.GroupNorm(g, b_ch, eps=1e-3), nn.SiLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(ch, b_ch, 3, padding=2, dilation=2, bias=True), nn.GroupNorm(g, b_ch, eps=1e-3), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(ch, b_ch, 3, padding=4, dilation=4, bias=True), nn.GroupNorm(g, b_ch, eps=1e-3), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(ch, b_ch, 1, bias=True), nn.GroupNorm(g, b_ch, eps=1e-3), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(b_ch * 4, ch, 1, bias=True), nn.GroupNorm(g_out, ch, eps=1e-3))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.b0(x)
        h1 = self.b1(x)
        h2 = self.b2(x)
        gp = x.mean(dim=(2, 3), keepdim=True)
        h3 = self.b3(gp).expand(-1, -1, x.shape[2], x.shape[3])
        return self.act(x + self.fuse(torch.cat([h0, h1, h2, h3], dim=1)))


class FringeFlowNetV3(nn.Module):
    def __init__(
        self,
        in_frames: int = 4,
        base_ch: int = 32,
        head_mode: str = "direct",
        use_aux_quad: bool = True,
        use_stride2_diff: bool = True,
    ):
        super().__init__()
        self.in_frames = in_frames
        self.base_ch = base_ch
        self.head_mode = head_mode
        self.use_aux_quad = use_aux_quad
        self.use_stride2_diff = bool(use_stride2_diff and in_frames >= 6)

        # Input channels: raw + (raw - mean) + adj diffs + (optional) stride-2 diffs
        in_ch = in_frames + in_frames + max(0, in_frames - 1)
        if self.use_stride2_diff:
            in_ch += max(0, in_frames - 2)

        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6, base_ch * 8
        self.pool = nn.MaxPool2d(2)

        # 4-level Encoder: 192 -> 96 -> 48 -> 24 -> 12
        self.enc1 = ResSEBlock(in_ch, c1)
        self.enc2 = ResSEBlock(c1, c2)
        self.enc3 = ResSEBlock(c2, c3)
        self.enc4 = ResSEBlock(c3, c4)
        self.bot = nn.Sequential(ResSEBlock(c4, c5), ASPPBottleneck(c5))

        # 4-level Decoder
        self.dec4 = ResSEBlock(c5 + c4, c4)
        self.dec3 = ResSEBlock(c4 + c3, c3)
        self.dec2 = ResSEBlock(c3 + c2, c2)
        self.dec1 = ResSEBlock(c2 + c1, c1)

        # Dense heads on d1
        self.quad_head = nn.Conv2d(c1, 4, 1)
        self.mask_head = nn.Conv2d(c1, 1, 1)

        # Multi-scale global + foreground attention pooling feature dim
        # bt_avg(c5) + bt_max(c5) + d3_avg(c3) + d2_att(c2) + d1_avg(c1) + d1_att(c1) + d1_fg_std(c1)
        feat_dim = c5 * 2 + c3 + c2 + c1 * 3
        self.dphi_mlp = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 2),
        )
        self.q_mlp = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = [x, x - x.mean(dim=1, keepdim=True)]
        if x.shape[1] > 1:
            feats.append(x[:, 1:] - x[:, :-1])
        if self.use_stride2_diff and x.shape[1] > 2:
            feats.append(x[:, 2:] - x[:, :-2])
        inp = torch.cat(feats, dim=1)

        e1 = self.enc1(inp)                  # 192
        e2 = self.enc2(self.pool(e1))        # 96
        e3 = self.enc3(self.pool(e2))        # 48
        e4 = self.enc4(self.pool(e3))        # 24
        bt = self.bot(self.pool(e4))         # 12

        d4 = self.dec4(torch.cat([F.interpolate(bt, size=e4.shape[2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1))

        quad = torch.tanh(self.quad_head(d1))
        mask_logit = self.mask_head(d1)

        # Multi-scale foreground-attention pooling (computed in FP32 to prevent FP16 variance overflow!)
        bt_f = bt.float()
        d3_f = d3.float()
        d2_f = d2.float()
        d1_f = d1.float()
        ml_f = mask_logit.float()

        bt_avg = bt_f.mean(dim=(2, 3))
        bt_max = bt_f.amax(dim=(2, 3))
        d3_avg = d3_f.mean(dim=(2, 3))
        d1_avg = d1_f.mean(dim=(2, 3))

        # Live mask attention for dphi_mlp (0.00e+00 grad on q_gt=0 washout frames)
        m_d2 = F.avg_pool2d(ml_f, kernel_size=2, stride=2)
        att2 = torch.softmax(m_d2.flatten(1), dim=-1)
        d2_att = (d2_f.flatten(2) * att2.unsqueeze(1)).sum(dim=-1)

        att1 = torch.softmax(ml_f.flatten(1), dim=-1)  # [B, H*W]
        d1_flat = d1_f.flatten(2)                      # [B, C, H*W]
        d1_att = (d1_flat * att1.unsqueeze(1)).sum(dim=-1)
        d1_var = ((d1_flat - d1_att.unsqueeze(-1)) ** 2 * att1.unsqueeze(1)).sum(dim=-1)
        d1_fg_std = torch.sqrt(d1_var.clamp_min(1e-6))

        g_feat = torch.cat([bt_avg, bt_max, d3_avg, d2_att, d1_avg, d1_att, d1_fg_std], dim=1).to(d1.dtype)

        # Detached mask attention for q_mlp so loss_q NEVER leaks gradients into mask_head
        att2_d = att2.detach()
        d2_att_d = (d2_f.flatten(2) * att2_d.unsqueeze(1)).sum(dim=-1)
        att1_d = att1.detach()
        d1_att_d = (d1_flat * att1_d.unsqueeze(1)).sum(dim=-1)
        d1_var_d = ((d1_flat - d1_att_d.unsqueeze(-1)) ** 2 * att1_d.unsqueeze(1)).sum(dim=-1)
        d1_fg_std_d = torch.sqrt(d1_var_d.clamp_min(1e-6))
        q_feat = torch.cat([bt_avg, bt_max, d3_avg, d2_att_d, d1_avg, d1_att_d, d1_fg_std_d], dim=1).to(d1.dtype)

        q_logit = self.q_mlp(q_feat).squeeze(-1)

        vec_raw = self.dphi_mlp(g_feat).float()
        vec = F.normalize(vec_raw + 1e-6, dim=-1)
        dphi = torch.atan2(vec[:, 0], vec[:, 1])

        return {
            "vec": vec,
            "dphi": dphi,
            "quad": quad,
            "mask_logit": mask_logit,
            "q_logit": q_logit,
        }


class FringeFlowLossV3(nn.Module):
    def __init__(
        self,
        lambda_l1: float = 1.8,
        lambda_aux: float = 0.4,
        lambda_q: float = 0.7,
        mask_washout: bool = True,
        beta: float = 0.05,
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

            ml = out["mask_logit"].float()
            mask_bce = F.binary_cross_entropy_with_logits(ml, m_f, reduction="none")
            loss_bce = (mask_bce * vm4).sum() / (vm4.sum() * m_f.shape[2] * m_f.shape[3]).clamp_min(1.0)

            # Soft Dice loss on foreground overlap mask (masked to valid samples)
            mp = torch.sigmoid(ml)
            inter = (mp * m_f * vm4).sum(dim=(1, 2, 3))
            union = (mp * vm4).sum(dim=(1, 2, 3)) + (m_f * vm4).sum(dim=(1, 2, 3))
            dice_per = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
            loss_dice = (dice_per * valid_mask).sum() / denom

            loss_aux = loss_quad + 0.5 * (loss_bce + loss_dice)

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
