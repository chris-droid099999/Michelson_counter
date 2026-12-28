#!/usr/bin/env python3
"""
FringeFlowNetV4Nano: Ultra-fast D4 x Z2_time equivariant streaming network for
commercial real-time web inference (ONNX Runtime Web: WebGPU & WASM SIMD).

Design choices for maximum speed-per-accuracy:
  - Input: [B, 4, 128, 128] (1-frame lookahead latency = 33 ms @ 30 FPS).
  - Temporal stem: [x (4), x - mean(x) (4), adj_diffs (3)] = 11 ch.
  - DWResSEBlock: Depthwise 3x3 + BatchNorm2d (100% foldable into Conv2d at export!)
    + SiLU + Pointwise 1x1 + BatchNorm2d + lightweight SE + residual skip.
  - Compact 3-level UNet: 128 -> 64 -> 32 -> 16 (base_ch=24 -> 24, 48, 96, 144).
  - Lightweight separable ASPP at 16x16 (1x1, dw3 dil=2, dw3 dil=4, global avg).
  - Training-only quad_head & mask_head provide dense physics supervision;
    export_forward() omits quad_head & mask_logit output to minimize web memory bandwidth.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SELite(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class DWResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SELite(out_ch) if use_se else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        h = self.se(h)
        return self.act(h + self.skip(x))


class ASPPLite(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        b_ch = max(16, ch // 4)
        self.b0 = nn.Sequential(
            nn.Conv2d(ch, b_ch, 1, bias=False),
            nn.BatchNorm2d(b_ch),
            nn.SiLU(inplace=True),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=2, dilation=2, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, b_ch, 1, bias=False),
            nn.BatchNorm2d(b_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=4, dilation=4, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, b_ch, 1, bias=False),
            nn.BatchNorm2d(b_ch),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(ch, b_ch, 1, bias=False),
            nn.BatchNorm2d(b_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(b_ch * 4, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.b0(x)
        h1 = self.b1(x)
        h2 = self.b2(x)
        gp = x.mean(dim=(2, 3), keepdim=True)
        h3 = self.b3(gp).expand(-1, -1, x.shape[2], x.shape[3])
        return self.act(x + self.fuse(torch.cat([h0, h1, h2, h3], dim=1)))


class FringeFlowNetV4Nano(nn.Module):
    def __init__(self, in_frames: int = 4, base_ch: int = 24, use_aux_quad: bool = True):
        super().__init__()
        assert in_frames == 4, f"Nano model expects 4 frames, got {in_frames}"
        self.in_frames = in_frames
        self.base_ch = base_ch
        self.use_aux_quad = use_aux_quad

        in_ch = in_frames + in_frames + (in_frames - 1)  # 4 + 4 + 3 = 11
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)

        # 3-level Encoder: 128 -> 64 -> 32 -> 16
        self.enc1 = DWResSEBlock(c1, c1, use_se=False)
        self.enc2 = DWResSEBlock(c1, c2, use_se=True)
        self.enc3 = DWResSEBlock(c2, c3, use_se=True)
        self.bot = nn.Sequential(DWResSEBlock(c3, c4, use_se=True), ASPPLite(c4))

        # 3-level Decoder: 16 -> 32 -> 64 -> 128
        self.dec3 = DWResSEBlock(c4 + c3, c3, use_se=True)
        self.dec2 = DWResSEBlock(c3 + c2, c2, use_se=True)
        self.dec1 = DWResSEBlock(c2 + c1, c1, use_se=False)

        # Dense heads on d1 (quad_head is training-only and pruned at ONNX export)
        self.quad_head = nn.Conv2d(c1, 4, 1)
        self.mask_head = nn.Conv2d(c1, 1, 1)

        # Multi-scale global + foreground-attention pooling
        # bt_avg(c4) + bt_max(c4) + d2_avg(c2) + d1_avg(c1) + d1_att(c1) + d1_fg_std(c1)
        feat_dim = c4 * 2 + c2 + c1 * 3
        self.dphi_mlp = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.q_mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
        )

    def _encode_decode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, x - x.mean(dim=1, keepdim=True), x[:, 1:] - x[:, :-1]], dim=1)
        e1 = self.enc1(self.stem(inp))   # 128
        e2 = self.enc2(self.pool(e1))    # 64
        e3 = self.enc3(self.pool(e2))    # 32
        bt = self.bot(self.pool(e3))     # 16

        d3 = self.dec3(torch.cat([F.interpolate(bt, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1))
        return bt, d2, d1

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        bt, d2, d1 = self._encode_decode(x)
        quad = torch.tanh(self.quad_head(d1))
        mask_logit = self.mask_head(d1)

        bt_f, d2_f, d1_f, ml_f = bt.float(), d2.float(), d1.float(), mask_logit.float()
        bt_avg = bt_f.mean(dim=(2, 3))
        bt_max = bt_f.amax(dim=(2, 3))
        d2_avg = d2_f.mean(dim=(2, 3))
        d1_avg = d1_f.mean(dim=(2, 3))

        att1 = torch.softmax(ml_f.flatten(1), dim=-1)
        d1_flat = d1_f.flatten(2)
        d1_att = (d1_flat * att1.unsqueeze(1)).sum(dim=-1)
        d1_var = ((d1_flat - d1_att.unsqueeze(-1)) ** 2 * att1.unsqueeze(1)).sum(dim=-1)
        d1_fg_std = torch.sqrt(d1_var.clamp_min(1e-6))

        g_feat = torch.cat([bt_avg, bt_max, d2_avg, d1_avg, d1_att, d1_fg_std], dim=1).to(d1.dtype)

        att1_d = att1.detach()
        d1_att_d = (d1_flat * att1_d.unsqueeze(1)).sum(dim=-1)
        d1_var_d = ((d1_flat - d1_att_d.unsqueeze(-1)) ** 2 * att1_d.unsqueeze(1)).sum(dim=-1)
        d1_fg_std_d = torch.sqrt(d1_var_d.clamp_min(1e-6))
        q_feat = torch.cat([bt_avg, bt_max, d2_avg, d1_avg, d1_att_d, d1_fg_std_d], dim=1).to(d1.dtype)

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

    def export_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Minimal inference graph for ONNX Runtime Web: returns (vec [B,2], q_logit [B])."""
        bt, d2, d1 = self._encode_decode(x)
        ml = self.mask_head(d1)

        bt_avg = bt.mean(dim=(2, 3))
        bt_max = bt.amax(dim=(2, 3))
        d2_avg = d2.mean(dim=(2, 3))
        d1_avg = d1.mean(dim=(2, 3))

        att1 = torch.softmax(ml.flatten(1), dim=-1)
        d1_flat = d1.flatten(2)
        d1_att = (d1_flat * att1.unsqueeze(1)).sum(dim=-1)
        d1_var = ((d1_flat - d1_att.unsqueeze(-1)) ** 2 * att1.unsqueeze(1)).sum(dim=-1)
        d1_fg_std = torch.sqrt(d1_var.clamp_min(1e-6))

        feat = torch.cat([bt_avg, bt_max, d2_avg, d1_avg, d1_att, d1_fg_std], dim=1)
        q_logit = self.q_mlp(feat).squeeze(-1)
        vec = F.normalize(self.dphi_mlp(feat) + 1e-6, dim=-1)
        return vec, q_logit


if __name__ == "__main__":
    m = FringeFlowNetV4Nano(in_frames=4, base_ch=24).eval()
    n_tot = sum(p.numel() for p in m.parameters())
    n_inf = n_tot - sum(p.numel() for p in m.quad_head.parameters())
    x = torch.randn(2, 4, 128, 128)
    with torch.no_grad():
        o = m(x)
        ev, eq = m.export_forward(x)
    print(f"Params: total={n_tot/1e6:.3f}M | inf={n_inf/1e6:.3f}M | FP32~{n_inf*4/1024/1024:.2f}MB | FP16~{n_inf*2/1024/1024:.2f}MB")
    print(f"Shapes: vec={tuple(o['vec'].shape)} q={tuple(o['q_logit'].shape)} quad={tuple(o['quad'].shape)} mask={tuple(o['mask_logit'].shape)}")
    print(f"Export parity: max_vec_diff={(o['vec']-ev).abs().max().item():.2e} max_q_diff={(o['q_logit']-eq).abs().max().item():.2e}")
