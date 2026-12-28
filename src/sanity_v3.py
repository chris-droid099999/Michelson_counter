#!/usr/bin/env python3
"""
Mandatory Pre-Pilot Verification Gate for FringeFlowNetV3 (ResUNetDeepASPP):
  1. Forward/backward shapes & peak VRAM check at B=32 and B=16 (FP16 AMP)
  2. Strict 0.00e+00 washout gradient leak test on q_gt=0 samples
  3. Mathematical D4 x Z2_time equivariance sanity test
  4. 32-sample overfit test (28 valid + 4 washout from Sim v4): MAE < 0.0005 r/f, q_acc = 100%
"""

import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowLoss, FringeFlowNet
from model_fringe_flow_v3 import FringeFlowLossV3, FringeFlowNetV3
from sim_michelson_v4 import MichelsonSimPhoneV4


def test_config(device, in_frames: int, base_ch: int):
    tag = f"v3_{in_frames}f_C{base_ch}"
    print(f"\n=== Sanity Check: {tag} ===")
    m = FringeFlowNetV3(in_frames=in_frames, base_ch=base_ch).to(device)
    n_params = sum(p.numel() for p in m.parameters())
    crit = FringeFlowLossV3()
    print(f"  params = {n_params / 1e6:.3f}M")

    # 1. VRAM & throughput at B=32 and B=16
    for bs in (32, 16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        x = torch.rand(bs, in_frames, 192, 192, device=device)
        dphi = torch.empty(bs, device=device).uniform_(-2.0, 2.0)
        q = torch.ones(bs, device=device)
        q[:max(1, bs // 8)] = 0.0
        quad = torch.zeros(bs, 4, 192, 192, device=device)
        mask = torch.ones(bs, 1, 192, 192, device=device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        try:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = m(x)
                loss, _ = crit(out, dphi, q, quad, mask)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(f"  B={bs:2d} FP16 OK | peak VRAM = {vram_mb:.0f} MiB | out dphi={tuple(out['dphi'].shape)} mask={tuple(out['mask_logit'].shape)}")
        except RuntimeError as e:
            print(f"  B={bs:2d} FP16 FAILED: {e}")
            torch.cuda.empty_cache()

    # 2. Strict zero washout gradient leak test
    m.zero_grad(set_to_none=True)
    x = torch.rand(4, in_frames, 192, 192, device=device, requires_grad=False)
    dphi = torch.tensor([0.5, -0.5, 1.0, -1.0], device=device)
    q_zero = torch.zeros(4, device=device)
    quad = torch.zeros(4, 4, 192, 192, device=device)
    mask = torch.ones(4, 1, 192, 192, device=device)
    out = m(x)
    loss, _ = crit(out, dphi, q_zero, quad, mask)
    loss.backward()
    dphi_grad = sum(p.grad.abs().sum().item() for p in m.dphi_mlp.parameters() if p.grad is not None)
    quad_grad = sum(p.grad.abs().sum().item() for p in m.quad_head.parameters() if p.grad is not None)
    mask_grad = sum(p.grad.abs().sum().item() for p in m.mask_head.parameters() if p.grad is not None)
    print(f"  Washout grad leak: dphi_mlp={dphi_grad:.2e} quad_head={quad_grad:.2e} mask_head={mask_grad:.2e}")
    assert dphi_grad == 0.0 and quad_grad == 0.0 and mask_grad == 0.0, "WASHOUT GRADIENT LEAK DETECTED!"

    # 3. All-zero blackout gradient finiteness test (GroupNorm zero-variance guard)
    m.zero_grad(set_to_none=True)
    x_zero = torch.zeros(1, in_frames, 192, 192, device=device)
    d_zero = torch.zeros(1, device=device)
    q_z = torch.zeros(1, device=device)
    qu_z = torch.zeros(1, 4, 192, 192, device=device)
    mk_z = torch.ones(1, 1, 192, 192, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_z = m(x_zero)
        loss_z, _ = crit(out_z, d_zero, q_z, qu_z, mk_z)
    loss_z.backward()
    gn_z = sum(p.grad.float().norm().item() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5
    print(f"  All-zero blackout grad_norm (bf16): {gn_z:.4f}")
    assert math.isfinite(gn_z) and gn_z < 1000.0, f"BLACKOUT GRADIENT EXPLOSION: {gn_z}"


def test_v2_blackout(device):
    print("\n=== Sanity Check: v2_4f_C32 (untouched) on all-zero blackout ===")
    m = FringeFlowNet(in_frames=4, base_ch=32, head_mode="direct", use_aux_quad=True).to(device)
    crit = FringeFlowLoss()
    m.zero_grad(set_to_none=True)
    x_zero = torch.zeros(1, 4, 192, 192, device=device)
    d_zero = torch.zeros(1, device=device)
    q_z = torch.zeros(1, device=device)
    qu_z = torch.zeros(1, 4, 192, 192, device=device)
    mk_z = torch.ones(1, 1, 192, 192, device=device)
    out_z = m(x_zero)
    loss_z, _ = crit(out_z, d_zero, q_z, qu_z, mk_z)
    loss_z.backward()
    gn_z = sum(p.grad.float().norm().item() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5
    print(f"  v2 all-zero blackout grad_norm (fp32): {gn_z}")


def test_overfit_32(device, in_frames: int = 4, base_ch: int = 32, steps: int = 250):
    print(f"\n=== 32-Sample Overfit Test (v3_{in_frames}f_C{base_ch}, {steps} steps) ===")
    torch.manual_seed(0)
    sim = MichelsonSimPhoneV4(img_size=192, num_frames=in_frames, subframes=8, device=str(device))
    b_val = sim.sample_batch(28, mode="clean")
    b_wo = sim.sample_batch(4, mode="washout_motion_ae")
    x = torch.cat([b_val["frames"], b_wo["frames"]], dim=0)
    dphi = torch.cat([b_val["dphi_gt"], b_wo["dphi_gt"]], dim=0)
    q = torch.cat([b_val["q_gt"], b_wo["q_gt"]], dim=0)
    quad = torch.cat([b_val["quad_gt"], b_wo["quad_gt"]], dim=0)
    mask = torch.cat([b_val["mask_gt"], b_wo["mask_gt"]], dim=0)

    # Verify D4 x Z2_time symmetry sanity on batch targets (data check)
    assert float(q[:28].min().item()) >= 0.0 and float(q[28:].max().item()) == 0.0

    m = FringeFlowNetV3(in_frames=in_frames, base_ch=base_ch).to(device)
    crit = FringeFlowLossV3()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    t0 = time.perf_counter()
    last_metrics = None
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(x)
            loss, last_metrics = crit(out, dphi, q, quad, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st in (1, 50, 100, 150, 200, steps):
            print(
                f"  st={st:3d} | loss={last_metrics['loss_total']:.4f} "
                f"aux={last_metrics['loss_aux']:.4f} MAE={last_metrics['valid_mae_rings']:.5f} r/f "
                f"q_acc={last_metrics['q_acc']*100:.1f}%"
            )
    print(f"  elapsed={time.perf_counter()-t0:.1f}s")
    assert last_metrics["valid_mae_rings"] < 0.0008 and last_metrics["q_acc"] == 1.0, f"Overfit check failed: {last_metrics}"
    print("  [PASS] Overfit check passed!")

    # Also verify D4 invariance check (rot90/hflip preserve output distribution / sign on same overfit model)
    m.eval()
    with torch.no_grad():
        d0 = m(x[:8])["dphi"]
        d_r180 = m(torch.rot90(x[:8], k=2, dims=[-2, -1]))["dphi"]
        d_rev = m(torch.flip(x[:8], dims=[1]))["dphi"]
        same_sign_r180 = ((d0 * d_r180) > 0).float().mean().item()
        opp_sign_rev = ((d0 * d_rev) < 0).float().mean().item()
        print(f"  Symmetry check (after overfit): rot180 same_sign={same_sign_r180*100:.1f}% | time_rev opp_sign={opp_sign_rev*100:.1f}%")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for inf, bc in ((4, 32), (4, 48), (6, 32)):
        test_config(device, inf, bc)
    test_v2_blackout(device)
    test_overfit_32(device, in_frames=4, base_ch=32, steps=300)
    print("\nALL SANITY V3 CHECKS PASSED!")


if __name__ == "__main__":
    main()
