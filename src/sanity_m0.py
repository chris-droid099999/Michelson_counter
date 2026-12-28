#!/usr/bin/env python3
"""
Milestone M0 v2 Sanity Suite (R001 + R002):
  - Regenerates MichelsonSim-Val v2 (2,000 samples, real-calibrated)
  - Compares Real vs Sim v2 ROI stats (spot_frac, frame_diff, sobel_grad)
  - Exports scratch side-by-side contact sheet for Gemini Helium visual realism audit
  - Verifies FringeFlowNet v2 params, washout-mask zero-gradient invariance, and 400-step overfit
"""

import glob
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowLoss, FringeFlowNet
from sim_michelson import MichelsonSimPhone, SLICE_NAMES, generate_fixed_val_set

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_PATH = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
OUT_JSON = os.path.join(ROOT_DIR, "results", "m0_sanity_v2.json")
SCRATCH_SHEET = r"C:\Users\Luzhe Ding\.gemini\antigravity\brain\9d4c3d2c-c9a4-4227-bdcf-c6bed3008712\scratch\sim_vs_real_v2.png"


def roi_stats(arr_4f: np.ndarray):
    means = arr_4f.mean(axis=(1, 2, 3))
    diffs = np.abs(arr_4f[:, 2] - arr_4f[:, 1]).mean(axis=(1, 2))
    grads, sfracs = [], []
    for k in range(min(len(arr_4f), 150)):
        im = arr_4f[k, 1]
        sfracs.append(float((im > 0.25).mean()))
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
        grads.append(float(np.hypot(gx, gy).mean()))
    return {
        "mean": round(float(means.mean()), 3),
        "spot_frac": round(float(np.mean(sfracs)), 3),
        "frame_diff": round(float(diffs.mean()), 4),
        "sobel_grad": round(float(np.mean(grads)), 4),
    }


def make_contact_sheet(val: dict):
    os.makedirs(os.path.dirname(SCRATCH_SHEET), exist_ok=True)
    tile = 192
    # 4 rows x 4 cols: top 2 rows = 8 real ROIs, bottom 2 rows = 8 sim v2 ROIs
    canvas = np.full((4 * tile + 60, 4 * tile, 3), 18, dtype=np.uint8)
    cv2.putText(canvas, "TOP 2 ROWS: REAL STABILIZED ROIs (green-excess norm)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 140), 1, cv2.LINE_AA)

    real_paths = sorted(glob.glob(os.path.join(ROI_DIR, "*_roi192.npy")))[:8]
    for i, rp in enumerate(real_paths):
        a = np.load(rp, mmap_mode="r")
        im = a[min(len(a) - 1, len(a) // 3)]
        r, c = divmod(i, 4)
        y0, x0 = 30 + r * tile, c * tile
        bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        tag = os.path.basename(rp)[:12]
        cv2.putText(bgr, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
        canvas[y0:y0 + tile, x0:x0 + tile] = bgr

    y_mid = 30 + 2 * tile
    cv2.putText(canvas, "BOTTOM 2 ROWS: MICHELSONSIM-PHONE V2 (5 slices)", (10, y_mid + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 210, 255), 1, cv2.LINE_AA)
    sid = val["meta"]["slice_id"].numpy()
    pick_slices = [0, 0, 1, 1, 2, 2, 3, 4]
    used = {}
    for i, sidx in enumerate(pick_slices):
        idxs = np.where(sid == sidx)[0]
        cnt = used.get(sidx, 0)
        used[sidx] = cnt + 1
        im = val["frames_u8"][idxs[cnt * 13]].numpy()[1]
        r, c = divmod(i, 4)
        y0, x0 = y_mid + 30 + r * tile, c * tile
        bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        tag = SLICE_NAMES[sidx][:14]
        cv2.putText(bgr, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 220, 255), 1, cv2.LINE_AA)
        canvas[y0:y0 + tile, x0:x0 + tile] = bgr

    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    buf.tofile(SCRATCH_SHEET)
    print(f"  Saved Helium visual audit sheet: {SCRATCH_SHEET}")


def main() -> int:
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    print("=== [R001 v2] Generating real-calibrated MichelsonSim-Val ===")
    sim = MichelsonSimPhone(img_size=192, subframes=8, device=device)
    for _ in range(5):
        _ = sim.sample_batch(32, mode="mixed")
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = sim.sample_batch(32, mode="mixed")
    if device == "cuda":
        torch.cuda.synchronize()
    ms_sim = (time.perf_counter() - t0) * 1000.0 / 20
    print(f"  Sim v2 batch latency (B=32): {ms_sim:.2f} ms")

    generate_fixed_val_set(VAL_PATH, per_slice=400, seed=42, device=device)
    val = torch.load(VAL_PATH, map_location="cpu", weights_only=False)
    sid = val["meta"]["slice_id"].numpy()

    print("\n--- Sim v2 vs Real ROI Stats ---")
    sim_stats = {}
    for i, name in enumerate(SLICE_NAMES):
        arr = val["frames_u8"][sid == i].numpy().astype(np.float32) / 255.0
        st = roi_stats(arr[:150])
        sim_stats[name] = st
        print(f"  SIM  {name:22s} | mean={st['mean']:.3f} spot={st['spot_frac']:.2f} diff={st['frame_diff']:.4f} grad={st['sobel_grad']:.4f}")

    real_stats = {}
    for p in sorted(glob.glob(os.path.join(ROI_DIR, "*_roi192.npy"))):
        a = np.load(p, mmap_mode="r")
        idxs = np.linspace(10, len(a) - 15, 80, dtype=int)
        seq = np.stack([a[idx - 1:idx + 3] for idx in idxs], axis=0).astype(np.float32) / 255.0
        st = roi_stats(seq)
        real_stats[os.path.basename(p)] = st
        print(f"  REAL {os.path.basename(p):22s} | mean={st['mean']:.3f} spot={st['spot_frac']:.2f} diff={st['frame_diff']:.4f} grad={st['sobel_grad']:.4f}")

    make_contact_sheet(val)

    print("\n=== [R002 v2] FringeFlowNet v2 Washout Mask & 400-Step Overfit ===")
    torch.manual_seed(0)
    if device == "cuda":
        torch.cuda.manual_seed_all(0)
        torch.cuda.reset_peak_memory_stats()

    model = FringeFlowNet(in_frames=4, base_ch=32, head_mode="direct", use_aux_quad=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  FringeFlowNet v2 (base_ch=32, 7ch+AttPool) params: {n_params/1e6:.3f} M")

    b_val = sim.sample_batch(28, mode="clean")
    b_wo = sim.sample_batch(4, mode="washout")
    frames = torch.cat([b_val["frames"], b_wo["frames"]], dim=0)
    dphi_gt = torch.cat([b_val["dphi_gt"], b_wo["dphi_gt"]], dim=0)
    q_gt = torch.cat([torch.ones(28, device=device), torch.zeros(4, device=device)], dim=0)
    quad_gt = torch.cat([b_val["quad_gt"], b_wo["quad_gt"]], dim=0)
    mask_gt = torch.cat([b_val["mask_gt"], b_wo["mask_gt"]], dim=0)

    crit = FringeFlowLoss(lambda_l1=1.5, lambda_aux=0.4, lambda_q=0.5, mask_washout=True)
    model.eval()
    with torch.no_grad():
        out_c = model(frames)
        l1, _ = crit(out_c, dphi_gt, q_gt, quad_gt, mask_gt)
        dp = dphi_gt.clone()
        dp[28:] += 1.5
        l2, _ = crit(out_c, dp, q_gt, quad_gt, mask_gt)
        mask_diff = abs(float(l1.item() - l2.item()))
    print(f"  Washout mask invariance diff = {mask_diff:.2e}")
    assert mask_diff == 0.0

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.perf_counter()
    final_m = {}
    for step in range(1, 401):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            out = model(frames)
            loss, metrics = crit(out, dphi_gt, q_gt, quad_gt, mask_gt)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        final_m = metrics
        if step in (1, 100, 250, 400):
            print(f"  step {step:03d}/400: tot={metrics['loss_total']:.4f} ang={metrics['loss_ang']:.4f} l1={metrics['loss_l1']:.4f} q={metrics['loss_q']:.4f} aux={metrics['loss_aux']:.4f} | MAE={metrics['valid_mae_rings']:.5f} r/f | q_acc={metrics['q_acc']*100:.1f}%")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
    print(f"  Done in {time.perf_counter()-t0:.1f}s | peak_VRAM={peak_vram:.1f} MB")
    assert final_m["q_acc"] == 1.0
    assert final_m["valid_mae_rings"] < 0.015, f"MAE too high: {final_m['valid_mae_rings']}"

    report = {
        "sim_version": "v2_real_calibrated",
        "batch_ms_b32": round(ms_sim, 2),
        "n_params": int(n_params),
        "peak_vram_mb": round(peak_vram, 1),
        "washout_mask_loss_diff": mask_diff,
        "final_overfit_metrics": {k: round(v, 6) for k, v in final_m.items()},
        "sim_stats": sim_stats,
        "real_stats": real_stats,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  Saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
