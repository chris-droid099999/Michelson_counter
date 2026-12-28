#!/usr/bin/env python3
"""
2-Stage Physics + SOTA v2 Distillation Trainer for FringeFlowNetV4Nano (4f, 128x128).

Stage A (Physics Pre-Training):
  - 10,000 steps on MichelsonSimPhoneV4 (grid_prob=0.12, grid_bright_prob=0.35),
    downsampled 192->128 with area pooling to match browser Canvas resize.
  - Supervised with FringeFlowLossV3 on (dphi, q_logit, quad, mask).

Stage B (Real-Video Knowledge Distillation):
  - 2,000 steps mixing Sim v4.3 + VideoBalancedRealPool (4 clean dev videos,
    strictly excluding ac1e and all 3 unseen test videos!).
  - Frozen teacher = SOTA_M0_s2r + SOTA_M1_s2r on 192x192 6-frame windows.
  - Loss = L_sup(Sim) + 0.35*L_kd_dphi + 0.25*L_kd_q + 0.20*L_rev + 0.15*L_cyc
    (CRITICAL: L_kd_q anchors q_logit to the frozen teachers so zero q collapse!)
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow_nano import FringeFlowNetV4Nano
from model_fringe_flow_v3 import FringeFlowLossV3, FringeFlowNetV3
from sim_michelson_v4 import MichelsonSimPhoneV4, SLICE_NAMES_V4
from train_fringe_flow_v3 import EMA, compute_auroc, load_real_monitor_batches, save_ckpt
from train_sim2real_v3 import INDEX_PATH, VideoBalancedRealPool

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
TEACHER_M0 = os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M0_s2r_best_ema_light.pt")
TEACHER_M1 = os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M1_s2r_best_ema_light.pt")


def ds128(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=(128, 128), mode="area")


@torch.no_grad()
def evaluate_nano_v4(
    model: nn.Module,
    val_v4: dict,
    device: torch.device,
    amp_dt: torch.dtype,
    bs: int = 40,
) -> Dict:
    model.eval()
    frames_u8 = val_v4["frames_u8"][:, 1:5]  # center 4 of 6 frames
    dphi_gt = val_v4["dphi_gt"]
    q_gt = val_v4["q_gt"]
    sid = val_v4["meta"]["slice_id"]
    n = len(dphi_gt)

    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        x = ds128(x)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            out = model(x)
        dphi_pr[s:s + bs] = out["dphi"].float().cpu()
        q_pr[s:s + bs] = torch.sigmoid(out["q_logit"].float()).cpu()

    err = torch.atan2(torch.sin(dphi_pr - dphi_gt), torch.cos(dphi_pr - dphi_gt)).abs() / (2.0 * math.pi)
    auroc = compute_auroc(q_pr.numpy(), q_gt.numpy())
    pv = (q_pr >= 0.5).float()
    tp = ((pv == 0) & (q_gt == 0)).sum().item()
    fp = ((pv == 0) & (q_gt == 1)).sum().item()
    fn = ((pv == 1) & (q_gt == 0)).sum().item()
    wo_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    ps = {}
    for idx, name in enumerate(SLICE_NAMES_V4):
        m = sid == idx
        if q_gt[m].mean().item() < 0.1:
            ps[name] = {"neg_recall": round(float((q_pr[m] < 0.5).float().mean().item()), 4)}
        else:
            ps[name] = {"mae_rings": round(float(err[m].mean().item()), 5)}
    return {
        "overall_valid_mae": round(float(err[q_gt > 0.5].mean().item()), 5),
        "wo_auroc": round(auroc, 4),
        "washout_f1": round(wo_f1, 4),
        "per_slice": ps,
    }


@torch.no_grad()
def run_real_monitor_nano(model: nn.Module, mon_batches: Dict[str, np.ndarray], device: torch.device, amp_dt: torch.dtype) -> Dict[str, float]:
    model.eval()
    res = {}
    for k, x_np in mon_batches.items():
        x = ds128(torch.from_numpy(x_np).to(device))
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            out = model(x)
        qp = torch.sigmoid(out["q_logit"].float()).cpu().numpy()
        res[f"{k}_v"] = round(float((qp >= 0.5).mean()), 3)
    return res


def load_teacher(ckpt_path: str, base_ch: int, device: torch.device) -> nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = FringeFlowNetV3(in_frames=6, base_ch=base_ch, head_mode="direct", use_aux_quad=True, use_stride2_diff=True).to(device)
    m.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="NANO_V4_C24")
    ap.add_argument("--base-ch", type=int, default=24)
    ap.add_argument("--stage-a-steps", type=int, default=10000)
    ap.add_argument("--stage-b-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--sim-b-bs", type=int, default=16)
    ap.add_argument("--real-b-bs", type=int, default=12)
    ap.add_argument("--lr-a", type=float, default=8e-4)
    ap.add_argument("--lr-b", type=float, default=1.5e-4)
    ap.add_argument("--grid-prob", type=float, default=0.12)
    ap.add_argument("--eval-every-a", type=int, default=2000)
    ap.add_argument("--eval-every-b", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--export-path", default=os.path.join(ROOT_DIR, "deliverables", "realtime_nano", "FringeFlow_Nano_best_ema_light.pt"))
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp_en = device.type == "cuda"
    run_dir = os.path.join(ROOT_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    mon_batches = load_real_monitor_batches(4)
    sim = MichelsonSimPhoneV4(
        img_size=192,
        num_frames=4,
        subframes=8,
        device=str(device),
        grid_prob=args.grid_prob,
        grid_bright_prob=0.35,
    )

    model = FringeFlowNetV4Nano(in_frames=4, base_ch=args.base_ch, use_aux_quad=True).to(device)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_id}] FringeFlowNetV4Nano base_ch={args.base_ch} params={n_tot/1e6:.3f}M amp={amp_dt}", flush=True)
    ema = EMA(model, decay=0.997)
    crit = FringeFlowLossV3()
    save_args = {**vars(args), "arch": "v4_nano", "in_frames": 4, "img_size": 128}
    best_a_path = os.path.join(run_dir, "best_stage_a_ema.pt")
    best_b_path = os.path.join(run_dir, "best_ema.pt")

    # ================= STAGE A: Physics Pre-Training =================
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_a, weight_decay=1e-4)
    warmup_a = min(500, max(50, args.stage_a_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda si: float(si + 1) / float(warmup_a)
        if si < warmup_a
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (si - warmup_a) / max(1, args.stage_a_steps - warmup_a)))),
    )

    best_score_a = 1e9
    t0 = time.perf_counter()
    losses_a = []
    print(f"\n=== Stage A: Physics Pre-Training ({args.stage_a_steps} steps, B={args.batch_size}, grid_prob={args.grid_prob}) ===", flush=True)
    for step in range(1, args.stage_a_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        batch = sim.sample_batch(args.batch_size, mode="mixed")
        x = ds128(batch["frames"])
        quad_ds = ds128(batch["quad_gt"])
        mask_ds = ds128(batch["mask_gt"])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            out = model(x)
            loss, m = crit(out, batch["dphi_gt"], batch["q_gt"], quad_ds, mask_ds, use_aux_quad=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model, step)
        losses_a.append(m["loss_total"])

        if step % 1000 == 0:
            sps = step / max(1e-3, time.perf_counter() - t0)
            print(f"  [A] step {step:05d}/{args.stage_a_steps} | lr={sched.get_last_lr()[0]:.2e} | loss={np.mean(losses_a[-200:]):.4f} | {sps:.2f} step/s", flush=True)

        if step % args.eval_every_a == 0 or step == args.stage_a_steps:
            ev = evaluate_nano_v4(ema.shadow, val_v4, device, amp_dt, bs=32)
            rm = run_real_monitor_nano(ema.shadow, mon_batches, device, amp_dt)
            sc = ev["overall_valid_mae"] + (0.0 if ev["washout_f1"] >= 0.90 else (0.90 - ev["washout_f1"]) * 0.25)
            ps = ev["per_slice"]
            tag = ""
            if sc < best_score_a:
                best_score_a = sc
                save_ckpt(best_a_path, model, ema, opt, sched, step, best_score_a, save_args, save_light=True)
                tag = "  <-- BEST-A"
            print(
                f"  [EVAL-A {step:05d}] V4 MAE={ev['overall_valid_mae']:.5f} "
                f"(ext={ps['extreme_elliptic_edge']['mae_rings']:.4f} spk={ps['heavy_speckle']['mae_rings']:.4f} "
                f"nyq={ps['near_nyquist']['mae_rings']:.4f} wo={ps['washout_motion_ae']['neg_recall']:.3f} "
                f"bur={ps['speckle_buried_uncountable']['neg_recall']:.3f} F1={ev['washout_f1']:.4f}) | "
                f"RM d04e={rm['d04e_v']:.2f} c104={rm['c104_v']:.2f} sag={rm['sag33_v']:.2f} ac1e={rm['ac1e_v']:.2f}{tag}",
                flush=True,
            )
            with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"stage": "A", "step": step, "score": sc, "v4": ev, "real_mon": rm}, ensure_ascii=False) + "\n")

    print(f"[Stage A] Done in {(time.perf_counter()-t0)/60:.1f} min | best_score_a={best_score_a:.5f}", flush=True)

    # ================= STAGE B: Real-Video Knowledge Distillation =================
    if args.stage_b_steps <= 0:
        if args.export_path:
            os.makedirs(os.path.dirname(args.export_path), exist_ok=True)
            shutil.copy2(best_a_path.replace(".pt", "_light.pt"), args.export_path)
        return 0

    ck_a = torch.load(best_a_path, map_location=device, weights_only=False)
    model.load_state_dict(ck_a["ema"])
    ema = EMA(model, decay=0.995)

    print(f"\n=== Stage B: Real-Video KD from SOTA v2 (M0+M1) ({args.stage_b_steps} steps) ===", flush=True)
    t_m0 = load_teacher(TEACHER_M0, 48, device)
    t_m1 = load_teacher(TEACHER_M1, 32, device)
    pool = VideoBalancedRealPool(INDEX_PATH, span=11)  # 11f windows so teachers get 6f!

    opt_b = torch.optim.AdamW(model.parameters(), lr=args.lr_b, weight_decay=1e-4)
    warmup_b = max(40, args.stage_b_steps // 10)
    sched_b = torch.optim.lr_scheduler.LambdaLR(
        opt_b,
        lambda si: float(si + 1) / float(warmup_b)
        if si < warmup_b
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (si - warmup_b) / max(1, args.stage_b_steps - warmup_b)))),
    )

    best_score_b = best_score_a + 0.0005  # allow tiny Sim trade-off for real-video KD gain
    save_ckpt(best_b_path, model, ema, opt_b, sched_b, 0, best_score_a, save_args, save_light=True)
    t_b0 = time.perf_counter()

    def teacher_predict(x6: torch.Tensor):
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
                o0 = t_m0(x6)
                o1 = t_m1(x6)
            v = F.normalize(0.5 * (o0["vec"].float() + o1["vec"].float()) + 1e-8, dim=-1)
            q = 0.5 * (torch.sigmoid(o0["q_logit"].float()) + torch.sigmoid(o1["q_logit"].float()))
        return v, q

    for step in range(1, args.stage_b_steps + 1):
        model.train()
        opt_b.zero_grad(set_to_none=True)

        # 1. Supervised Sim batch
        batch = sim.sample_batch(args.sim_b_bs, mode="mixed")
        x_s = ds128(batch["frames"])
        quad_ds = ds128(batch["quad_gt"])
        mask_ds = ds128(batch["mask_gt"])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            l_sup, _ = crit(model(x_s), batch["dphi_gt"], batch["q_gt"], quad_ds, mask_ds, use_aux_quad=True)
        l_sup.backward()
        del batch, x_s, quad_ds, mask_ds, l_sup

        # 2. Real KD + rev + cyc batch
        real_seq = pool.sample(args.real_b_bs, device)  # [B, 11, 192, 192]
        w23_6 = real_seq[:, [2, 3, 4, 5, 6, 7]]
        w34_6 = real_seq[:, [3, 4, 5, 6, 7, 8]]
        w24_6 = real_seq[:, [0, 2, 4, 6, 8, 10]]

        tv34, tq34 = teacher_predict(w34_6)
        _, tq23 = teacher_predict(w23_6)
        _, tq24 = teacher_predict(w24_6)

        w23_4 = ds128(w23_6[:, 1:5])
        w34_4 = ds128(w34_6[:, 1:5])
        w24_4 = ds128(w24_6[:, 1:5])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            o34 = model(w34_4)
            o34r = model(torch.flip(w34_4, dims=[1]))
            # KD on phase vector (cosine + SmoothL1) where teacher is confident
            sp, cp = o34["vec"][:, 0].float(), o34["vec"][:, 1].float()
            sg, cg = tv34[:, 0], tv34[:, 1]
            cos_e = cp * cg + sp * sg
            err_kd = torch.atan2(sp * cg - cp * sg, cos_e)
            g_kd = (tq34 > 0.65).float()
            if g_kd.sum() >= 1:
                l_kd_dphi = (((1.0 - cos_e) + 1.5 * F.smooth_l1_loss(err_kd, torch.zeros_like(err_kd), beta=0.05, reduction="none")) * g_kd).sum() / g_kd.sum().clamp_min(1.0)
            else:
                l_kd_dphi = torch.tensor(0.0, device=device)

            # Soft BCE anchoring q_logit to frozen teacher (prevents q collapse!)
            l_kd_q = F.binary_cross_entropy_with_logits(o34["q_logit"].float(), tq34.clamp(0.02, 0.98))

            # Time-reversal consistency
            sr, cr = o34r["vec"][:, 0].float(), o34r["vec"][:, 1].float()
            sum_ang = torch.atan2(sp * cr + cp * sr, cp * cr - sp * sr)
            g_rev = (tq34 > 0.80).float()
            l_rev = (F.smooth_l1_loss(sum_ang, torch.zeros_like(sum_ang), beta=0.08, reduction="none") * g_rev).sum() / g_rev.sum().clamp_min(1.0) if g_rev.sum() >= 1 else torch.tensor(0.0, device=device)

            l_b1 = 0.35 * l_kd_dphi + 0.25 * l_kd_q + 0.20 * l_rev
        l_b1.backward()
        del o34, o34r, l_b1, l_kd_dphi, l_kd_q, l_rev

        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            d23 = model(w23_4)["dphi"].float()
            d34 = model(w34_4)["dphi"].float()
            d24 = model(w24_4)["dphi"].float()
            ds = d23 + d34
            g_cyc = ((tq23 > 0.80) & (tq34 > 0.80) & (tq24 > 0.80) & (ds.detach().abs() < 0.85 * math.pi)).float()
            diff = torch.atan2(torch.sin(d24 - ds), torch.cos(d24 - ds))
            l_cyc = (0.15 * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.08, reduction="none") * g_cyc).sum() / g_cyc.sum().clamp_min(1.0) if g_cyc.sum() >= 1 else torch.tensor(0.0, device=device)
        if l_cyc.requires_grad:
            l_cyc.backward()
        del real_seq, w23_6, w34_6, w24_6, w23_4, w34_4, w24_4, d23, d34, d24, l_cyc

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_b.step()
        sched_b.step()
        ema.update(model, step)

        if step % args.eval_every_b == 0 or step == args.stage_b_steps:
            ev = evaluate_nano_v4(ema.shadow, val_v4, device, amp_dt, bs=32)
            rm = run_real_monitor_nano(ema.shadow, mon_batches, device, amp_dt)
            sc = ev["overall_valid_mae"] + (0.0 if ev["washout_f1"] >= 0.90 else (0.90 - ev["washout_f1"]) * 0.25)
            tag = ""
            if sc < best_score_b and ev["washout_f1"] >= 0.90:
                best_score_b = sc
                save_ckpt(best_b_path, model, ema, opt_b, sched_b, step, best_score_b, save_args, save_light=True)
                tag = "  <-- BEST-B"
            print(
                f"  [EVAL-B {step:04d}] V4 MAE={ev['overall_valid_mae']:.5f} F1={ev['washout_f1']:.4f} | "
                f"RM d04e={rm['d04e_v']:.2f} c104={rm['c104_v']:.2f} sag={rm['sag33_v']:.2f} ac1e={rm['ac1e_v']:.2f}{tag}",
                flush=True,
            )
            with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"stage": "B", "step": step, "score": sc, "v4": ev, "real_mon": rm}, ensure_ascii=False) + "\n")

    if args.export_path:
        os.makedirs(os.path.dirname(args.export_path), exist_ok=True)
        shutil.copy2(best_b_path.replace(".pt", "_light.pt"), args.export_path)
        print(f"Exported best Nano EMA -> {args.export_path}", flush=True)
    print(f"[Stage B] Done in {(time.perf_counter()-t_b0)/60:.1f} min | total={(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
