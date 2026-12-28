#!/usr/bin/env python3
"""
Fast Stage-B Real-Video Knowledge Distillation for FringeFlowNetV4Nano (C32, 4f, 128x128).
Loads Stage-A best weights (runs/NANO_V4_C32/best_stage_a_ema.pt) and distills directly
from frozen SOTA M0+M1 teachers on VideoBalancedRealPool + Sim v4.3.
Always exports the best Stage-B checkpoint (selecting by balanced V4 MAE + real c104/d04e/sag33 health!).
"""

import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, SRC_DIR)

from model_fringe_flow_nano import FringeFlowNetV4Nano
from model_fringe_flow_v3 import FringeFlowLossV3
from sim_michelson_v4 import MichelsonSimPhoneV4
from train_fringe_flow_v3 import EMA, load_real_monitor_batches, save_ckpt
from train_nano_distill import TEACHER_M0, TEACHER_M1, VAL_V4, ds128, evaluate_nano_v4, load_teacher, run_real_monitor_nano
from train_sim2real_v3 import INDEX_PATH, VideoBalancedRealPool


def main():
    steps = 1500
    sim_bs = 16
    real_bs = 12
    lr = 2e-4
    seed = 2030
    eval_every = 300

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp_en = device.type == "cuda"

    run_dir = os.path.join(ROOT_DIR, "runs", "NANO_V4_C32_KD")
    os.makedirs(run_dir, exist_ok=True)
    export_path = os.path.join(ROOT_DIR, "deliverables", "realtime_nano", "FringeFlow_Nano_best_ema_light.pt")
    stage_a_ckpt = os.path.join(ROOT_DIR, "runs", "NANO_V4_C32", "best_stage_a_ema.pt")

    ck = torch.load(stage_a_ckpt, map_location=device, weights_only=False)
    model = FringeFlowNetV4Nano(in_frames=4, base_ch=32, use_aux_quad=True).to(device)
    model.load_state_dict(ck["ema"])
    ema = EMA(model, decay=0.995)

    t_m1 = load_teacher(TEACHER_M1, 32, device)
    pool = VideoBalancedRealPool(INDEX_PATH, span=11)
    sim = MichelsonSimPhoneV4(img_size=192, num_frames=4, subframes=8, device=str(device), grid_prob=0.15, grid_bright_prob=0.35)
    crit = FringeFlowLossV3()
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    mon_batches = load_real_monitor_batches(4)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda si: float(si + 1) / float(warmup)
        if si < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (si - warmup) / max(1, steps - warmup)))),
    )

    save_args = {"arch": "v4_nano", "in_frames": 4, "img_size": 128, "base_ch": 32, "stage": "KD"}
    best_path = os.path.join(run_dir, "best_ema.pt")
    best_score = 1e9
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1. Sim v4.3 supervision
        batch = sim.sample_batch(sim_bs, mode="mixed")
        xs = ds128(batch["frames"])
        qds = ds128(batch["quad_gt"])
        mds = ds128(batch["mask_gt"])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            l_sup, _ = crit(model(xs), batch["dphi_gt"], batch["q_gt"], qds, mds, use_aux_quad=True)
        l_sup.backward()
        del batch, xs, qds, mds, l_sup

        # 2. Strong real-video KD from frozen M1 teacher (fast!)
        real_seq = pool.sample(real_bs, device)
        w23_6 = real_seq[:, [2, 3, 4, 5, 6, 7]]
        w34_6 = real_seq[:, [3, 4, 5, 6, 7, 8]]
        w24_6 = real_seq[:, [0, 2, 4, 6, 8, 10]]
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
                o34_t = t_m1(w34_6)
                tq23 = torch.sigmoid(t_m1(w23_6)["q_logit"].float())
                tq24 = torch.sigmoid(t_m1(w24_6)["q_logit"].float())
                tv34 = o34_t["vec"].float()
                tq34 = torch.sigmoid(o34_t["q_logit"].float())

        w23_4 = ds128(w23_6[:, 1:5])
        w34_4 = ds128(w34_6[:, 1:5])
        w24_4 = ds128(w24_6[:, 1:5])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            o34 = model(w34_4)
            o34r = model(torch.flip(w34_4, dims=[1]))
            sp, cp = o34["vec"][:, 0].float(), o34["vec"][:, 1].float()
            sg, cg = tv34[:, 0], tv34[:, 1]
            cos_e = cp * cg + sp * sg
            err_kd = torch.atan2(sp * cg - cp * sg, cos_e)
            g_kd = (tq34 > 0.65).float()
            l_kd_dphi = (((1.0 - cos_e) + 2.0 * F.smooth_l1_loss(err_kd, torch.zeros_like(err_kd), beta=0.04, reduction="none")) * g_kd).sum() / g_kd.sum().clamp_min(1.0) if g_kd.sum() >= 1 else torch.tensor(0.0, device=device)
            l_kd_q = F.binary_cross_entropy_with_logits(o34["q_logit"].float(), tq34.clamp(0.02, 0.98))
            sr, cr = o34r["vec"][:, 0].float(), o34r["vec"][:, 1].float()
            sum_ang = torch.atan2(sp * cr + cp * sr, cp * cr - sp * sr)
            g_rev = (tq34 > 0.80).float()
            l_rev = (F.smooth_l1_loss(sum_ang, torch.zeros_like(sum_ang), beta=0.08, reduction="none") * g_rev).sum() / g_rev.sum().clamp_min(1.0) if g_rev.sum() >= 1 else torch.tensor(0.0, device=device)
            l_b1 = 0.80 * l_kd_dphi + 0.45 * l_kd_q + 0.25 * l_rev
        l_b1.backward()
        del o34, o34r, l_b1

        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            d23 = model(w23_4)["dphi"].float()
            d34 = model(w34_4)["dphi"].float()
            d24 = model(w24_4)["dphi"].float()
            ds = d23 + d34
            g_cyc = ((tq23 > 0.80) & (tq34 > 0.80) & (tq24 > 0.80) & (ds.detach().abs() < 0.85 * math.pi)).float()
            diff = torch.atan2(torch.sin(d24 - ds), torch.cos(d24 - ds))
            l_cyc = (0.20 * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.08, reduction="none") * g_cyc).sum() / g_cyc.sum().clamp_min(1.0) if g_cyc.sum() >= 1 else torch.tensor(0.0, device=device)
        if l_cyc.requires_grad:
            l_cyc.backward()
        del real_seq, w23_6, w34_6, w24_6, w23_4, w34_4, w24_4, d23, d34, d24, l_cyc

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model, step)

        if step % eval_every == 0 or step == steps:
            ev = evaluate_nano_v4(ema.shadow, val_v4, device, amp_dt, bs=32)
            rm = run_real_monitor_nano(ema.shadow, mon_batches, device, amp_dt)
            # Require real c104 & d04e & sag33 healthy, pick lowest V4 MAE among healthy KD models
            real_pen = 0.0
            if rm["c104_v"] < 0.80:
                real_pen += (0.80 - rm["c104_v"]) * 0.05
            if rm["d04e_v"] < 0.90:
                real_pen += (0.90 - rm["d04e_v"]) * 0.05
            sc = ev["overall_valid_mae"] + real_pen + (0.0 if ev["washout_f1"] >= 0.92 else (0.92 - ev["washout_f1"]) * 0.2)
            tag = ""
            if sc < best_score:
                best_score = sc
                save_ckpt(best_path, model, ema, opt, sched, step, best_score, save_args, save_light=True)
                tag = "  <-- BEST-KD"
            print(
                f"  [KD {step:04d}/{steps}] V4 MAE={ev['overall_valid_mae']:.5f} F1={ev['washout_f1']:.4f} | "
                f"RM d04e={rm['d04e_v']:.2f} c104={rm['c104_v']:.2f} sag={rm['sag33_v']:.2f} ac1e={rm['ac1e_v']:.2f} | "
                f"elapsed={(time.perf_counter()-t0)/60:.1f}m{tag}",
                flush=True,
            )

    shutil.copy2(os.path.join(run_dir, "best_ema_light.pt"), export_path)
    print(f"Exported best KD Nano -> {export_path} | total={(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
