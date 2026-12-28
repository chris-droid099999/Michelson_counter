#!/usr/bin/env python3
"""
Fine-tune SOTA v2 heterogeneous FringeFlowNetV3 models (M0 6f C48, M1 6f C32, M2 4f C32)
with physically realistic static millimeter grid & crosshair reticle augmentation +
anti-collapse video-balanced Sim2Real anchor (frozen SOTA v2 teacher).

Uses memory-safe split backward (Sim backward first, Real backward second) so even
M0 (6f, C=48, 10.3M params) trains smoothly within 8 GB VRAM on RTX 4060.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow_v3 import FringeFlowLossV3, FringeFlowNetV3
from sim_michelson_v4 import MichelsonSimPhoneV4, SLICE_NAMES_GRID, SLICE_NAMES_V4
from train_fringe_flow_v3 import EMA, evaluate_val, load_real_monitor_batches, run_real_monitor, save_ckpt
from train_sim2real_v3 import INDEX_PATH, VideoBalancedRealPool

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
VAL_GRID = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_grid_hard.pt")


def compute_s2r_backward(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    real_seq: torch.Tensor,
    in_frames: int,
    amp_dt: torch.dtype,
    device: torch.device,
) -> float:
    """Memory-safe split S2R backward: separates L_rev+L_amp (2 graphs) from L_cyc (3 graphs)."""
    if in_frames == 6:
        w23 = real_seq[:, [2, 3, 4, 5, 6, 7]]
        w34 = real_seq[:, [3, 4, 5, 6, 7, 8]]
        w24 = real_seq[:, [0, 2, 4, 6, 8, 10]]
    else:
        w23 = real_seq[:, [1, 2, 3, 4]]
        w34 = real_seq[:, [2, 3, 4, 5]]
        w24 = real_seq[:, [0, 2, 4, 6]]

    amp_en = device.type == "cuda"
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            q23 = torch.sigmoid(teacher(w23)["q_logit"].float())
            t34 = teacher(w34)
            q34 = torch.sigmoid(t34["q_logit"].float())
            d34_t = t34["dphi"].float()
            q24 = torch.sigmoid(teacher(w24)["q_logit"].float())

    # Graph group 1: L_rev + L_amp (only w34 and flip(w34) alive)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
        o34 = student(w34)
        o34_r = student(torch.flip(w34, dims=[1]))
        sf, cf = o34["vec"][:, 0].float(), o34["vec"][:, 1].float()
        sr, cr = o34_r["vec"][:, 0].float(), o34_r["vec"][:, 1].float()
        sum_ang = torch.atan2(sf * cr + cf * sr, cf * cr - sf * sr)
        g_rev = (q34 > 0.80).float()
        if g_rev.sum() >= 1:
            l_rev = (F.smooth_l1_loss(sum_ang, torch.zeros_like(sum_ang), beta=0.08, reduction="none") * g_rev).sum() / g_rev.sum().clamp_min(1.0)
        else:
            l_rev = torch.tensor(0.0, device=device)
        d34_1 = o34["dphi"].float()
        g_amp = (q34 > 0.85).float()
        if g_amp.sum() >= 1:
            l_amp = (F.smooth_l1_loss(d34_1.abs() - d34_t.abs(), torch.zeros_like(d34_1), beta=0.05, reduction="none") * g_amp).sum() / g_amp.sum().clamp_min(1.0)
        else:
            l_amp = torch.tensor(0.0, device=device)
        l_g1 = 0.25 * l_rev + 0.15 * l_amp
    if l_g1.requires_grad:
        l_g1.backward()
    val_g1 = float(l_g1.detach().item())
    del o34, o34_r, sf, cf, sr, cr, sum_ang, d34_1, l_rev, l_amp, l_g1

    # Graph group 2: L_cyc (w23, w34, w24)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
        d23 = student(w23)["dphi"].float()
        d34 = student(w34)["dphi"].float()
        d24 = student(w24)["dphi"].float()
        d_sum = d23 + d34
        g_cyc = ((q23 > 0.80) & (q34 > 0.80) & (q24 > 0.80) & (d_sum.detach().abs() < 0.85 * math.pi)).float()
        if g_cyc.sum() >= 1:
            diff = torch.atan2(torch.sin(d24 - d_sum), torch.cos(d24 - d_sum))
            l_cyc = (F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.08, reduction="none") * g_cyc).sum() / g_cyc.sum().clamp_min(1.0)
        else:
            l_cyc = torch.tensor(0.0, device=device)
        l_g2 = 0.20 * l_cyc
    if l_g2.requires_grad:
        l_g2.backward()
    val_g2 = float(l_g2.detach().item())
    del d23, d34, d24, d_sum, l_cyc, l_g2, q23, q34, q24, d34_t, w23, w34, w24
    return val_g1 + val_g2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--export-path", default="")
    ap.add_argument("--in-frames", type=int, default=6, choices=[4, 6])
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--sim-bs", type=int, default=12)
    ap.add_argument("--real-bs", type=int, default=6)
    ap.add_argument("--grid-prob", type=float, default=0.45)
    ap.add_argument("--grid-bright-prob", type=float, default=0.45)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--eval-every", type=int, default=400)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    run_dir = os.path.join(ROOT_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    student = FringeFlowNetV3(
        in_frames=args.in_frames,
        base_ch=args.base_ch,
        head_mode="direct",
        use_aux_quad=True,
        use_stride2_diff=(args.in_frames >= 6),
    ).to(device)
    student.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])

    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ema = EMA(student, decay=args.ema_decay)
    crit = FringeFlowLossV3()
    sim = MichelsonSimPhoneV4(
        img_size=192,
        num_frames=args.in_frames,
        subframes=8,
        device=str(device),
        grid_prob=args.grid_prob,
        grid_bright_prob=args.grid_bright_prob,
    )
    pool = VideoBalancedRealPool(INDEX_PATH, span=(11 if args.in_frames == 6 else 7))
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    val_grid = torch.load(VAL_GRID, map_location="cpu", weights_only=False)
    mon_batches = load_real_monitor_batches(args.in_frames)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(40, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda si: float(si + 1) / float(warmup)
        if si < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (si - warmup) / max(1, args.steps - warmup)))),
    )

    save_args = {**vars(args), "arch": "v3_deep_aspp"}

    if device.type == "cuda":
        torch.cuda.empty_cache()
    ev0_v4 = evaluate_val(ema.shadow, val_v4, SLICE_NAMES_V4, device, args.in_frames, amp_dt, bs=16)
    ev0_gr = evaluate_val(ema.shadow, val_grid, SLICE_NAMES_GRID, device, args.in_frames, amp_dt, bs=16)
    rm0 = run_real_monitor(ema.shadow, mon_batches, device, amp_dt)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    init_v4_mae = ev0_v4["overall_valid_mae"]
    init_gr_mae = ev0_gr["overall_valid_mae"]

    def composite_score(ev_v4, ev_gr):
        s = 0.5 * ev_v4["overall_valid_mae"] + 0.5 * ev_gr["overall_valid_mae"]
        if ev_v4["washout_f1"] < 0.95:
            s += (0.95 - ev_v4["washout_f1"]) * 0.25
        if ev_gr["washout_f1"] < 0.90:
            s += (0.90 - ev_gr["washout_f1"]) * 0.20
        if ev_v4["overall_valid_mae"] > init_v4_mae + 0.0012:
            s += (ev_v4["overall_valid_mae"] - (init_v4_mae + 0.0012)) * 5.0
        return s

    best_score = composite_score(ev0_v4, ev0_gr)
    best_step = 0
    best_path = os.path.join(run_dir, "best_ema.pt")
    save_ckpt(best_path, student, ema, opt, sched, 0, best_score, save_args, save_light=True)
    ps0_g = ev0_gr["per_slice"]
    print(
        f"[{args.run_id}] INIT | V4 MAE={init_v4_mae:.5f} F1={ev0_v4['washout_f1']:.4f} | "
        f"GRID MAE={init_gr_mae:.5f} (brt={ps0_g['grid_bright_low_contrast']['mae_rings']:.4f}, "
        f"tilt={ps0_g['grid_tilted_elliptic_speckle']['mae_rings']:.4f}, "
        f"ch={ps0_g['crosshair_reticle_ticks']['mae_rings']:.4f}, "
        f"unc_rec={ps0_g['grid_uncountable_buried']['neg_recall']:.3f}, F1={ev0_gr['washout_f1']:.4f}) | "
        f"score={best_score:.5f} | RM d04e={rm0['d04e_v']:.2f} c104={rm0['c104_v']:.2f} sag={rm0['sag33_v']:.2f} ac1e={rm0['ac1e_v']:.2f}",
        flush=True,
    )

    with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf:
        mf.write(json.dumps({"step": 0, "score": best_score, "v4": ev0_v4, "grid": ev0_gr, "real_mon": rm0}, ensure_ascii=False) + "\n")

    t0 = time.perf_counter()
    log_sup, log_s2r = [], []
    for step in range(1, args.steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)

        # 1. Supervised Sim batch (with grid/crosshair aug) backward FIRST to keep VRAM low
        batch = sim.sample_batch(args.sim_bs, mode="mixed")
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            l_sup, _ = crit(
                student(batch["frames"]),
                batch["dphi_gt"],
                batch["q_gt"],
                batch["quad_gt"],
                batch["mask_gt"],
                use_aux_quad=True,
            )
        l_sup.backward()
        log_sup.append(float(l_sup.detach().item()))
        del batch, l_sup

        # 2. Memory-safe split Anti-collapse Real backward SECOND
        real_seq = pool.sample(args.real_bs, device)
        s2r_val = compute_s2r_backward(student, teacher, real_seq, args.in_frames, amp_dt, device)
        log_s2r.append(s2r_val)
        del real_seq

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(student, step)

        if step % 200 == 0:
            sps = step / max(1e-3, time.perf_counter() - t0)
            print(
                f"  [{args.run_id}] step {step:04d}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"sup={np.mean(log_sup[-100:]):.4f} s2r={np.mean(log_s2r[-100:]):.4f} | {sps:.2f} step/s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            ev_v4 = evaluate_val(ema.shadow, val_v4, SLICE_NAMES_V4, device, args.in_frames, amp_dt, bs=16)
            ev_gr = evaluate_val(ema.shadow, val_grid, SLICE_NAMES_GRID, device, args.in_frames, amp_dt, bs=16)
            rm = run_real_monitor(ema.shadow, mon_batches, device, amp_dt)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sc = composite_score(ev_v4, ev_gr)
            ps_g = ev_gr["per_slice"]
            tag = ""
            if sc < best_score:
                best_score = sc
                best_step = step
                save_ckpt(best_path, student, ema, opt, sched, step, best_score, save_args, save_light=True)
                tag = "  <-- BEST"
            print(
                f"  [EVAL {step:04d}] V4 MAE={ev_v4['overall_valid_mae']:.5f} F1={ev_v4['washout_f1']:.4f} | "
                f"GRID MAE={ev_gr['overall_valid_mae']:.5f} (brt={ps_g['grid_bright_low_contrast']['mae_rings']:.4f}, "
                f"tilt={ps_g['grid_tilted_elliptic_speckle']['mae_rings']:.4f}, "
                f"ch={ps_g['crosshair_reticle_ticks']['mae_rings']:.4f}, "
                f"unc_rec={ps_g['grid_uncountable_buried']['neg_recall']:.3f}, F1={ev_gr['washout_f1']:.4f}) | "
                f"score={sc:.5f} | RM d04e={rm['d04e_v']:.2f} c104={rm['c104_v']:.2f} sag={rm['sag33_v']:.2f} ac1e={rm['ac1e_v']:.2f}{tag}",
                flush=True,
            )
            with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "score": sc, "v4": ev_v4, "grid": ev_gr, "real_mon": rm}, ensure_ascii=False) + "\n")

    if args.export_path:
        os.makedirs(os.path.dirname(args.export_path), exist_ok=True)
        shutil.copy2(os.path.join(run_dir, "best_ema_light.pt"), args.export_path)
        print(f"  Exported best light EMA (step={best_step}) -> {args.export_path}", flush=True)

    print(
        f"[{args.run_id}] Done! best_step={best_step} best_score={best_score:.5f} | "
        f"elapsed={(time.perf_counter()-t0)/60:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
