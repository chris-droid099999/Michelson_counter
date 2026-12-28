#!/usr/bin/env python3
"""
Training script v3 for FringeFlowNet v2 / v3_deep_aspp on Sim v3 / v4.

Features:
  - Supports --arch {v2, v3_deep_aspp}, --sim-version {v3, v4}, --in-frames {4, 6}, --base-ch {32, 48}
  - Supports --grad-accum for identical effective batch size (32) within 8 GB VRAM
  - Fixes PyTorch GradScaler/LR scheduler ordering warning
  - Dual-benchmark evaluation on BOTH Sim-Val v3 and Sim-Val v4-Hard (EMA weights)
  - Composite checkpoint selection on Sim-Val v4-Hard (penalizes if WO_F1 < 0.85)
  - Optional Sim2Real fine-tuning mode (Phase 3 ready)
  - Supports --amp-dtype {fp16, bf16} (RTX 4060 Ada Lovelace supports native bf16!)
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowLoss, FringeFlowNet
from model_fringe_flow_v3 import FringeFlowLossV3, FringeFlowNetV3
from sim_michelson import MichelsonSimPhone, SLICE_NAMES as SLICE_NAMES_V3
from sim_michelson_v4 import MichelsonSimPhoneV4, SLICE_NAMES_V4

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V3 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int = 1000) -> None:
        d_eff = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d_eff).add_(msd[k].detach(), alpha=1.0 - d_eff)
            else:
                v.copy_(msd[k])


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels > 0.5].sum()
    n_p, n_n = float(len(pos)), float(len(neg))
    return float((pos_ranks - n_p * (n_p + 1.0) * 0.5) / (n_p * n_n))


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_data: dict,
    slice_names: list,
    device: torch.device,
    in_frames: int,
    amp_dtype: torch.dtype,
    bs: int = 40,
) -> Dict:
    model.eval()
    frames_u8 = val_data["frames_u8"]
    t_total = frames_u8.shape[1]
    if t_total == 6 and in_frames == 4:
        frames_u8 = frames_u8[:, 1:5]
    elif t_total == 4 and in_frames == 6:
        # Edge-pad symmetric 4f -> 6f for v3 benchmark compatibility
        frames_u8 = torch.cat([frames_u8[:, :1], frames_u8, frames_u8[:, -1:]], dim=1)

    dphi_gt = val_data["dphi_gt"]
    q_gt = val_data["q_gt"]
    sid = val_data["meta"]["slice_id"]
    n = len(dphi_gt)

    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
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

    per_slice = {}
    for idx, name in enumerate(slice_names):
        m = sid == idx
        if q_gt[m].mean().item() < 0.1:
            per_slice[name] = {
                "neg_recall": round(float((q_pr[m] < 0.5).float().mean().item()), 4),
                "mean_q": round(float(q_pr[m].mean().item()), 4),
            }
        else:
            e_s = err[m]
            fast = dphi_gt[m].abs() > (0.04 * 2.0 * math.pi)
            dir_acc = float(((dphi_gt[m][fast] * dphi_pr[m][fast]) > 0).float().mean().item()) if fast.any() else 1.0
            per_slice[name] = {
                "mae_rings": round(float(e_s.mean().item()), 5),
                "acc_005": round(float((e_s <= 0.05).float().mean().item()), 4),
                "dir_acc": round(dir_acc, 4),
                "valid_recall": round(float((q_pr[m] >= 0.5).float().mean().item()), 4),
            }

    valid_all = q_gt > 0.5
    overall_mae = float(err[valid_all].mean().item())
    return {
        "overall_valid_mae": round(overall_mae, 5),
        "washout_auroc": round(auroc, 4),
        "washout_f1": round(wo_f1, 4),
        "per_slice": per_slice,
    }


def save_ckpt(path: str, model: nn.Module, ema: EMA, opt, sched, step: int, best_score: float, args: dict, backup_dir: Optional[str] = None, save_light: bool = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "step": step,
        "best_mae": best_score,
        "args": args,
        "model": model.state_dict(),
        "ema": ema.shadow.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
    }, path)
    if save_light:
        light_path = path.replace(".pt", "_light.pt")
        torch.save({
            "step": step,
            "best_mae": best_score,
            "args": args,
            "ema": ema.shadow.state_dict(),
        }, light_path)
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(backup_dir, f"{args['run_id']}_{os.path.basename(path)}"))


def load_real_monitor_batches(in_frames: int) -> Dict[str, np.ndarray]:
    """Load fixed 60-frame probe windows from 4 key real videos (3 countable + 1 speckle-buried)."""
    roi_dir = os.path.join(ROOT_DIR, "data", "stabilized_rois")
    specs = {
        "d04e": ("d04ef7_8fab7_roi192.npy", 330),
        "c104": ("c10404_8db04_roi192.npy", 240),
        "sag33": ("iwEcAq_G_33A_roi192.npy", 380),
        "ac1e": ("ac1e0d_acfae_roi192.npy", 960),
    }
    offs = [-2, -1, 0, 1] if in_frames == 4 else [-3, -2, -1, 0, 1, 2]
    out = {}
    for k, (fn, s) in specs.items():
        p = os.path.join(roi_dir, fn)
        if not os.path.isfile(p):
            continue
        arr = np.load(p, mmap_mode="r")
        nt = len(arr)
        ts = np.linspace(max(3, s), min(nt - 4, s + 240), 60, dtype=int)
        x = np.stack([arr[[max(0, min(nt - 1, int(t) + o)) for o in offs]].astype(np.float32) / 255.0 for t in ts])
        out[k] = x
    return out


@torch.no_grad()
def run_real_monitor(model: nn.Module, mon_batches: Dict[str, np.ndarray], device: torch.device, amp_dtype: torch.dtype) -> Dict[str, float]:
    model.eval()
    res = {}
    for k, x_np in mon_batches.items():
        x = torch.from_numpy(x_np).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(x)
        qp = torch.sigmoid(out["q_logit"].float()).cpu().numpy()
        res[f"{k}_v"] = round(float((qp >= 0.5).mean()), 3)
        res[f"{k}_q"] = round(float(qp.mean()), 3)
    return res


def build_model(arch: str, in_frames: int, base_ch: int) -> nn.Module:
    if arch == "v2":
        return FringeFlowNet(in_frames=in_frames, base_ch=base_ch, head_mode="direct", use_aux_quad=True)
    if arch == "v3_deep_aspp":
        return FringeFlowNetV3(in_frames=in_frames, base_ch=base_ch, head_mode="direct", use_aux_quad=True, use_stride2_diff=(in_frames >= 6))
    raise ValueError(f"Unknown arch: {arch}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arch", choices=["v2", "v3_deep_aspp"], default="v3_deep_aspp")
    ap.add_argument("--sim-version", choices=["v3", "v4"], default="v4")
    ap.add_argument("--in-frames", type=int, default=4, choices=[4, 6])
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--backup-dir", default=os.path.join(ROOT_DIR, "backups", "checkpoints"))
    ap.add_argument("--real-monitor", action="store_true")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.amp_dtype == "bf16" and device.type == "cuda") else torch.float16
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)

    run_dir = os.path.join(ROOT_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # Optional VAL_V3 (only load when present and evaluating 4-frame model)
    val_v3 = torch.load(VAL_V3, map_location="cpu", weights_only=False) if (os.path.isfile(VAL_V3) and args.in_frames == 4) else None
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    mon_batches = load_real_monitor_batches(args.in_frames) if args.real_monitor else {}

    if args.sim_version == "v4":
        sim = MichelsonSimPhoneV4(img_size=192, num_frames=args.in_frames, subframes=8, device=str(device))
    else:
        assert args.in_frames == 4, "Sim v3 only supports 4 frames"
        sim = MichelsonSimPhone(img_size=192, subframes=8, device=str(device))

    model = build_model(args.arch, args.in_frames, args.base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{args.run_id}] arch={args.arch} sim={args.sim_version} frames={args.in_frames} "
        f"base_ch={args.base_ch} params={n_params/1e6:.3f}M B={args.batch_size}x{args.grad_accum} "
        f"amp={args.amp_dtype} seed={args.seed} steps={args.steps}"
    )

    ema = EMA(model, decay=args.ema_decay)
    criterion = FringeFlowLossV3() if args.arch == "v3_deep_aspp" else FringeFlowLoss(lambda_l1=1.5, lambda_aux=0.4, lambda_q=0.5, mask_washout=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = min(1200, max(100, args.steps // 20))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 1
    best_v4_score = 1e9
    best_v3_mae = 1e9

    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("ema", ck["model"]))
        ema.shadow.load_state_dict(ck.get("ema", ck["model"]))
        print(f"  Loaded init weights from {args.init_ckpt}")

    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"]) + 1
        best_v4_score = float(ck["best_mae"])
        print(f"  Resumed from {args.resume} at step {start_step}")

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    t_start = time.perf_counter()
    running_mae, running_loss = [], []

    for step in range(start_step, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_mae = 0.0

        for _ in range(args.grad_accum):
            batch = sim.sample_batch(args.batch_size, mode="mixed")
            x = batch["frames"]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(x)
                loss, m = criterion(out, batch["dphi_gt"], batch["q_gt"], batch["quad_gt"], batch["mask_gt"], use_aux_quad=True)
                loss_scaled = loss / float(args.grad_accum)
            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            step_loss += m["loss_total"] / float(args.grad_accum)
            step_mae += m["valid_mae_rings"] / float(args.grad_accum)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        ema.update(model, step)
        running_loss.append(step_loss)
        running_mae.append(step_mae)

        if step % 200 == 0 or step == start_step:
            elapsed = time.perf_counter() - t_start
            sps = (step - start_step + 1) / max(1e-3, elapsed)
            avg_mae = float(np.mean(running_mae[-100:]))
            avg_l = float(np.mean(running_loss[-100:]))
            print(
                f"  step {step:05d}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={avg_l:.4f} train_MAE={avg_mae:.4f} r/f | {sps:.2f} step/s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev4 = evaluate_val(ema.shadow, val_v4, SLICE_NAMES_V4, device, args.in_frames, amp_dtype)
            ev3 = evaluate_val(ema.shadow, val_v3, SLICE_NAMES_V3, device, args.in_frames, amp_dtype) if val_v3 is not None else None
            rmon = run_real_monitor(ema.shadow, mon_batches, device, amp_dtype) if mon_batches else None
            rec = {
                "step": step,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "v4": ev4,
                "v3": ev3,
                "real_mon": rmon,
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ps4 = ev4["per_slice"]
            v3_str = f" | V3 MAE={ev3['overall_valid_mae']:.5f} F1={ev3['washout_f1']:.4f}" if ev3 is not None else ""
            rm_str = f" | [REAL-MON] d04e={rmon.get('d04e_v',-1):.2f} c104={rmon.get('c104_v',-1):.2f} sag33={rmon.get('sag33_v',-1):.2f} ac1e={rmon.get('ac1e_v',-1):.2f}" if rmon else ""
            print(
                f"  [EVAL {step:05d}] V4 MAE={ev4['overall_valid_mae']:.5f} "
                f"(ext={ps4['extreme_elliptic_edge']['mae_rings']:.4f} spk={ps4['heavy_speckle']['mae_rings']:.4f} "
                f"nyq={ps4['near_nyquist']['mae_rings']:.4f} brt={ps4['bright_lowres_handheld']['mae_rings']:.4f} | "
                f"wo={ps4['washout_motion_ae']['neg_recall']:.3f} bur={ps4['speckle_buried_uncountable']['neg_recall']:.3f} "
                f"F1={ev4['washout_f1']:.4f}){v3_str}{rm_str}",
                flush=True,
            )
            # Composite score: raw MAE when WO_F1 >= 0.85, else penalize heavily
            v4_score = ev4["overall_valid_mae"] + (0.0 if ev4["washout_f1"] >= 0.85 else (0.85 - ev4["washout_f1"]) * 0.2)
            if v4_score < best_v4_score:
                best_v4_score = v4_score
                save_ckpt(os.path.join(run_dir, "best_ema.pt"), model, ema, opt, sched, step, best_v4_score, vars(args), backup_dir=args.backup_dir, save_light=True)
            if ev3 is not None and ev3["overall_valid_mae"] < best_v3_mae:
                best_v3_mae = ev3["overall_valid_mae"]
                save_ckpt(os.path.join(run_dir, "best_v3_ema.pt"), model, ema, opt, sched, step, best_v3_mae, vars(args), backup_dir=None)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(os.path.join(run_dir, "last.pt"), model, ema, opt, sched, step, best_v4_score, vars(args), backup_dir=None)

    save_ckpt(os.path.join(run_dir, "last.pt"), model, ema, opt, sched, args.steps, best_v4_score, vars(args), backup_dir=args.backup_dir)
    print(f"[{args.run_id}] Finished! best_v4_score={best_v4_score:.5f} best_v3_mae={best_v3_mae:.5f} | time={(time.perf_counter()-t_start)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
