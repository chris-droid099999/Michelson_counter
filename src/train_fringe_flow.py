#!/usr/bin/env python3
"""
Production training script for FringeFlowNet v2 (Option B: base_ch=32).

Supports:
  - Stage 'pretrain': on-the-fly GPU MichelsonSim-Phone v2 supervised training
  - Stage 'sim2real': 1:1 mixed supervised sim anchor + unlabeled real disjoint frames
                      with exact symmetric time-reversal & stride-2 cycle consistency
  - Automatic EMA weights, FP16 AMP, cosine LR + warmup, per-slice evaluation on
    data/sim_val/michelson_sim_val.pt, checkpointing, and backup copies.
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import (
    FringeFlowLoss,
    FringeFlowNet,
    stride2_cycle_loss,
    sym_time_reversal_loss,
)
from sim_michelson import MichelsonSimPhone, SLICE_NAMES

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_VAL = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
DEFAULT_ROI_INDEX = os.path.join(ROOT_DIR, "data", "stabilized_rois", "disjoint_index.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pure NumPy AUROC (labels: 1=valid, 0=washout)."""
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
def evaluate_sim_val(model: nn.Module, val_data: dict, device: torch.device, in_frames: int = 4, bs: int = 50) -> Dict:
    model.eval()
    frames_u8 = val_data["frames_u8"]
    if in_frames == 2:
        frames_u8 = frames_u8[:, 1:3]
    dphi_gt = val_data["dphi_gt"]
    q_gt = val_data["q_gt"]
    sid = val_data["meta"]["slice_id"]

    n = len(dphi_gt)
    dphi_pred = torch.zeros(n, dtype=torch.float32)
    q_prob = torch.zeros(n, dtype=torch.float32)

    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(x)
        dphi_pred[s:s + bs] = out["dphi"].float().cpu()
        q_prob[s:s + bs] = torch.sigmoid(out["q_logit"].float()).cpu()

    err = torch.atan2(torch.sin(dphi_pred - dphi_gt), torch.cos(dphi_pred - dphi_gt)).abs() / (2.0 * math.pi)
    auroc = compute_auroc(q_prob.numpy(), q_gt.numpy())
    pred_valid = (q_prob >= 0.5).float()
    tp = ((pred_valid == 0) & (q_gt == 0)).sum().item()
    fp = ((pred_valid == 0) & (q_gt == 1)).sum().item()
    fn = ((pred_valid == 1) & (q_gt == 0)).sum().item()
    wo_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

    per_slice = {}
    for idx, name in enumerate(SLICE_NAMES):
        m = (sid == idx)
        if name == "washout":
            per_slice[name] = {
                "n": int(m.sum().item()),
                "wo_recall": round(float((q_prob[m] < 0.5).float().mean().item()), 4),
                "mean_q": round(float(q_prob[m].mean().item()), 4),
            }
        else:
            e_s = err[m]
            gt_s = dphi_gt[m]
            pr_s = dphi_pred[m]
            fast = gt_s.abs() > (0.04 * 2.0 * math.pi)
            dir_acc = float(((gt_s[fast] * pr_s[fast]) > 0).float().mean().item()) if fast.any() else 1.0
            per_slice[name] = {
                "n": int(m.sum().item()),
                "mae_rings": round(float(e_s.mean().item()), 5),
                "acc_005": round(float((e_s <= 0.05).float().mean().item()), 4),
                "dir_acc": round(dir_acc, 4),
                "valid_recall": round(float((q_prob[m] >= 0.5).float().mean().item()), 4),
            }

    valid_all = q_gt > 0.5
    overall_mae = float(err[valid_all].mean().item())
    return {
        "overall_valid_mae": round(overall_mae, 5),
        "washout_auroc": round(auroc, 4),
        "washout_f1": round(wo_f1, 4),
        "per_slice": per_slice,
    }


class RealUnlabeledPool:
    """Loads disjoint unlabeled 7-frame windows from allowed ranges of dev (or all) videos."""

    def __init__(self, index_path: str, mode: str = "cross_video"):
        with open(index_path, "r", encoding="utf-8") as f:
            info = json.load(f)["videos"]
        self.arrays: List[np.ndarray] = []
        self.windows: List[tuple] = []  # (arr_idx, start_frame)
        self.mode = mode

        for fname, v in info.items():
            if mode == "cross_video" and v["split"] != "dev":
                continue
            ranges = v["allowed_unlabeled_ranges"]
            if not ranges:
                continue
            arr = np.load(os.path.join(ROI_DIR, v["roi_npy"]))
            a_idx = len(self.arrays)
            self.arrays.append(arr)
            with open(os.path.join(ROI_DIR, v["track_json"]), "r", encoding="utf-8") as tf:
                lost = json.load(tf)["is_lost"]
            for s, e in ranges:
                for t in range(s, e - 6 + 1):
                    if not any(lost[t:t + 7]):
                        self.windows.append((a_idx, t))

        if not self.windows:
            raise RuntimeError(f"No valid 7-frame windows found for mode={mode}")
        print(f"[RealPool] mode={mode} | videos={len(self.arrays)} | 7f_windows={len(self.windows)}")

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        idxs = np.random.randint(0, len(self.windows), size=batch_size)
        batch = np.empty((batch_size, 7, 192, 192), dtype=np.float32)
        for i, wi in enumerate(idxs):
            ai, st = self.windows[int(wi)]
            batch[i] = self.arrays[ai][st:st + 7].astype(np.float32) / 255.0
        return torch.from_numpy(batch).to(device)


def save_ckpt(path: str, model: nn.Module, ema: EMA, opt, sched, step: int, best_mae: float, args: dict, backup_dir: Optional[str] = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "step": step,
        "best_mae": best_mae,
        "args": args,
        "model": model.state_dict(),
        "ema": ema.shadow.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
    }, path)
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        shutil.copy2(path, os.path.join(backup_dir, f"{args['run_id']}_{os.path.basename(path)}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--stage", choices=["pretrain", "sim2real"], default="pretrain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--in-frames", type=int, default=4, choices=[2, 4])
    ap.add_argument("--head-mode", choices=["direct", "phasor", "hybrid"], default="direct")
    ap.add_argument("--no-aux-quad", action="store_true")
    ap.add_argument("--no-washout-mask", action="store_true")
    ap.add_argument("--sim2real-mode", choices=["cross_video", "transductive", "no_anchor"], default="cross_video")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--backup-dir", default=os.path.join(ROOT_DIR, "backups", "checkpoints"))
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(ROOT_DIR, "runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    val_data = torch.load(DEFAULT_VAL, map_location="cpu", weights_only=False)
    sim = MichelsonSimPhone(img_size=192, subframes=8, device=str(device))

    model = FringeFlowNet(
        in_frames=args.in_frames,
        base_ch=args.base_ch,
        head_mode=args.head_mode,
        use_aux_quad=(not args.no_aux_quad),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.run_id}] stage={args.stage} head={args.head_mode} frames={args.in_frames} base_ch={args.base_ch} params={n_params/1e6:.3f}M aux={not args.no_aux_quad} wo_mask={not args.no_washout_mask}")

    ema = EMA(model, decay=0.999)
    criterion = FringeFlowLoss(
        lambda_l1=1.5,
        lambda_aux=0.0 if args.no_aux_quad else 0.4,
        lambda_q=0.5,
        mask_washout=(not args.no_washout_mask),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = min(1000, max(50, args.steps // 20))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step = 1
    best_mae = 1e9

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
        best_mae = float(ck["best_mae"])
        print(f"  Resumed from {args.resume} at step {start_step}")

    real_pool = None
    if args.stage == "sim2real":
        pool_mode = "cross_video" if args.sim2real_mode in ("cross_video", "no_anchor") else "transductive"
        real_pool = RealUnlabeledPool(DEFAULT_ROI_INDEX, mode=pool_mode)

    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    t_start = time.perf_counter()
    running_mae = []
    running_loss = []

    for step in range(start_step, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            if args.stage == "pretrain":
                batch = sim.sample_batch(args.batch_size, mode="mixed")
                x = batch["frames"][:, 1:3] if args.in_frames == 2 else batch["frames"]
                out = model(x)
                loss, m = criterion(
                    out, batch["dphi_gt"], batch["q_gt"],
                    batch["quad_gt"], batch["mask_gt"],
                    use_aux_quad=(not args.no_aux_quad),
                )
            else:
                # Sim2Real fine-tuning
                real_7 = real_pool.sample(args.batch_size // 2, device)
                real_4 = real_7[:, 1:5]
                loss_rev = sym_time_reversal_loss(model, real_4)
                loss_cyc = stride2_cycle_loss(model, real_7)
                if args.sim2real_mode == "no_anchor":
                    loss = 0.25 * loss_rev + 0.20 * loss_cyc
                    m = {"loss_total": float(loss.item()), "valid_mae_rings": 0.0, "q_acc": 0.0}
                else:
                    batch = sim.sample_batch(args.batch_size // 2, mode="mixed")
                    x = batch["frames"]
                    out = model(x)
                    loss_sup, m = criterion(
                        out, batch["dphi_gt"], batch["q_gt"],
                        batch["quad_gt"], batch["mask_gt"],
                        use_aux_quad=(not args.no_aux_quad),
                    )
                    loss = loss_sup + 0.25 * loss_rev + 0.20 * loss_cyc
                    m["loss_rev"] = float(loss_rev.item())
                    m["loss_cyc"] = float(loss_cyc.item())

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(model)

        running_mae.append(m["valid_mae_rings"])
        running_loss.append(m["loss_total"])

        if step % 100 == 0 or step == start_step:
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
            ev = evaluate_sim_val(ema.shadow, val_data, device, in_frames=args.in_frames)
            ev["step"] = step
            ev["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(ev, ensure_ascii=False) + "\n")

            ps = ev["per_slice"]
            print(
                f"  [EVAL {step:05d}] overall_MAE={ev['overall_valid_mae']:.5f} | "
                f"clean={ps['clean']['mae_rings']:.4f} ext={ps['extreme_elliptic_edge']['mae_rings']:.4f} "
                f"spk={ps['heavy_speckle']['mae_rings']:.4f} nyq={ps['near_nyquist']['mae_rings']:.4f} | "
                f"WO_AUROC={ev['washout_auroc']:.4f} WO_F1={ev['washout_f1']:.4f}",
                flush=True,
            )
            if ev["overall_valid_mae"] < best_mae:
                best_mae = ev["overall_valid_mae"]
                save_ckpt(os.path.join(run_dir, "best_ema.pt"), model, ema, opt, sched, step, best_mae, vars(args), backup_dir=args.backup_dir)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(os.path.join(run_dir, "last.pt"), model, ema, opt, sched, step, best_mae, vars(args), backup_dir=None)

    # Always backup final last.pt
    save_ckpt(os.path.join(run_dir, "last.pt"), model, ema, opt, sched, args.steps, best_mae, vars(args), backup_dir=args.backup_dir)
    print(f"[{args.run_id}] Finished! best_overall_MAE={best_mae:.5f} | total_time={(time.perf_counter()-t_start)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
