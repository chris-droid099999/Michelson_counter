#!/usr/bin/env python3
"""
Cloud Phase 3b: Anti-Collapse Video-Balanced Cross-Video Sim2Real for FringeFlowNetV3 (4f & 6f).

Fixes all 3 v1 Sim2Real flaws:
  1. Excludes ac1e0da9 (pure speckle-buried video that polluted 44.8% of v1 dev batches).
  2. Video-balanced sampling across the 4 clean/moderate dev videos (0ff7, c104, d04e, SAG33),
     strictly respecting ±60f guard bands and holding out all 3 test_unseen videos.
  3. Frozen pretrained teacher amplitude anchor:
       loss = loss_sup(Sim v4.3) + 0.25 * L_rev + 0.20 * L_cyc + 0.15 * L_amp
     so low-contrast c104 amplitude NEVER damps or collapses!
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow_v3 import FringeFlowLossV3, FringeFlowNetV3
from sim_michelson_v4 import MichelsonSimPhoneV4, SLICE_NAMES_V4
from train_fringe_flow_v3 import EMA, evaluate_val, load_real_monitor_batches, run_real_monitor, save_ckpt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
EXCLUDE_TOKENS = ("ac1e0d", "ac1e0da9")


class VideoBalancedRealPool:
    def __init__(self, index_path: str = INDEX_PATH, span: int = 11):
        with open(index_path, "r", encoding="utf-8") as f:
            info = json.load(f)["videos"]
        self.span = span
        self.arrays: List[np.ndarray] = []
        self.video_windows: List[List[int]] = []
        for fname, v in sorted(info.items()):
            if v["split"] != "dev":
                continue
            if any(tok in fname or tok in v["short_id"] for tok in EXCLUDE_TOKENS):
                print(f"  [Pool] EXCLUDED noisy/buried video: {v['short_id']}")
                continue
            ranges = v["allowed_unlabeled_ranges"]
            if not ranges:
                continue
            arr = np.load(os.path.join(ROI_DIR, v["roi_npy"]))
            with open(os.path.join(ROI_DIR, v["track_json"]), "r", encoding="utf-8") as tf:
                lost = json.load(tf)["is_lost"]
            wins = [t for s, e in ranges for t in range(s, e - span + 2) if not any(lost[t:t + span])]
            if wins:
                self.arrays.append(arr)
                self.video_windows.append(wins)
                print(f"  [Pool] Included {v['short_id']}: {len(wins)} {span}f windows")
        if not self.video_windows:
            raise RuntimeError("No valid windows found for balanced Sim2Real pool!")

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        nv = len(self.arrays)
        batch = np.empty((batch_size, self.span, 192, 192), dtype=np.float32)
        for i in range(batch_size):
            vi = int(np.random.randint(0, nv))
            wins = self.video_windows[vi]
            st = wins[int(np.random.randint(0, len(wins)))]
            batch[i] = self.arrays[vi][st:st + self.span].astype(np.float32) / 255.0
        return torch.from_numpy(batch).to(device)


def compute_s2r_losses(student: nn.Module, teacher: nn.Module, real_seq: torch.Tensor, in_frames: int):
    if in_frames == 6:
        w23 = real_seq[:, [2, 3, 4, 5, 6, 7]]
        w34 = real_seq[:, [3, 4, 5, 6, 7, 8]]
        w24 = real_seq[:, [0, 2, 4, 6, 8, 10]]
    else:
        w23 = real_seq[:, [1, 2, 3, 4]]
        w34 = real_seq[:, [2, 3, 4, 5]]
        w24 = real_seq[:, [0, 2, 4, 6]]

    with torch.no_grad():
        q23 = torch.sigmoid(teacher(w23)["q_logit"].float())
        t34 = teacher(w34)
        q34 = torch.sigmoid(t34["q_logit"].float())
        d34_t = t34["dphi"].float()
        q24 = torch.sigmoid(teacher(w24)["q_logit"].float())

    o23, o34, o24 = student(w23), student(w34), student(w24)
    o34_r = student(torch.flip(w34, dims=[1]))

    sf, cf = o34["vec"][:, 0].float(), o34["vec"][:, 1].float()
    sr, cr = o34_r["vec"][:, 0].float(), o34_r["vec"][:, 1].float()
    sum_ang = torch.atan2(sf * cr + cf * sr, cf * cr - sf * sr)
    g_rev = (q34 > 0.80).float()
    l_rev = (F.smooth_l1_loss(sum_ang, torch.zeros_like(sum_ang), beta=0.08, reduction="none") * g_rev).sum() / g_rev.sum().clamp_min(1.0) if g_rev.sum() >= 1 else torch.tensor(0.0, device=real_seq.device)

    d23, d34, d24 = o23["dphi"].float(), o34["dphi"].float(), o24["dphi"].float()
    d_sum = d23 + d34
    g_cyc = ((q23 > 0.80) & (q34 > 0.80) & (q24 > 0.80) & (d_sum.detach().abs() < 0.85 * math.pi)).float()
    diff = torch.atan2(torch.sin(d24 - d_sum), torch.cos(d24 - d_sum))
    l_cyc = (F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=0.08, reduction="none") * g_cyc).sum() / g_cyc.sum().clamp_min(1.0) if g_cyc.sum() >= 1 else torch.tensor(0.0, device=real_seq.device)

    g_amp = (q34 > 0.85).float()
    l_amp = (F.smooth_l1_loss(d34.abs() - d34_t.abs(), torch.zeros_like(d34), beta=0.05, reduction="none") * g_amp).sum() / g_amp.sum().clamp_min(1.0) if g_amp.sum() >= 1 else torch.tensor(0.0, device=real_seq.device)
    return l_rev, l_cyc, l_amp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--in-frames", type=int, default=6, choices=[4, 6])
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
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

    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    student = FringeFlowNetV3(in_frames=args.in_frames, base_ch=args.base_ch, head_mode="direct", use_aux_quad=True, use_stride2_diff=(args.in_frames >= 6)).to(device)
    student.load_state_dict(ck.get("ema", ck["model"]))
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ema = EMA(student, decay=0.995)
    crit = FringeFlowLossV3()
    sim = MichelsonSimPhoneV4(img_size=192, num_frames=args.in_frames, subframes=8, device=str(device))
    pool = VideoBalancedRealPool(INDEX_PATH, span=(11 if args.in_frames == 6 else 7))
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    mon_batches = load_real_monitor_batches(args.in_frames)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = max(25, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda si: float(si + 1) / float(warmup) if si < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (si - warmup) / max(1, args.steps - warmup)))))

    save_args = {**vars(args), "arch": "v3_deep_aspp"}
    ev0 = evaluate_val(ema.shadow, val_v4, SLICE_NAMES_V4, device, args.in_frames, amp_dt)
    best_score = ev0["overall_valid_mae"]
    save_ckpt(os.path.join(run_dir, "best_ema.pt"), student, ema, opt, sched, 0, best_score, save_args, save_light=True)
    print(f"[{args.run_id}] INIT V4 MAE={best_score:.5f} F1={ev0['washout_f1']:.4f}", flush=True)

    half_b = max(4, args.batch_size // 2)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        real_seq = pool.sample(half_b, device)
        batch = sim.sample_batch(half_b, mode="mixed")
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            l_sup, _ = crit(student(batch["frames"]), batch["dphi_gt"], batch["q_gt"], batch["quad_gt"], batch["mask_gt"], use_aux_quad=True)
            l_rev, l_cyc, l_amp = compute_s2r_losses(student, teacher, real_seq, args.in_frames)
            loss = l_sup + 0.25 * l_rev + 0.20 * l_cyc + 0.15 * l_amp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(student, step)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_val(ema.shadow, val_v4, SLICE_NAMES_V4, device, args.in_frames, amp_dt)
            rm = run_real_monitor(ema.shadow, mon_batches, device, amp_dt)
            ps = ev["per_slice"]
            print(
                f"  [EVAL {step:04d}] V4 MAE={ev['overall_valid_mae']:.5f} "
                f"(ext={ps['extreme_elliptic_edge']['mae_rings']:.4f} spk={ps['heavy_speckle']['mae_rings']:.4f} "
                f"wo={ps['washout_motion_ae']['neg_recall']:.3f} bur={ps['speckle_buried_uncountable']['neg_recall']:.3f} "
                f"F1={ev['washout_f1']:.4f}) | [REAL-MON] d04e={rm['d04e_v']:.2f} c104={rm['c104_v']:.2f} sag33={rm['sag33_v']:.2f} ac1e={rm['ac1e_v']:.2f}",
                flush=True,
            )
            with open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "v4": ev, "real_mon": rm}, ensure_ascii=False) + "\n")
            if ev["overall_valid_mae"] < best_score + 0.0002 and ev["washout_f1"] >= 0.92:
                best_score = ev["overall_valid_mae"]
                save_ckpt(os.path.join(run_dir, "best_ema.pt"), student, ema, opt, sched, step, best_score, save_args, save_light=True)

    print(f"[{args.run_id}] Finished! best_V4_MAE={best_score:.5f} | time={(time.perf_counter()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
