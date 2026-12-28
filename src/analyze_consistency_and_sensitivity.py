#!/usr/bin/env python3
"""
Step 1 & B4/B5 analysis script:
  1. Real-video label-free self-consistency audit (time-reversal + stride-2 cycle)
     comparing R005_direct_15k vs R014_sim2real_best vs R014_sim2real_last.
  2. B4 sensitivity sweep on data/sim_val/michelson_sim_val.pt (error vs speed,
     ellipticity, speckle strength) + publication-ready matplotlib figure.
  3. B5 clean-ideal centered circular generalization check (400 synthetic samples).
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet
from preprocess import normalize_roi_torch
from sim_michelson import _gaussian_blur_2d

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
VAL_PATH = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def load_model(ckpt_path: str, device: torch.device) -> FringeFlowNet:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    m = FringeFlowNet(
        in_frames=int(a.get("in_frames", 4)),
        base_ch=int(a.get("base_ch", 32)),
        head_mode=str(a.get("head_mode", "direct")),
        use_aux_quad=(not bool(a.get("no_aux_quad", False))),
    ).to(device)
    m.load_state_dict(ck.get("ema", ck["model"]))
    m.eval()
    return m


@torch.no_grad()
def eval_real_consistency(model: FringeFlowNet, manifest: List[Dict], index: Dict, device: torch.device, max_windows_per_clip: int = 80) -> Dict:
    roi_cache, trk_cache = {}, {}
    rev_dev, rev_unseen = [], []
    cyc_dev, cyc_unseen = [], []

    for entry in manifest:
        if entry["category"] in ("demo", "uncountable_alert"):
            continue
        sv = entry["source_video"]
        info = index[sv]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, info["roi_npy"]))
            with open(os.path.join(ROI_DIR, info["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)

        arr = roi_cache[sv]
        lost = trk_cache[sv]["is_lost"]
        s = int(entry["orig_count_start_frame"]) + 3
        e = int(entry["orig_count_end_frame"]) - 3
        if e <= s:
            continue
        ts = np.linspace(s, e, min(max_windows_per_clip, e - s + 1), dtype=int)
        ts = [int(t) for t in ts if t - 3 >= 0 and t + 3 < len(arr) and not any(lost[t - 3:t + 4])]
        if not ts:
            continue

        x7 = np.stack([arr[t - 3:t + 4].astype(np.float32) / 255.0 for t in ts], axis=0)
        x7_t = torch.from_numpy(x7).to(device)
        w23 = x7_t[:, [1, 2, 3, 4]]
        w34 = x7_t[:, [2, 3, 4, 5]]
        w24 = x7_t[:, [0, 2, 4, 6]]
        w34_rev = torch.flip(w34, dims=[1])

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            o23 = model(w23)
            o34 = model(w34)
            o24 = model(w24)
            o34r = model(w34_rev)

        d23 = o23["dphi"].float().cpu().numpy()
        d34 = o34["dphi"].float().cpu().numpy()
        d24 = o24["dphi"].float().cpu().numpy()
        d34r = o34r["dphi"].float().cpu().numpy()
        q_ok = (
            (torch.sigmoid(o23["q_logit"].float()).cpu().numpy() > 0.7)
            & (torch.sigmoid(o34["q_logit"].float()).cpu().numpy() > 0.7)
            & (torch.sigmoid(o24["q_logit"].float()).cpu().numpy() > 0.7)
        )

        # Time-reversal residual in rings/frame
        rev_e = np.abs(np.arctan2(np.sin(d34 + d34r), np.cos(d34 + d34r))) / (2.0 * math.pi)
        # Stride-2 cycle residual (gated to non-aliasing |d23+d34| < 0.85*pi)
        d_sum = d23 + d34
        cyc_mask = q_ok & (np.abs(d_sum) < 0.85 * math.pi)
        cyc_e = np.abs(np.arctan2(np.sin(d24 - d_sum), np.cos(d24 - d_sum))) / (2.0 * math.pi)

        if info["split"] == "dev":
            rev_dev.extend(rev_e.tolist())
            if cyc_mask.any():
                cyc_dev.extend(cyc_e[cyc_mask].tolist())
        else:
            rev_unseen.extend(rev_e.tolist())
            if cyc_mask.any():
                cyc_unseen.extend(cyc_e[cyc_mask].tolist())

    return {
        "rev_all": round(float(np.mean(rev_dev + rev_unseen)), 5),
        "rev_dev": round(float(np.mean(rev_dev)), 5),
        "rev_unseen3": round(float(np.mean(rev_unseen)), 5),
        "cyc_all": round(float(np.mean(cyc_dev + cyc_unseen)), 5),
        "cyc_dev": round(float(np.mean(cyc_dev)), 5),
        "cyc_unseen3": round(float(np.mean(cyc_unseen)), 5),
    }


@torch.no_grad()
def run_b4_sensitivity(model: FringeFlowNet, device: torch.device) -> Dict:
    val = torch.load(VAL_PATH, map_location="cpu", weights_only=False)
    frames_u8 = val["frames_u8"]
    dphi_gt = val["dphi_gt"]
    q_gt = val["q_gt"]
    meta = val["meta"]

    n = len(dphi_gt)
    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    for s in range(0, n, 50):
        x = frames_u8[s:s + 50].to(device, dtype=torch.float32) / 255.0
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(x)
        dphi_pr[s:s + 50] = out["dphi"].float().cpu()
        q_pr[s:s + 50] = torch.sigmoid(out["q_logit"].float()).cpu()

    err = (torch.atan2(torch.sin(dphi_pr - dphi_gt), torch.cos(dphi_pr - dphi_gt)).abs() / (2.0 * math.pi)).numpy()
    valid = (q_gt.numpy() > 0.5)
    spd = meta["speed_rings"].numpy()
    ell = meta["ellipticity"].numpy()
    spk = meta["speckle"].numpy()
    q_np = q_pr.numpy()

    def binned_stats(x, edges, mask=None):
        out = []
        m_base = np.ones_like(x, dtype=bool) if mask is None else mask
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = m_base & (x >= lo) & (x < hi)
            if m.sum() == 0:
                continue
            out.append({
                "lo": round(float(lo), 3),
                "hi": round(float(hi), 3),
                "center": round(float(0.5 * (lo + hi)), 3),
                "n": int(m.sum()),
                "mae_rings": round(float(err[m].mean()), 5),
                "p90_rings": round(float(np.percentile(err[m], 90)), 5),
                "mean_q": round(float(q_np[m].mean()), 4),
            })
        return out

    res = {
        "vs_speed_rings_valid": binned_stats(spd, [0.0, 0.05, 0.12, 0.20, 0.30, 0.40, 0.50], mask=valid),
        "vs_speed_rings_all_q": binned_stats(spd, [0.0, 0.10, 0.25, 0.40, 0.55, 1.0, 2.5], mask=None),
        "vs_ellipticity": binned_stats(ell, [1.0, 1.25, 1.50, 1.75, 2.00, 2.25], mask=valid),
        "vs_speckle": binned_stats(spk, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], mask=valid),
    }

    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), dpi=160)
    plt.style.use("default")

    def plot_curve(ax, bins, xlabel, ylabel, title, vline=None):
        xs = [b["center"] for b in bins]
        ys = [b["mae_rings"] for b in bins]
        p90 = [b["p90_rings"] for b in bins]
        ax.plot(xs, ys, "-o", lw=2, color="#1f77b4", label="MAE (rings/frame)")
        ax.fill_between(xs, ys, p90, alpha=0.18, color="#1f77b4", label="MAE to P90")
        if vline is not None:
            ax.axvline(vline[0], color="#d62728", ls="--", lw=1.5, label=vline[1])
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)

    plot_curve(axes[0, 0], res["vs_speed_rings_valid"], "Speed (rings / frame)", "Phase Error (r/f)", "Error vs Motion Speed (Valid)", vline=(0.5, "Nyquist 0.5 r/f (~4.0 um/s @532nm,30fps)"))
    plot_curve(axes[0, 1], res["vs_ellipticity"], "Ellipse Aspect Ratio", "Phase Error (r/f)", "Error vs Ellipticity (Valid)")
    plot_curve(axes[1, 0], res["vs_speckle"], "Speckle Amplitude", "Phase Error (r/f)", "Error vs Correlated Speckle (Valid)")

    axq = axes[1, 1]
    bq = res["vs_speed_rings_all_q"]
    axq.plot([b["center"] for b in bq], [b["mean_q"] for b in bq], "-s", lw=2, color="#2ca02c", label="Mean Quality Gate q_t")
    axq.axvline(0.5, color="#d62728", ls="--", lw=1.5, label="Nyquist 0.5 r/f")
    axq.axhline(0.5, color="#7f7f7f", ls=":", lw=1.2, label="Freeze Threshold (0.5)")
    axq.set_xlabel("Speed (rings / frame)"); axq.set_ylabel("Quality Score q_t"); axq.set_title("Quality Gate Drop-Off Across Nyquist Limit")
    axq.set_ylim(-0.05, 1.05); axq.grid(alpha=0.3); axq.legend(fontsize=8)

    fig.tight_layout()
    fig_path = os.path.join(FIG_DIR, "b4_sensitivity_curves.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    out_path = os.path.join(RESULTS_DIR, "b4_sensitivity.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Saved B4 sensitivity: {out_path}, {fig_path}")
    return res


@torch.no_grad()
def run_b5_clean_ideal(model: FringeFlowNet, device: torch.device, n: int = 400) -> Dict:
    """Centered ideal circular rings (low speckle, high contrast, no ghosting) — upper-bound check."""
    torch.manual_seed(2026)
    img_size = 192
    lin = torch.linspace(-1.0, 1.0, img_size, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    r = torch.sqrt(r2 + 1e-6)
    aperture = torch.sigmoid((1.0 - r / 0.72) * 26.0)

    errs, dir_ok, dir_tot, q_vals = [], 0, 0, []
    bs = 40
    for _ in range(0, n, bs):
        phi0 = torch.empty(bs, device=device).uniform_(-math.pi, math.pi)
        n_rings = torch.empty(bs, device=device).uniform_(3.0, 8.0)
        sign = torch.where(torch.rand(bs, device=device) < 0.5, -1.0, 1.0)
        spd = torch.empty(bs, device=device).uniform_(0.02, 0.32)
        dphi_gt = sign * spd * 2.0 * math.pi
        alpha = (2.0 * math.pi * n_rings) / (0.68 ** 2)
        t_centers = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=device)

        frames = torch.zeros(bs, 4, img_size, img_size, device=device)
        for fi, tc in enumerate(t_centers):
            phi_f = phi0 + dphi_gt * tc
            im = aperture.unsqueeze(0) * (0.45 + 0.32 * torch.cos(phi_f.view(bs, 1, 1) - alpha.view(bs, 1, 1) * r2.unsqueeze(0)))
            im = im + 0.01 * torch.randn_like(im)
            frames[:, fi] = im.clamp(0.0, 1.0)
        frames = _gaussian_blur_2d(frames, 0.5)
        frames = normalize_roi_torch(frames, bg_sigma=24.0, bg_blend=0.35)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(frames)
        pr = out["dphi"].float()
        e = (torch.atan2(torch.sin(pr - dphi_gt), torch.cos(pr - dphi_gt)).abs() / (2.0 * math.pi)).cpu().numpy()
        errs.extend(e.tolist())
        q_vals.extend(torch.sigmoid(out["q_logit"].float()).cpu().numpy().tolist())
        dir_ok += int(((pr * dphi_gt) > 0).sum().item())
        dir_tot += bs

    e_arr = np.array(errs)
    res = {
        "n_samples": n,
        "mae_rings": round(float(e_arr.mean()), 5),
        "acc_005": round(float((e_arr <= 0.05).mean()), 4),
        "acc_002": round(float((e_arr <= 0.02).mean()), 4),
        "dir_acc": round(dir_ok / dir_tot, 4),
        "mean_q": round(float(np.mean(q_vals)), 4),
    }
    out_path = os.path.join(RESULTS_DIR, "b5_clean_ideal.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Saved B5 clean-ideal: {out_path} -> {res}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["consistency", "sensitivity", "all"], default="all")
    ap.add_argument("--final-ckpt", default=os.path.join(ROOT_DIR, "runs", "R005_direct_15k", "best_ema.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.mode in ("consistency", "all"):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            index = json.load(f)["videos"]

        cands = {
            "R005_direct_15k": os.path.join(ROOT_DIR, "runs", "R005_direct_15k", "best_ema.pt"),
            "R014_sim2real_best": os.path.join(ROOT_DIR, "runs", "R014_sim2real_cross", "best_ema.pt"),
            "R014_sim2real_last": os.path.join(ROOT_DIR, "runs", "R014_sim2real_cross", "last.pt"),
        }
        cons = {}
        print("=== Real-Video Self-Consistency Audit ===")
        for name, cp in cands.items():
            if not os.path.isfile(cp):
                continue
            m = load_model(cp, device)
            r = eval_real_consistency(m, manifest, index, device)
            cons[name] = r
            print(f"  {name:20s} | rev_all={r['rev_all']:.5f} (dev={r['rev_dev']:.5f}, unseen3={r['rev_unseen3']:.5f}) | cyc_all={r['cyc_all']:.5f} (dev={r['cyc_dev']:.5f}, unseen3={r['cyc_unseen3']:.5f})")
        with open(os.path.join(RESULTS_DIR, "real_consistency.json"), "w", encoding="utf-8") as f:
            json.dump(cons, f, ensure_ascii=False, indent=2)

    if args.mode in ("sensitivity", "all"):
        print(f"\n=== B4 Sensitivity & B5 Clean-Ideal on {args.final_ckpt} ===")
        m = load_model(args.final_ckpt, device)
        run_b4_sensitivity(m, device)
        run_b5_clean_ideal(m, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
