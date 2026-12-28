#!/usr/bin/env python3
"""
Benchmark FringeFlowNetV4Nano (128x128, 4f, TTA=none) vs M1-Pro (192x192, 6f, TTA=none)
on Sim-Val v4.3-Hard, B5 Ideal, and the 29-clip Real Phone Dual-Human Gold Benchmark.
"""

import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, SRC_DIR)

from analyze_gold_results import metrics_against
from eval_v3_suite import compute_auroc, get_window_idxs
from model_fringe_flow_nano import FringeFlowNetV4Nano
from model_fringe_flow_v3 import FringeFlowNetV3
from preprocess import normalize_roi_torch
from reconcile_annotations import window_sum_events
from sim_michelson import _gaussian_blur_2d
from sim_michelson_v4 import SLICE_NAMES_V4

VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
RAW_A = os.path.join(ROOT_DIR, "data", "gold_eval", "raw_submissions", "annotations_A.json")
RAW_B = os.path.join(ROOT_DIR, "data", "gold_eval", "raw_submissions", "annotations_B.json")

NANO_CKPT = os.path.join(ROOT_DIR, "deliverables", "realtime_nano", "FringeFlow_Nano_best_ema_light.pt")
M1_CKPT = os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M1_s2r_best_ema_light.pt")
OUT_JSON = os.path.join(ROOT_DIR, "results", "nano_vs_m1_accuracy.json")


@torch.no_grad()
def eval_model_all(name: str, model: torch.nn.Module, in_frames: int, img_size: int, device: torch.device, val_v4: dict, manifest, index, roi_cache, trk_cache) -> Dict:
    model.eval()
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp_en = device.type == "cuda"

    def run_x(x_t: torch.Tensor):
        if x_t.shape[-1] != img_size:
            x_t = F.interpolate(x_t, size=(img_size, img_size), mode="area")
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_en):
            out = model(x_t)
        return out["dphi"].float(), torch.sigmoid(out["q_logit"].float())

    # 1. Sim-Val v4.3-Hard
    frames_u8 = val_v4["frames_u8"] if in_frames == 6 else val_v4["frames_u8"][:, 1:5]
    dphi_gt, q_gt, sid = val_v4["dphi_gt"], val_v4["q_gt"], val_v4["meta"]["slice_id"]
    n = len(dphi_gt)
    dphi_pr, q_pr = torch.zeros(n), torch.zeros(n)
    for s in range(0, n, 40):
        x = frames_u8[s:s + 40].to(device, dtype=torch.float32) / 255.0
        dp, qp = run_x(x)
        dphi_pr[s:s + 40] = dp.cpu()
        q_pr[s:s + 40] = qp.cpu()
    err = torch.atan2(torch.sin(dphi_pr - dphi_gt), torch.cos(dphi_pr - dphi_gt)).abs() / (2.0 * math.pi)
    auroc = compute_auroc(q_pr.numpy(), q_gt.numpy())
    pv = (q_pr >= 0.5).float()
    tp = ((pv == 0) & (q_gt == 0)).sum().item()
    fp = ((pv == 0) & (q_gt == 1)).sum().item()
    fn = ((pv == 1) & (q_gt == 0)).sum().item()
    wo_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    per_slice = {}
    for idx, sname in enumerate(SLICE_NAMES_V4):
        m = sid == idx
        if q_gt[m].mean().item() < 0.1:
            per_slice[sname] = {"neg_recall": round(float((q_pr[m] < 0.5).float().mean().item()), 4)}
        else:
            per_slice[sname] = {"mae_rings": round(float(err[m].mean().item()), 5)}

    # 2. B5 Clean Ideal
    torch.manual_seed(2026)
    lin = torch.linspace(-1.0, 1.0, 192, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    ap = torch.sigmoid((1.0 - torch.sqrt(r2 + 1e-6) / 0.72) * 26.0)
    t_c = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5] if in_frames == 6 else [-1.5, -0.5, 0.5, 1.5], device=device)
    b5_errs = []
    for _ in range(0, 400, 40):
        phi0 = torch.empty(40, device=device).uniform_(-math.pi, math.pi)
        nr = torch.empty(40, device=device).uniform_(3.0, 8.0)
        sign = torch.where(torch.rand(40, device=device) < 0.5, -1.0, 1.0)
        spd = torch.empty(40, device=device).uniform_(0.02, 0.32)
        dg = sign * spd * 2.0 * math.pi
        alpha = (2.0 * math.pi * nr) / (0.68 ** 2)
        fr = torch.zeros(40, in_frames, 192, 192, device=device)
        for fi, tc in enumerate(t_c):
            im = ap.unsqueeze(0) * (0.45 + 0.32 * torch.cos((phi0 + dg * tc).view(40, 1, 1) - alpha.view(40, 1, 1) * r2.unsqueeze(0)))
            fr[:, fi] = (im + 0.01 * torch.randn_like(im)).clamp(0.0, 1.0)
        fr = normalize_roi_torch(_gaussian_blur_2d(fr, 0.5), bg_sigma=24.0, bg_blend=0.35)
        pr, _ = run_x(fr)
        b5_errs.extend((torch.atan2(torch.sin(pr - dg), torch.cos(pr - dg)).abs() / (2.0 * math.pi)).cpu().numpy().tolist())

    # 3. 29-clip Real Phone Gold Benchmark
    ann_a = json.load(open(RAW_A, encoding="utf-8-sig"))["clips"]
    ann_b = json.load(open(RAW_B, encoding="utf-8-sig"))["clips"]
    eval_cnt, strict_05, unseen_cnt, static_osc, uncount_q = [], [], [], [], []
    dir_ok, dir_tot = 0, 0
    for entry in manifest:
        sv = entry["source_video"]
        arr = roi_cache[sv]
        lost = trk_cache[sv]["is_lost"]
        nt = len(arr)
        s, e = int(entry["orig_count_start_frame"]), int(entry["orig_count_end_frame"])
        ts = list(range(s + 1, e + 1))
        dp_a, q_a, lost_a = np.zeros(len(ts), np.float32), np.zeros(len(ts), np.float32), np.zeros(len(ts), bool)
        mid = in_frames // 2
        for b0 in range(0, len(ts), 64):
            bt = ts[b0:b0 + 64]
            x_np = np.empty((len(bt), in_frames, 192, 192), np.float32)
            for i, t in enumerate(bt):
                idxs = get_window_idxs(t, nt, in_frames)
                x_np[i] = arr[idxs].astype(np.float32) / 255.0
                lost_a[b0 + i] = lost[idxs[mid - 1]] or lost[idxs[mid]]
            dp, qp = run_x(torch.from_numpy(x_np).to(device))
            dp_a[b0:b0 + len(bt)] = dp.cpu().numpy() / (2.0 * math.pi)
            q_a[b0:b0 + len(bt)] = qp.cpu().numpy()
        q_a[lost_a] = 0.0
        val = q_a >= 0.5
        pred_net = float(dp_a[val].sum())
        cid = entry["clip_id"]
        if cid in ("C27", "C28", "C29", "C30", "C31", "C32"):
            uncount_q.append(float(q_a.mean()))
        if entry["category"] == "demo":
            continue
        ws, we = int(entry["count_start_local"]), int(entry["count_end_local"])
        ca, cb = ann_a[cid], ann_b[cid]
        _, win_a, _ = window_sum_events(ca, ws, we, True, 0)
        _, win_b, _ = window_sum_events(cb, ws, we, True, 0)
        if ca["rating"] in ("A", "B") and cb["rating"] in ("A", "B"):
            mean_ab = 0.5 * (win_a + win_b)
            row = {"cid": cid, "diff_ab": abs(win_a - win_b), "mean_ab": mean_ab, "pred": pred_net, "split": index[sv]["split"], "cat": entry["category"]}
            eval_cnt.append(row)
            if row["diff_ab"] <= 0.5:
                strict_05.append(row)
            if row["split"] == "test_unseen":
                unseen_cnt.append(row)
            if row["cat"] == "static_osc":
                static_osc.append(row)
            if abs(mean_ab) >= 1.0:
                dir_tot += 1
                if pred_net * mean_ab > 0:
                    dir_ok += 1

    # 4. GPU single-frame latency (B=1, streaming FP32/BF16)
    x_lat = torch.randn(1, in_frames, img_size, img_size, device=device)
    for _ in range(10):
        run_x(x_lat)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        run_x(x_lat)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    n_params = sum(p.numel() for p in model.parameters())
    res = {
        "name": name,
        "params_m": round(n_params / 1e6, 3),
        "in_frames": in_frames,
        "img_size": img_size,
        "gpu_b1_ms": round(gpu_ms, 2),
        "gpu_b1_fps": round(1000.0 / gpu_ms, 1),
        "sim_v4_mae": round(float(err[q_gt > 0.5].mean().item()), 5),
        "sim_v4_auroc": round(auroc, 4),
        "sim_v4_wo_f1": round(wo_f1, 4),
        "sim_v4_slices": per_slice,
        "b5_mae": round(float(np.mean(b5_errs)), 5),
        "gold_all29": metrics_against([r["pred"] for r in eval_cnt], [r["mean_ab"] for r in eval_cnt]),
        "gold_strict14": metrics_against([r["pred"] for r in strict_05], [r["mean_ab"] for r in strict_05]),
        "gold_unseen8": metrics_against([r["pred"] for r in unseen_cnt], [r["mean_ab"] for r in unseen_cnt]),
        "gold_static_osc": metrics_against([r["pred"] for r in static_osc], [r["mean_ab"] for r in static_osc]),
        "gold_dir_acc": round(dir_ok / max(1, dir_tot), 4),
        "c27_32_mean_q": round(float(np.mean(uncount_q)), 3),
    }
    print(
        f"[{name:16s}] params={res['params_m']:.3f}M | GPU={res['gpu_b1_ms']:.2f}ms ({res['gpu_b1_fps']:.1f} FPS) | "
        f"V4 MAE={res['sim_v4_mae']:.5f} F1={res['sim_v4_wo_f1']:.4f} | B5={res['b5_mae']:.5f} | "
        f"Gold all29={res['gold_all29']['mae']:.3f} (r={res['gold_all29']['pearson_r']:.4f}) "
        f"strict14={res['gold_strict14']['mae']:.3f} unseen8={res['gold_unseen8']['mae']:.3f} "
        f"static={res['gold_static_osc']['mae']:.3f} dir={res['gold_dir_acc']*100:.1f}% C27-32q={res['c27_32_mean_q']:.3f}",
        flush=True,
    )
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    index = json.load(open(INDEX_PATH, encoding="utf-8"))["videos"]
    roi_cache, trk_cache = {}, {}
    for entry in manifest:
        sv = entry["source_video"]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, index[sv]["roi_npy"]))
            with open(os.path.join(ROI_DIR, index[sv]["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)

    ck_n = torch.load(NANO_CKPT, map_location=device, weights_only=False)
    base_ch_n = int(ck_n.get("args", {}).get("base_ch", 32))
    m_nano = FringeFlowNetV4Nano(in_frames=4, base_ch=base_ch_n, use_aux_quad=True).to(device)
    m_nano.load_state_dict(ck_n["ema"] if "ema" in ck_n else ck_n["model"])

    ck_m1 = torch.load(M1_CKPT, map_location=device, weights_only=False)
    m_m1 = FringeFlowNetV3(in_frames=6, base_ch=32, head_mode="direct", use_aux_quad=True, use_stride2_diff=True).to(device)
    m_m1.load_state_dict(ck_m1["ema"] if "ema" in ck_m1 else ck_m1["model"])

    r_nano = eval_model_all(f"Nano_C{base_ch_n}_128", m_nano, 4, 128, device, val_v4, manifest, index, roi_cache, trk_cache)
    r_m1 = eval_model_all("M1_Pro_192", m_m1, 6, 192, device, val_v4, manifest, index, roi_cache, trk_cache)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"nano": r_nano, "m1_pro": r_m1}, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
