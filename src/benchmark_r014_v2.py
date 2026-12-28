#!/usr/bin/env python3
"""
Step 4: Benchmark existing v1 deliverable (R014_sim2real_best) on:
  - Sim-Val v3 (none, rev, d4_4, d4_8)
  - Sim-Val v4-Hard (none, rev, d4_4, d4_8) with all 7 slices + washout/buried recall
  - All 33 real clips + real label-free self-consistency (none vs d4_4)

Quantifies exact v1 weaknesses before training v3 models.
"""

import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet
from sim_michelson import SLICE_NAMES as SLICE_NAMES_V3
from sim_michelson_v4 import SLICE_NAMES_V4
from tta_utils import predict_with_tta

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V3 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
CKPT_R014 = os.path.join(ROOT_DIR, "deliverables", "fringe_flow_best.pt")
OUT_JSON = os.path.join(ROOT_DIR, "results", "v2_baseline_r014_benchmark.json")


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
def eval_sim_dataset(model, val_data, slice_names, device, tta_mode="none", in_frames=4, bs=50) -> Dict:
    frames_u8 = val_data["frames_u8"]
    t_total = frames_u8.shape[1]
    if t_total == 6 and in_frames == 4:
        frames_u8 = frames_u8[:, 1:5]
    dphi_gt = val_data["dphi_gt"]
    q_gt = val_data["q_gt"]
    sid = val_data["meta"]["slice_id"]
    n = len(dphi_gt)

    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    rev_err = torch.zeros(n, dtype=torch.float32)
    t0 = time.perf_counter()
    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        out = predict_with_tta(model, x, tta_mode=tta_mode)
        dphi_pr[s:s + bs] = out["dphi"].cpu()
        q_pr[s:s + bs] = out["q_prob"].cpu()
        rev_err[s:s + bs] = out["rev_err"].cpu()
    elapsed = time.perf_counter() - t0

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
                "mean_rev_err": round(float(rev_err[m].mean().item()), 5),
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
                "mean_q": round(float(q_pr[m].mean().item()), 4),
            }

    valid_all = q_gt > 0.5
    return {
        "tta_mode": tta_mode,
        "overall_valid_mae": round(float(err[valid_all].mean().item()), 5),
        "wo_auroc": round(auroc, 4),
        "wo_f1": round(wo_f1, 4),
        "elapsed_sec": round(elapsed, 2),
        "per_slice": per_slice,
    }


@torch.no_grad()
def eval_real_clips_tta(model, manifest, index, device, tta_mode="none") -> Dict:
    roi_cache, trk_cache = {}, {}
    summary = {}
    groups = {
        "C01-C04_d04e": [],
        "C06-C09_c104": [],
        "C10-C15_bright_lr": [],
        "C16-C18_saqvt": [],
        "C19-C23_0ff7_ell": [],
        "C24-C26_static_osc": [],
        "C27-C32_uncountable": [],
    }
    rows = []
    for entry in manifest:
        sv = entry["source_video"]
        info = index[sv]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, info["roi_npy"]))
            with open(os.path.join(ROI_DIR, info["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)
        arr = roi_cache[sv]
        lost = trk_cache[sv]["is_lost"]
        s, e = int(entry["orig_count_start_frame"]), int(entry["orig_count_end_frame"])
        ts = list(range(s + 1, e + 1))
        n_total = len(arr)
        dphi_all = np.zeros(len(ts), dtype=np.float32)
        q_all = np.zeros(len(ts), dtype=np.float32)
        rev_all = np.zeros(len(ts), dtype=np.float32)
        lost_all = np.zeros(len(ts), dtype=bool)
        for b0 in range(0, len(ts), 64):
            bt = ts[b0:b0 + 64]
            x_np = np.empty((len(bt), 4, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                idxs = [max(0, min(n_total - 1, t - 2)), max(0, min(n_total - 1, t - 1)), max(0, min(n_total - 1, t)), max(0, min(n_total - 1, t + 1))]
                x_np[i] = arr[idxs].astype(np.float32) / 255.0
                lost_all[b0 + i] = lost[idxs[1]] or lost[idxs[2]]
            out = predict_with_tta(model, torch.from_numpy(x_np).to(device), tta_mode=tta_mode)
            dphi_all[b0:b0 + len(bt)] = out["dphi"].cpu().numpy() / (2.0 * math.pi)
            q_all[b0:b0 + len(bt)] = out["q_prob"].cpu().numpy()
            rev_all[b0:b0 + len(bt)] = out["rev_err"].cpu().numpy()
        q_all[lost_all] = 0.0
        val = q_all >= 0.5
        row = {
            "clip_id": entry["clip_id"],
            "net": round(float(dphi_all[val].sum()), 3),
            "abs": round(float(np.abs(dphi_all[val]).sum()), 3),
            "valid_ratio": round(float(val.mean()), 3),
            "mean_q": round(float(q_all.mean()), 3),
            "mean_rev_err": round(float(rev_all.mean()), 5),
        }
        rows.append(row)
        cid = entry["clip_id"]
        if cid in ("C01", "C02", "C03", "C04"):
            groups["C01-C04_d04e"].append(row)
        elif cid in ("C06", "C07", "C08", "C09"):
            groups["C06-C09_c104"].append(row)
        elif cid in ("C10", "C11", "C12", "C13", "C14", "C15"):
            groups["C10-C15_bright_lr"].append(row)
        elif cid in ("C16", "C17", "C18"):
            groups["C16-C18_saqvt"].append(row)
        elif cid in ("C19", "C20", "C21", "C22", "C23"):
            groups["C19-C23_0ff7_ell"].append(row)
        elif cid in ("C24", "C25", "C26"):
            groups["C24-C26_static_osc"].append(row)
        elif cid in ("C27", "C28", "C29", "C30", "C31", "C32"):
            groups["C27-C32_uncountable"].append(row)

    for g, items in groups.items():
        summary[g] = {
            "mean_abs_net": round(float(np.mean([abs(x["net"]) for x in items])), 3),
            "mean_valid_ratio": round(float(np.mean([x["valid_ratio"] for x in items])), 3),
            "mean_q": round(float(np.mean([x["mean_q"] for x in items])), 3),
            "mean_rev_err": round(float(np.mean([x["mean_rev_err"] for x in items])), 5),
        }
    return {"tta_mode": tta_mode, "group_summary": summary, "rows": rows}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT_R014, map_location=device, weights_only=False)
    a = ck.get("args", {})
    model = FringeFlowNet(
        in_frames=int(a.get("in_frames", 4)),
        base_ch=int(a.get("base_ch", 32)),
        head_mode=str(a.get("head_mode", "direct")),
        use_aux_quad=(not bool(a.get("no_aux_quad", False))),
    ).to(device)
    model.load_state_dict(ck.get("ema", ck["model"]))
    model.eval()

    val_v3 = torch.load(VAL_V3, map_location="cpu", weights_only=False)
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        index = json.load(f)["videos"]

    results = {"model": "R014_sim2real_best", "sim_v3": {}, "sim_v4_hard": {}, "real_clips": {}}
    print("=== R014 Baseline on Sim-Val v3 ===")
    for mode in ("none", "rev", "d4_4", "d4_8"):
        r = eval_sim_dataset(model, val_v3, SLICE_NAMES_V3, device, tta_mode=mode)
        results["sim_v3"][mode] = r
        print(f"  v3 [{mode:4s}] MAE={r['overall_valid_mae']:.5f} | WO_AUROC={r['wo_auroc']:.4f} WO_F1={r['wo_f1']:.4f} | {r['elapsed_sec']:.1f}s")

    print("\n=== R014 Baseline on Sim-Val v4-Hard ===")
    for mode in ("none", "rev", "d4_4", "d4_8"):
        r = eval_sim_dataset(model, val_v4, SLICE_NAMES_V4, device, tta_mode=mode)
        results["sim_v4_hard"][mode] = r
        ps = r["per_slice"]
        print(
            f"  v4 [{mode:4s}] MAE={r['overall_valid_mae']:.5f} | "
            f"clean={ps['clean']['mae_rings']:.4f} ext={ps['extreme_elliptic_edge']['mae_rings']:.4f} "
            f"spk={ps['heavy_speckle']['mae_rings']:.4f} nyq={ps['near_nyquist']['mae_rings']:.4f} "
            f"brt={ps['bright_lowres_handheld']['mae_rings']:.4f} | "
            f"wo_rec={ps['washout_motion_ae']['neg_recall']:.3f} bur_rec={ps['speckle_buried_uncountable']['neg_recall']:.3f} "
            f"AUROC={r['wo_auroc']:.4f} F1={r['wo_f1']:.4f}"
        )

    print("\n=== R014 Baseline on 33 Real Clips ===")
    for mode in ("none", "d4_4"):
        r = eval_real_clips_tta(model, manifest, index, device, tta_mode=mode)
        results["real_clips"][mode] = r
        gs = r["group_summary"]
        print(
            f"  real [{mode:4s}] C24-26 |net|={gs['C24-C26_static_osc']['mean_abs_net']:.3f} "
            f"C27-32 q={gs['C27-C32_uncountable']['mean_q']:.3f} valid={gs['C27-C32_uncountable']['mean_valid_ratio']:.3f} "
            f"rev_err_uncount={gs['C27-C32_uncountable']['mean_rev_err']:.5f}"
        )

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
