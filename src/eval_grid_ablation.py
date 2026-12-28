#!/usr/bin/env python3
"""
Unified 4-Suite Apples-to-Apples Evaluator for Static Grid / Crosshair Ablation.

Suites:
  1. Sim-Val Grid-Hard (data/sim_val/michelson_sim_val_grid_hard.pt, 1,250 seqs, 5 slices)
  2. Sim-Val v4.3-Hard (2,800 seqs, 7 slices) + B5 Ideal (400 seqs)
  3. 29-clip Real Phone Dual-Human Gold Benchmark (strict n=14, all 29, unseen n=8, static_osc, C27-32 q, rev/cyc)
  4. 8 Real Grid/Crosshair External Bilibili Videos (02, 03, 04, 05, 06, 08, 09, 12) using exact
     cached pixels & ROI boxes from results/ext14_eval/ext14_summary.json, including live-count
     sub-window #12 [30.0-41.0s] (GT 13.0-14.0 rings) and #05 [635.0-755.0s].
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, SRC_DIR)

from analyze_gold_results import metrics_against
from ensemble_v3 import eval_b5, eval_real, eval_sim_v4, predict_het_ensemble_tta
from eval_v3_suite import compute_auroc, get_window_idxs, load_any_model
from preprocess import crop_square_roi, normalize_roi_np
from reconcile_annotations import window_sum_events
from run_ext14_eval import VIDEO_CONFIGS, VIDEO_DIR, to_gray_f32
from sim_michelson_v4 import SLICE_NAMES_GRID

VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
VAL_GRID = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_grid_hard.pt")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
RAW_A = os.path.join(ROOT_DIR, "data", "gold_eval", "raw_submissions", "annotations_A.json")
RAW_B = os.path.join(ROOT_DIR, "data", "gold_eval", "raw_submissions", "annotations_B.json")
EXT14_SUMMARY = os.path.join(ROOT_DIR, "results", "ext14_eval", "ext14_summary.json")

GRID_EXT_IDS = ("02", "03", "04", "05", "06", "08", "09", "12")
DEFAULT_EXT_CACHE = r"C:\Users\Luzhe Ding\.gemini\antigravity\brain\9d4c3d2c-c9a4-4227-bdcf-c6bed3008712\scratch\ext8_grid_rois.npz"


@torch.no_grad()
def eval_sim_grid(members, val_data, device, tta_mode: str = "d4_4", bs: int = 16) -> Dict:
    frames_u8 = val_data["frames_u8"]
    dphi_gt = val_data["dphi_gt"]
    q_gt = val_data["q_gt"]
    sid = val_data["meta"]["slice_id"]
    n = len(dphi_gt)

    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        out = predict_het_ensemble_tta(members, x, tta_mode=tta_mode)
        dphi_pr[s:s + bs] = out["dphi"].cpu()
        q_pr[s:s + bs] = out["q_prob"].cpu()

    err = torch.atan2(torch.sin(dphi_pr - dphi_gt), torch.cos(dphi_pr - dphi_gt)).abs() / (2.0 * math.pi)
    auroc = compute_auroc(q_pr.numpy(), q_gt.numpy())
    pv = (q_pr >= 0.5).float()
    tp = ((pv == 0) & (q_gt == 0)).sum().item()
    fp = ((pv == 0) & (q_gt == 1)).sum().item()
    fn = ((pv == 1) & (q_gt == 0)).sum().item()
    wo_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

    per_slice = {}
    for idx, name in enumerate(SLICE_NAMES_GRID):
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
                "mean_q": round(float(q_pr[m].mean().item()), 4),
            }

    valid_m = q_gt > 0.5
    fast_all = valid_m & (dphi_gt.abs() > (0.04 * 2.0 * math.pi))
    overall_dir = float(((dphi_gt[fast_all] * dphi_pr[fast_all]) > 0).float().mean().item()) if fast_all.any() else 1.0
    return {
        "overall_valid_mae": round(float(err[valid_m].mean().item()), 5),
        "overall_acc_005": round(float((err[valid_m] <= 0.05).float().mean().item()), 4),
        "overall_dir_acc": round(overall_dir, 4),
        "overall_valid_recall": round(float((q_pr[valid_m] >= 0.5).float().mean().item()), 4),
        "wo_auroc": round(auroc, 4),
        "wo_f1": round(wo_f1, 4),
        "per_slice": per_slice,
    }


def compute_gold_metrics(real_res: Dict, manifest: List[Dict]) -> Dict:
    ann_a = json.load(open(RAW_A, encoding="utf-8-sig"))["clips"]
    ann_b = json.load(open(RAW_B, encoding="utf-8-sig"))["clips"]
    index = json.load(open(INDEX_PATH, encoding="utf-8"))["videos"]
    preds = {r["clip_id"]: float(r["net"]) for r in real_res["rows"]}

    eval_cnt, strict_05, unseen_cnt, static_osc = [], [], [], []
    for meta in manifest:
        cid = meta["clip_id"]
        if meta["category"] == "demo":
            continue
        ws, we = int(meta["count_start_local"]), int(meta["count_end_local"])
        ca, cb = ann_a[cid], ann_b[cid]
        _, win_a, _ = window_sum_events(ca, ws, we, True, 0)
        _, win_b, _ = window_sum_events(cb, ws, we, True, 0)
        if ca["rating"] in ("A", "B") and cb["rating"] in ("A", "B"):
            mean_ab = 0.5 * (win_a + win_b)
            row = {
                "clip_id": cid,
                "category": meta["category"],
                "split": index[meta["source_video"]]["split"],
                "diff_ab": abs(win_a - win_b),
                "mean_ab": mean_ab,
                "pred": preds[cid],
            }
            eval_cnt.append(row)
            if row["diff_ab"] <= 0.5:
                strict_05.append(row)
            if row["split"] == "test_unseen":
                unseen_cnt.append(row)
            if row["category"] == "static_osc":
                static_osc.append(row)

    return {
        "strict_05_n14": metrics_against([r["pred"] for r in strict_05], [r["mean_ab"] for r in strict_05]),
        "all_29_mean_ab": metrics_against([r["pred"] for r in eval_cnt], [r["mean_ab"] for r in eval_cnt]),
        "unseen_mean_ab": metrics_against([r["pred"] for r in unseen_cnt], [r["mean_ab"] for r in unseen_cnt]),
        "static_osc": metrics_against([r["pred"] for r in static_osc], [r["mean_ab"] for r in static_osc]),
        "c27_32_uncount_mean_q": real_res["group_summary"]["C27-C32_uncountable"]["mean_q"],
        "consistency": real_res["consistency"],
    }


def load_or_extract_ext8_cache(cache_path: str) -> Dict[str, Dict]:
    if os.path.isfile(cache_path):
        print(f"[Ext8 Cache] Loading cached ROIs from {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        out = {}
        for vid in GRID_EXT_IDS:
            out[vid] = {
                "rois_norm": z[f"{vid}_rois_norm"],
                "rois_ch": z[f"{vid}_rois_ch"],
                "clip_whites": z[f"{vid}_clip_whites"],
                "raw_spans": z[f"{vid}_raw_spans"],
                "fps": float(z[f"{vid}_fps"]),
                "s_f": int(z[f"{vid}_s_f"]),
            }
        return out

    print("[Ext8 Cache] Extracting exact ROIs using results/ext14_eval/ext14_summary.json boxes...", flush=True)
    ext_meta = {r["id"]: r for r in json.load(open(EXT14_SUMMARY, encoding="utf-8"))}
    cfg_map = {c["id"]: c for c in VIDEO_CONFIGS}
    save_dict = {}
    out = {}

    for vid in GRID_EXT_IDS:
        cfg = cfg_map[vid]
        m = ext_meta[vid]
        cx, cy, half = float(m["box"][0]), float(m["box"][1]), int(m["box"][2])
        vp = os.path.join(VIDEO_DIR, cfg["file"])
        cap = cv2.VideoCapture(vp)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s_f = max(0, int(round(cfg["start_sec"] * fps)))
        e_f = min(total_f - 1, int(round(cfg["end_sec"] * fps)))
        target_cnt = e_f - s_f + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)

        rois_norm, rois_ch, clip_whites, raw_spans = [], [], [], []
        while len(rois_norm) < target_cnt:
            ok, fr = cap.read()
            if not ok:
                break
            g = to_gray_f32(fr)
            roi_ch = crop_square_roi(g, cx, cy, half, out_size=192)
            roi_bgr = crop_square_roi(fr, cx, cy, half, out_size=192)
            roi_n = normalize_roi_np(roi_ch)
            rois_ch.append(roi_ch.astype(np.float16))
            rois_norm.append((roi_n * 255.0).round().astype(np.uint8))
            clip_whites.append(float((roi_bgr.min(axis=2) >= 235).mean()))
            p2, p98 = float(np.percentile(roi_ch, 2.0)), float(np.percentile(roi_ch, 98.0))
            raw_spans.append(p98 - p2)
        cap.release()

        d_v = {
            "rois_norm": np.stack(rois_norm, axis=0),
            "rois_ch": np.stack(rois_ch, axis=0),
            "clip_whites": np.asarray(clip_whites, dtype=np.float32),
            "raw_spans": np.asarray(raw_spans, dtype=np.float32),
            "fps": fps,
            "s_f": s_f,
        }
        out[vid] = d_v
        save_dict[f"{vid}_rois_norm"] = d_v["rois_norm"]
        save_dict[f"{vid}_rois_ch"] = d_v["rois_ch"]
        save_dict[f"{vid}_clip_whites"] = d_v["clip_whites"]
        save_dict[f"{vid}_raw_spans"] = d_v["raw_spans"]
        save_dict[f"{vid}_fps"] = np.asarray(fps, dtype=np.float32)
        save_dict[f"{vid}_s_f"] = np.asarray(s_f, dtype=np.int32)
        print(f"  [Ext8 Cache] #{vid}: {len(rois_norm)} frames @ {fps:.2f}fps, box=({cx:.1f},{cy:.1f},r={half})", flush=True)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, **save_dict)
    print(f"[Ext8 Cache] Saved {cache_path}", flush=True)
    return out


@torch.no_grad()
def eval_ext8_grid(members, ext_cache: Dict[str, Dict], device, tta_mode: str = "d4_4", bs: int = 16) -> Dict:
    cfg_map = {c["id"]: c for c in VIDEO_CONFIGS}
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    per_video = {}

    for vid in GRID_EXT_IDS:
        cfg = cfg_map[vid]
        dv = ext_cache[vid]
        rois_u8 = dv["rois_norm"]
        rois_ch = dv["rois_ch"].astype(np.float32)
        clip_whites = dv["clip_whites"]
        raw_spans = dv["raw_spans"]
        fps = dv["fps"]
        s_f = dv["s_f"]
        n = len(rois_u8)

        dphi = np.zeros(n, dtype=np.float32)
        q_prob = np.ones(n, dtype=np.float32)
        ens_std = np.zeros(n, dtype=np.float32)
        r_cons = np.ones(n, dtype=np.float32)
        inner_dog = np.full(n, -1.0, dtype=np.float32)
        inner_hpr = np.full(n, -1.0, dtype=np.float32)

        for b0 in range(1, n, bs):
            bt = list(range(b0, min(n, b0 + bs)))
            x_np = np.empty((len(bt), 6, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                x_np[i] = rois_u8[get_window_idxs(t, n, 6)].astype(np.float32) / 255.0
            out = predict_het_ensemble_tta(members, torch.from_numpy(x_np).to(device), tta_mode=tta_mode, return_mask=True)
            dphi[b0:b0 + len(bt)] = out["dphi"].cpu().numpy() / (2.0 * math.pi)
            q_prob[b0:b0 + len(bt)] = out["q_prob"].cpu().numpy()
            ens_std[b0:b0 + len(bt)] = out["ens_std"].cpu().numpy()
            r_cons[b0:b0 + len(bt)] = out["R_cons"].cpu().numpy()
            mp_np = out["mask_prob"].squeeze(1).cpu().numpy()

            for i, t in enumerate(bt):
                ch_i = rois_ch[t]
                m_bin = (mp_np[i] > 0.70).astype(np.uint8)
                m_in = cv2.erode(m_bin, erode_k, iterations=1) > 0
                if m_in.sum() > 150:
                    g1 = cv2.GaussianBlur(ch_i, (0, 0), sigmaX=1.5)
                    g2 = cv2.GaussianBlur(ch_i, (0, 0), sigmaX=7.0)
                    d_std = float(np.std((g1 - g2)[m_in]))
                    f_std = float(np.std((ch_i - g1)[m_in])) + 1e-3
                    denom = float(np.mean(ch_i[m_in])) + 1e-3
                    inner_dog[t] = d_std / denom
                    inner_hpr[t] = d_std / f_std

        # Sampled 60-frame rev/cyc consistency
        cts = np.linspace(5, max(5, n - 6), min(60, max(1, n - 11)), dtype=int) if n > 12 else []
        rev_err_val, cyc_err_val = None, None
        if len(cts) > 0:
            w23 = torch.from_numpy(np.stack([rois_u8[[t - 3, t - 2, t - 1, t, t + 1, t + 2]].astype(np.float32) / 255.0 for t in cts])).to(device)
            w34 = torch.from_numpy(np.stack([rois_u8[[t - 2, t - 1, t, t + 1, t + 2, t + 3]].astype(np.float32) / 255.0 for t in cts])).to(device)
            w24 = torch.from_numpy(np.stack([rois_u8[[t - 5, t - 3, t - 1, t + 1, t + 3, t + 5]].astype(np.float32) / 255.0 for t in cts])).to(device)
            o23 = predict_het_ensemble_tta(members, w23, tta_mode=tta_mode)
            o34 = predict_het_ensemble_tta(members, w34, tta_mode=tta_mode)
            o24 = predict_het_ensemble_tta(members, w24, tta_mode=tta_mode)
            o34r = predict_het_ensemble_tta(members, torch.flip(w34, dims=[1]), tta_mode=tta_mode)
            d23, d34, d24, d34r = o23["dphi"].cpu().numpy(), o34["dphi"].cpu().numpy(), o24["dphi"].cpu().numpy(), o34r["dphi"].cpu().numpy()
            re = np.abs(np.arctan2(np.sin(d34 + d34r), np.cos(d34 + d34r))) / (2.0 * math.pi)
            rev_err_val = round(float(re.mean()), 5)
            q_ok = (o23["q_prob"].cpu().numpy() > 0.5) & (o34["q_prob"].cpu().numpy() > 0.5) & (o24["q_prob"].cpu().numpy() > 0.5)
            ds = d23 + d34
            cm = q_ok & (np.abs(ds) < 0.85 * math.pi)
            if cm.any():
                ce = np.abs(np.arctan2(np.sin(d24 - ds), np.cos(d24 - ds))) / (2.0 * math.pi)
                cyc_err_val = round(float(ce[cm].mean()), 5)

        # Exact dist/app/count_video.py 5-signal gate WITH gray-mode unanimous DOG exemption
        clip_thr = 0.078
        dog_rel_thr = 0.45
        dog_abs_thr = 0.0305
        spk_hpr_thr = 0.85
        spk_dog_thr = 0.032
        spk_hold = 6
        ens_std_thr = 0.08
        rcons_thr = 0.85
        q_thr = 0.50

        valid_dog = [
            inner_dog[i] for i in range(1, n)
            if inner_dog[i] > 0 and clip_whites[i] < clip_thr and raw_spans[i] >= 12.0
        ]
        dog_ref = float(np.percentile(valid_dog, 75)) if valid_dog else 0.0

        phys_wo = [False] * n
        spk_flag = [False] * n
        for i in range(n):
            unanimous_gray_ok = (q_prob[i] >= 0.85) and (ens_std[i] < 0.03) and (r_cons[i] > 0.985)
            if clip_whites[i] > clip_thr or raw_spans[i] < 12.0:
                phys_wo[i] = True
            if not unanimous_gray_ok:
                if dog_ref > 0.02 and inner_dog[i] >= 0.0 and inner_dog[i] < max(dog_abs_thr, dog_rel_thr * dog_ref):
                    phys_wo[i] = True
                    if inner_dog[i] < dog_abs_thr:
                        spk_flag[i] = True
                if inner_hpr[i] >= 0.0 and inner_hpr[i] < spk_hpr_thr and inner_dog[i] < spk_dog_thr:
                    phys_wo[i] = True
                    spk_flag[i] = True
            if ens_std[i] > ens_std_thr or r_cons[i] < rcons_thr:
                phys_wo[i] = True

        if sum(spk_flag) > 0.60 * max(1, n - 1):
            for i in range(n):
                phys_wo[i] = True
        else:
            clean_streak = spk_hold
            for i in range(n):
                if spk_flag[i]:
                    clean_streak = 0
                else:
                    clean_streak += 1
                    if clean_streak < spk_hold:
                        phys_wo[i] = True

        cum_gated = np.zeros(n, dtype=np.float32)
        cum_raw = np.cumsum(dphi).astype(np.float32)
        is_valid = np.zeros(n, dtype=bool)
        for i in range(n):
            adj_wo = phys_wo[i] or (i > 0 and phys_wo[i - 1])
            if not (adj_wo or q_prob[i] < q_thr):
                is_valid[i] = True
                inc = float(dphi[i])
            else:
                inc = 0.0
            cum_gated[i] = (cum_gated[i - 1] if i > 0 else 0.0) + inc

        net_g = float(cum_gated[-1])
        net_r = float(cum_raw[-1])
        det_dir = "+" if net_g > 0.5 else ("-" if net_g < -0.5 else "~0")
        dir_match = "N/A" if cfg["expected_dir"] == "any" else ("PASS" if det_dir == cfg["expected_dir"] else "FAIL")

        rec = {
            "n_frames": n,
            "mean_q": round(float(q_prob[1:].mean()), 4),
            "q_pass_ratio": round(float((q_prob[1:] >= 0.5).mean()), 4),
            "mean_ens_std": round(float(ens_std[1:].mean()), 5),
            "mean_r_cons": round(float(r_cons[1:].mean()), 5),
            "valid_ratio": round(float(is_valid[1:].mean()), 4),
            "net_rings_raw": round(net_r, 3),
            "net_rings_gated": round(net_g, 3),
            "rev_err": rev_err_val,
            "cyc_err": cyc_err_val,
            "expected_dir": cfg["expected_dir"],
            "detected_dir": det_dir,
            "dir_match": dir_match,
        }

        if vid == "12":
            # Voice count 37..50 during [30.0, 41.0s] -> 13.0-14.0 rings (midpoint 13.5)
            t_arr = (s_f + np.arange(n)) / fps
            sub = (t_arr >= 30.0) & (t_arr <= 41.0)
            sub_raw = float(dphi[sub].sum())
            sub_gated = float(dphi[sub & is_valid].sum())
            rec["sub_30_41s"] = {
                "n_frames": int(sub.sum()),
                "net_raw": round(sub_raw, 3),
                "net_gated": round(sub_gated, 3),
                "valid_ratio": round(float(is_valid[sub].mean()), 4),
                "err_vs_13_5_gated": round(abs(sub_gated) - 13.5, 3),
                "err_vs_13_5_raw": round(abs(sub_raw) - 13.5, 3),
            }
        per_video[vid] = rec
        print(
            f"  [Ext8 #{vid}] q={rec['mean_q']:.3f} q>=0.5:{rec['q_pass_ratio']:.3f} "
            f"val={rec['valid_ratio']:.3f} std={rec['mean_ens_std']:.4f} "
            f"raw={rec['net_rings_raw']:+6.2f} gate={rec['net_rings_gated']:+6.2f} "
            f"dir={rec['detected_dir']}({rec['dir_match']}) rev={rec['rev_err']} cyc={rec['cyc_err']}",
            flush=True,
        )

    return {
        "per_video": per_video,
        "summary": {
            "mean_q": round(float(np.mean([v["mean_q"] for v in per_video.values()])), 4),
            "mean_q_pass_ratio": round(float(np.mean([v["q_pass_ratio"] for v in per_video.values()])), 4),
            "mean_valid_ratio": round(float(np.mean([v["valid_ratio"] for v in per_video.values()])), 4),
            "mean_ens_std": round(float(np.mean([v["mean_ens_std"] for v in per_video.values()])), 5),
            "mean_r_cons": round(float(np.mean([v["mean_r_cons"] for v in per_video.values()])), 5),
            "mean_rev_err": round(float(np.mean([v["rev_err"] for v in per_video.values() if v["rev_err"] is not None])), 5),
            "mean_cyc_err": round(float(np.mean([v["cyc_err"] for v in per_video.values() if v["cyc_err"] is not None])), 5) if any(v["cyc_err"] is not None for v in per_video.values()) else None,
            "dir_pass": f"{sum(1 for v in per_video.values() if v['dir_match'] == 'PASS')}/3",
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpts", nargs=3, required=True)
    ap.add_argument("--tta", default="d4_4")
    ap.add_argument("--out-json", default=os.path.join(ROOT_DIR, "results", "grid_aug_comparison.json"))
    ap.add_argument("--ext-cache", default=DEFAULT_EXT_CACHE)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for p in args.ckpts:
        m, meta = load_any_model(p, device)
        members.append((m, meta["in_frames"]))
        print(f"  Loaded {os.path.basename(p)} ({meta['arch']}, {meta['in_frames']}f, C={meta['base_ch']})", flush=True)

    print(f"\n=== [{args.tag}] Suite 1: Sim-Val Grid-Hard (1,250 seqs, tta={args.tta}) ===", flush=True)
    val_grid = torch.load(VAL_GRID, map_location="cpu", weights_only=False)
    grid_res = eval_sim_grid(members, val_grid, device, tta_mode=args.tta, bs=16)
    print(f"  Grid-Hard MAE={grid_res['overall_valid_mae']:.5f} acc005={grid_res['overall_acc_005']:.4f} dir={grid_res['overall_dir_acc']:.4f} val_rec={grid_res['overall_valid_recall']:.4f} AUROC={grid_res['wo_auroc']:.4f} F1={grid_res['wo_f1']:.4f}", flush=True)
    for sname, sv in grid_res["per_slice"].items():
        print(f"    {sname:28s}: {sv}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n=== [{args.tag}] Suite 2: Sim-Val v4.3-Hard (2,800 seqs) + B5 Ideal (400 seqs) ===", flush=True)
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    v4_res = eval_sim_v4(members, val_v4, device, tta_mode=args.tta, bs=16)
    b5_res = eval_b5(members, device, tta_mode=args.tta)
    print(f"  v4.3-Hard MAE={v4_res['overall_valid_mae']:.5f} AUROC={v4_res['wo_auroc']:.4f} F1={v4_res['wo_f1']:.4f} | B5 MAE={b5_res['mae_rings']:.5f}", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n=== [{args.tag}] Suite 3: 29-clip Real Phone Dual-Human Gold Benchmark ===", flush=True)
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    index = json.load(open(INDEX_PATH, encoding="utf-8"))["videos"]
    roi_cache, trk_cache = {}, {}
    for entry in manifest:
        sv = entry["source_video"]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, index[sv]["roi_npy"]))
            with open(os.path.join(ROI_DIR, index[sv]["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)
    real_res = eval_real(members, manifest, index, roi_cache, trk_cache, device, tta_mode=args.tta)
    gold_res = compute_gold_metrics(real_res, manifest)
    print(
        f"  Gold strict(n=14)={gold_res['strict_05_n14']['mae']:.3f} | "
        f"all29={gold_res['all_29_mean_ab']['mae']:.3f} (r={gold_res['all_29_mean_ab']['pearson_r']:.5f}, <=2.0:{gold_res['all_29_mean_ab']['within_2_0']*100:.1f}%) | "
        f"unseen8={gold_res['unseen_mean_ab']['mae']:.3f} | static={gold_res['static_osc']['mae']:.3f} | "
        f"C27-32q={gold_res['c27_32_uncount_mean_q']:.3f} | cyc_u3={gold_res['consistency']['cyc_unseen3']}",
        flush=True,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"\n=== [{args.tag}] Suite 4: 8 Real Grid/Crosshair Bilibili Videos ===", flush=True)
    ext_cache = load_or_extract_ext8_cache(args.ext_cache)
    ext8_res = eval_ext8_grid(members, ext_cache, device, tta_mode=args.tta, bs=16)
    print(f"  Ext8 Summary: {ext8_res['summary']}", flush=True)
    if "12" in ext8_res["per_video"] and "sub_30_41s" in ext8_res["per_video"]["12"]:
        print(f"  Ext8 #12 [30-41s] (GT 13-14r): {ext8_res['per_video']['12']['sub_30_41s']}", flush=True)

    payload = json.load(open(args.out_json, encoding="utf-8")) if os.path.isfile(args.out_json) else {}
    payload[args.tag] = {
        "ckpts": args.ckpts,
        "tta": args.tta,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "sim_grid_hard": grid_res,
        "sim_v4_hard": v4_res,
        "b5_ideal": b5_res,
        "real_gold": gold_res,
        "ext8_grid_real": ext8_res,
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[{args.tag}] Saved {args.out_json} (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
