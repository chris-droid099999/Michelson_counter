#!/usr/bin/env python3
"""
Step D: Comprehensive Evaluation Suite for Phase 2 Pilots (and Phase 3/4 candidates).

Evaluates checkpoints on:
  - Sim-Val v3 (none and d4_4 TTA)
  - Sim-Val v4-Hard (all 7 slices + WO_AUROC + WO_F1, none and d4_4 TTA)
  - All 33 real clips (group summaries + individual C27-C32 uncountable stats)
  - Real label-free self-consistency (rev_all, rev_unseen3, cyc_all, cyc_unseen3; none & d4_4)
  - B5 Clean-Ideal (400 ideal circular sequences; none & d4_4)
  - Single-frame RTX 4060 inference latency (none vs d4_4)

Supports both v2 (FringeFlowNet) and v3_deep_aspp (FringeFlowNetV3), 4f and 6f!
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet
from model_fringe_flow_v3 import FringeFlowNetV3
from preprocess import normalize_roi_torch
from sim_michelson import SLICE_NAMES as SLICE_NAMES_V3, _gaussian_blur_2d
from sim_michelson_v4 import SLICE_NAMES_V4
from tta_utils import predict_with_tta

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V3 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val.pt")
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
OUT_JSON = os.path.join(ROOT_DIR, "results", "phase2_pilots_summary.json")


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


def load_any_model(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    arch = str(a.get("arch", "v2"))
    in_frames = int(a.get("in_frames", 4))
    base_ch = int(a.get("base_ch", 32))
    if arch == "v3_deep_aspp":
        model = FringeFlowNetV3(
            in_frames=in_frames,
            base_ch=base_ch,
            head_mode="direct",
            use_aux_quad=True,
            use_stride2_diff=(in_frames >= 6),
        ).to(device)
    else:
        model = FringeFlowNet(
            in_frames=in_frames,
            base_ch=base_ch,
            head_mode=str(a.get("head_mode", "direct")),
            use_aux_quad=(not bool(a.get("no_aux_quad", False))),
        ).to(device)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"arch": arch, "in_frames": in_frames, "base_ch": base_ch, "params_m": round(n_params / 1e6, 3), "step": ck.get("step")}


def get_window_idxs(t: int, n_total: int, in_frames: int) -> List[int]:
    if in_frames == 4:
        offs = [-2, -1, 0, 1]
    else:
        offs = [-3, -2, -1, 0, 1, 2]
    return [max(0, min(n_total - 1, t + o)) for o in offs]


@torch.no_grad()
def eval_sim(model, val_data, slice_names, device, in_frames: int, tta_mode: str = "none", bs: int = 40) -> Dict:
    frames_u8 = val_data["frames_u8"]
    t_total = frames_u8.shape[1]
    if t_total == 6 and in_frames == 4:
        frames_u8 = frames_u8[:, 1:5]
    elif t_total == 4 and in_frames == 6:
        frames_u8 = torch.cat([frames_u8[:, :1], frames_u8, frames_u8[:, -1:]], dim=1)

    dphi_gt = val_data["dphi_gt"]
    q_gt = val_data["q_gt"]
    sid = val_data["meta"]["slice_id"]
    n = len(dphi_gt)

    dphi_pr = torch.zeros(n, dtype=torch.float32)
    q_pr = torch.zeros(n, dtype=torch.float32)
    for s in range(0, n, bs):
        x = frames_u8[s:s + bs].to(device, dtype=torch.float32) / 255.0
        out = predict_with_tta(model, x, tta_mode=tta_mode)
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

    return {
        "overall_valid_mae": round(float(err[q_gt > 0.5].mean().item()), 5),
        "wo_auroc": round(auroc, 4),
        "wo_f1": round(wo_f1, 4),
        "per_slice": per_slice,
    }


@torch.no_grad()
def eval_real_and_consistency(model, manifest, index, roi_cache, trk_cache, device, in_frames: int, tta_mode: str = "none") -> Dict:
    groups = {
        "C01-C04_d04e": [],
        "C06-C09_c104": [],
        "C10-C15_bright_lr": [],
        "C16-C18_saqvt": [],
        "C19-C23_0ff7_ell": [],
        "C24-C26_static_osc": [],
        "C27-C32_uncountable": [],
    }
    uncount_detail = {}
    rev_dev, rev_unseen, cyc_dev, cyc_unseen = [], [], [], []

    for entry in manifest:
        sv = entry["source_video"]
        info = index[sv]
        arr = roi_cache[sv]
        lost = trk_cache[sv]["is_lost"]
        n_total = len(arr)
        s, e = int(entry["orig_count_start_frame"]), int(entry["orig_count_end_frame"])
        ts = list(range(s + 1, e + 1))

        dphi_all = np.zeros(len(ts), dtype=np.float32)
        q_all = np.zeros(len(ts), dtype=np.float32)
        rev_all = np.zeros(len(ts), dtype=np.float32)
        lost_all = np.zeros(len(ts), dtype=bool)
        for b0 in range(0, len(ts), 48):
            bt = ts[b0:b0 + 48]
            x_np = np.empty((len(bt), in_frames, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                idxs = get_window_idxs(t, n_total, in_frames)
                x_np[i] = arr[idxs].astype(np.float32) / 255.0
                mid = in_frames // 2
                lost_all[b0 + i] = lost[idxs[mid - 1]] or lost[idxs[mid]]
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
            uncount_detail[cid] = row

        # Self-consistency on countable clips
        if entry["category"] not in ("demo", "uncountable_alert"):
            pad = 5 if in_frames == 6 else 3
            s2, e2 = s + pad, e - pad
            if e2 > s2:
                cts = np.linspace(s2, e2, min(40, e2 - s2 + 1), dtype=int)
                cts = [int(t) for t in cts if t - pad >= 0 and t + pad < n_total and not any(lost[t - pad:t + pad + 1])]
                if cts:
                    if in_frames == 4:
                        w23 = np.stack([arr[[t - 2, t - 1, t, t + 1]].astype(np.float32) / 255.0 for t in cts])
                        w34 = np.stack([arr[[t - 1, t, t + 1, t + 2]].astype(np.float32) / 255.0 for t in cts])
                        w24 = np.stack([arr[[t - 3, t - 1, t + 1, t + 3]].astype(np.float32) / 255.0 for t in cts])
                    else:
                        w23 = np.stack([arr[[t - 3, t - 2, t - 1, t, t + 1, t + 2]].astype(np.float32) / 255.0 for t in cts])
                        w34 = np.stack([arr[[t - 2, t - 1, t, t + 1, t + 2, t + 3]].astype(np.float32) / 255.0 for t in cts])
                        w24 = np.stack([arr[[t - 5, t - 3, t - 1, t + 1, t + 3, t + 5]].astype(np.float32) / 255.0 for t in cts])
                    o23 = predict_with_tta(model, torch.from_numpy(w23).to(device), tta_mode=tta_mode)
                    o34 = predict_with_tta(model, torch.from_numpy(w34).to(device), tta_mode=tta_mode)
                    o24 = predict_with_tta(model, torch.from_numpy(w24).to(device), tta_mode=tta_mode)
                    o34r = predict_with_tta(model, torch.flip(torch.from_numpy(w34).to(device), dims=[1]), tta_mode=tta_mode)

                    d23 = o23["dphi"].cpu().numpy()
                    d34 = o34["dphi"].cpu().numpy()
                    d24 = o24["dphi"].cpu().numpy()
                    d34r = o34r["dphi"].cpu().numpy()
                    q_ok = (o23["q_prob"].cpu().numpy() > 0.7) & (o34["q_prob"].cpu().numpy() > 0.7) & (o24["q_prob"].cpu().numpy() > 0.7)

                    re = np.abs(np.arctan2(np.sin(d34 + d34r), np.cos(d34 + d34r))) / (2.0 * math.pi)
                    ds = d23 + d34
                    cm = q_ok & (np.abs(ds) < 0.85 * math.pi)
                    ce = np.abs(np.arctan2(np.sin(d24 - ds), np.cos(d24 - ds))) / (2.0 * math.pi)
                    if info["split"] == "dev":
                        rev_dev.extend(re.tolist())
                        if cm.any():
                            cyc_dev.extend(ce[cm].tolist())
                    else:
                        rev_unseen.extend(re.tolist())
                        if cm.any():
                            cyc_unseen.extend(ce[cm].tolist())

    summary = {}
    for g, items in groups.items():
        summary[g] = {
            "mean_abs_net": round(float(np.mean([abs(x["net"]) for x in items])), 3),
            "mean_valid_ratio": round(float(np.mean([x["valid_ratio"] for x in items])), 3),
            "mean_q": round(float(np.mean([x["mean_q"] for x in items])), 3),
        }

    cons = {
        "rev_all": round(float(np.mean(rev_dev + rev_unseen)), 5),
        "rev_unseen3": round(float(np.mean(rev_unseen)), 5),
        "cyc_all": round(float(np.mean(cyc_dev + cyc_unseen)), 5) if (cyc_dev + cyc_unseen) else None,
        "cyc_unseen3": round(float(np.mean(cyc_unseen)), 5) if cyc_unseen else None,
    }
    return {"group_summary": summary, "uncount_detail": uncount_detail, "consistency": cons}


@torch.no_grad()
def eval_b5(model, device, in_frames: int, tta_mode: str = "none", n: int = 400) -> Dict:
    torch.manual_seed(2026)
    img_size = 192
    lin = torch.linspace(-1.0, 1.0, img_size, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    r = torch.sqrt(r2 + 1e-6)
    aperture = torch.sigmoid((1.0 - r / 0.72) * 26.0)
    t_centers = torch.tensor([-1.5, -0.5, 0.5, 1.5] if in_frames == 4 else [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], device=device)

    errs, dir_ok, dir_tot, q_vals = [], 0, 0, []
    bs = 40
    for _ in range(0, n, bs):
        phi0 = torch.empty(bs, device=device).uniform_(-math.pi, math.pi)
        n_rings = torch.empty(bs, device=device).uniform_(3.0, 8.0)
        sign = torch.where(torch.rand(bs, device=device) < 0.5, -1.0, 1.0)
        spd = torch.empty(bs, device=device).uniform_(0.02, 0.32)
        dphi_gt = sign * spd * 2.0 * math.pi
        alpha = (2.0 * math.pi * n_rings) / (0.68 ** 2)
        frames = torch.zeros(bs, in_frames, img_size, img_size, device=device)
        for fi, tc in enumerate(t_centers):
            phi_f = phi0 + dphi_gt * tc
            im = aperture.unsqueeze(0) * (0.45 + 0.32 * torch.cos(phi_f.view(bs, 1, 1) - alpha.view(bs, 1, 1) * r2.unsqueeze(0)))
            im = im + 0.01 * torch.randn_like(im)
            frames[:, fi] = im.clamp(0.0, 1.0)
        frames = _gaussian_blur_2d(frames, 0.5)
        frames = normalize_roi_torch(frames, bg_sigma=24.0, bg_blend=0.35)
        out = predict_with_tta(model, frames, tta_mode=tta_mode)
        pr = out["dphi"]
        e = (torch.atan2(torch.sin(pr - dphi_gt), torch.cos(pr - dphi_gt)).abs() / (2.0 * math.pi)).cpu().numpy()
        errs.extend(e.tolist())
        q_vals.extend(out["q_prob"].cpu().numpy().tolist())
        dir_ok += int(((pr * dphi_gt) > 0).sum().item())
        dir_tot += bs

    ea = np.array(errs)
    return {
        "mae_rings": round(float(ea.mean()), 5),
        "acc_005": round(float((ea <= 0.05).mean()), 4),
        "acc_002": round(float((ea <= 0.02).mean()), 4),
        "dir_acc": round(dir_ok / dir_tot, 4),
        "mean_q": round(float(np.mean(q_vals)), 4),
    }


@torch.no_grad()
def bench_latency(model, device, in_frames: int, tta_mode: str = "none", n_rep: int = 30) -> float:
    x = torch.rand(1, in_frames, 192, 192, device=device)
    for _ in range(5):
        predict_with_tta(model, x, tta_mode=tta_mode)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        predict_with_tta(model, x, tta_mode=tta_mode)
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / n_rep, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--runs", nargs="*", default=[
        "R014_sim2real_best",
        "V2_P0_v2arch_simv4",
        "V2_P1_v3aspp_c32_4f",
        "V2_P2_v3aspp_c48_4f",
        "V2_P3_v3aspp_c32_6f",
    ])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_v3 = torch.load(VAL_V3, map_location="cpu", weights_only=False)
    val_v4 = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        index = json.load(f)["videos"]
    roi_cache, trk_cache = {}, {}
    for entry in manifest:
        sv = entry["source_video"]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, index[sv]["roi_npy"]))
            with open(os.path.join(ROI_DIR, index[sv]["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)

    ckpt_map = {"R014_sim2real_best": os.path.join(ROOT_DIR, "deliverables", "fringe_flow_best.pt")}
    summary = {}
    for name in args.runs:
        cp = ckpt_map.get(name, os.path.join(ROOT_DIR, "runs", name, "best_ema.pt"))
        if not os.path.isfile(cp):
            print(f"[SKIP] {name}: missing {cp}")
            continue
        model, meta = load_any_model(cp, device)
        inf = meta["in_frames"]
        print(f"\n=== Evaluating {name} ({meta['arch']}, {inf}f, C={meta['base_ch']}, {meta['params_m']}M, step={meta['step']}) ===")
        entry = {"meta": meta, "ckpt": cp, "modes": {}}
        for mode in ("none", "d4_4"):
            v3 = eval_sim(model, val_v3, SLICE_NAMES_V3, device, inf, tta_mode=mode)
            v4 = eval_sim(model, val_v4, SLICE_NAMES_V4, device, inf, tta_mode=mode)
            rc = eval_real_and_consistency(model, manifest, index, roi_cache, trk_cache, device, inf, tta_mode=mode)
            b5 = eval_b5(model, device, inf, tta_mode=mode)
            ms = bench_latency(model, device, inf, tta_mode=mode)
            entry["modes"][mode] = {"sim_v3": v3, "sim_v4": v4, "real": rc, "b5": b5, "latency_ms": ms}
            ps4 = v4["per_slice"]
            gs = rc["group_summary"]
            cs = rc["consistency"]
            print(
                f"  [{mode:4s}] V4={v4['overall_valid_mae']:.5f} (ext={ps4['extreme_elliptic_edge']['mae_rings']:.4f} "
                f"spk={ps4['heavy_speckle']['mae_rings']:.4f} nyq={ps4['near_nyquist']['mae_rings']:.4f} "
                f"brt={ps4['bright_lowres_handheld']['mae_rings']:.4f} | wo={ps4['washout_motion_ae']['neg_recall']:.3f} "
                f"bur={ps4['speckle_buried_uncountable']['neg_recall']:.3f} F1={v4['wo_f1']:.4f}) | "
                f"V3={v3['overall_valid_mae']:.5f} | B5={b5['mae_rings']:.5f} | "
                f"rev={cs['rev_all']:.5f}(u3:{cs['rev_unseen3']:.5f}) cyc={cs['cyc_all']} | "
                f"C24-26={gs['C24-C26_static_osc']['mean_abs_net']:.2f} C27-32q={gs['C27-C32_uncountable']['mean_q']:.2f} | {ms:.2f}ms"
            )
        summary[name] = entry

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
