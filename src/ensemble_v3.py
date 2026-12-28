#!/usr/bin/env python3
"""
Heterogeneous 6f + 4f SOTA Ensemble Evaluator with exact D4 x Z2_time TTA.
Automatically slices 6-frame input tensors [B, 6, H, W] -> [:, 1:5] for 4-frame members!
"""

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_v3_suite import compute_auroc, get_window_idxs, load_any_model
from preprocess import normalize_roi_torch
from sim_michelson import _gaussian_blur_2d
from sim_michelson_v4 import SLICE_NAMES_V4
from tta_utils import _apply_view, _get_tta_views, _invert_spatial

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
OUT_JSON = os.path.join(ROOT_DIR, "results", "sota_v2_eval_summary.json")


@torch.no_grad()
def predict_het_ensemble_tta(
    members: List[Tuple[torch.nn.Module, int]],
    x6: torch.Tensor,
    tta_mode: str = "d4_4",
    use_amp: bool = True,
    return_mask: bool = False,
) -> Dict[str, torch.Tensor]:
    """members: list of (model, in_frames) where in_frames in {4, 6}; x6 is [B, 6, H, W]."""
    views = _get_tta_views(tta_mode)
    dev = x6.device
    amp_ok = use_amp and (dev.type == "cuda")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    b = x6.shape[0]
    seed_vecs, vecs_fwd, vecs_rev, qs_all, masks_all = [], [], [], [], []
    for m, inf in members:
        xm = x6 if inf == 6 else x6[:, 1:5]
        m_vecs = []
        for k, hf, tf in views:
            xv = _apply_view(xm, k, hf, tf)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=amp_ok):
                out = m(xv)
            vec = out["vec"].float()
            if tf:
                vec = torch.stack([-vec[:, 0], vec[:, 1]], dim=-1)
                vecs_rev.append(vec)
            else:
                vecs_fwd.append(vec)
            m_vecs.append(vec)
            qs_all.append(torch.sigmoid(out["q_logit"].float()))
            if return_mask:
                masks_all.append(_invert_spatial(torch.sigmoid(out["mask_logit"].float()), k, hf))
        seed_vecs.append(F.normalize(torch.stack(m_vecs, dim=0).mean(dim=0) + 1e-8, dim=-1))

    sv_stack = torch.stack(seed_vecs, dim=0)
    vec_sum = sv_stack.mean(dim=0)
    r_cons = torch.linalg.norm(vec_sum, dim=-1).clamp(0.0, 1.0)
    vec_mean = F.normalize(vec_sum + 1e-8, dim=-1)
    dphi = torch.atan2(vec_mean[:, 0], vec_mean[:, 1])

    if len(members) > 1:
        s_ang = torch.atan2(sv_stack[:, :, 0], sv_stack[:, :, 1])
        diff = torch.atan2(torch.sin(s_ang - dphi.unsqueeze(0)), torch.cos(s_ang - dphi.unsqueeze(0)))
        ens_std = diff.std(dim=0, unbiased=False) / (2.0 * math.pi)
    else:
        ens_std = torch.zeros(b, device=dev, dtype=torch.float32)

    if vecs_fwd and vecs_rev:
        vf = F.normalize(torch.stack(vecs_fwd, dim=0).mean(dim=0) + 1e-8, dim=-1)
        vr = F.normalize(torch.stack(vecs_rev, dim=0).mean(dim=0) + 1e-8, dim=-1)
        rev_err = torch.atan2(vf[:, 0] * vr[:, 1] - vf[:, 1] * vr[:, 0], vf[:, 1] * vr[:, 1] + vf[:, 0] * vr[:, 0]).abs() / (2.0 * math.pi)
    else:
        rev_err = torch.zeros(b, device=dev, dtype=torch.float32)

    res = {"vec": vec_mean, "dphi": dphi, "R_cons": r_cons, "ens_std": ens_std, "rev_err": rev_err, "q_prob": torch.stack(qs_all, dim=0).mean(dim=0)}
    if return_mask:
        res["mask_prob"] = torch.stack(masks_all, dim=0).mean(dim=0)
    return res


@torch.no_grad()
def eval_sim_v4(members, val_data, device, tta_mode="d4_4", bs=40) -> Dict:
    frames_u8, dphi_gt, q_gt, sid = val_data["frames_u8"], val_data["dphi_gt"], val_data["q_gt"], val_data["meta"]["slice_id"]
    n = len(dphi_gt)
    dphi_pr, q_pr = torch.zeros(n), torch.zeros(n)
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
    for idx, name in enumerate(SLICE_NAMES_V4):
        m = sid == idx
        if q_gt[m].mean().item() < 0.1:
            per_slice[name] = {"neg_recall": round(float((q_pr[m] < 0.5).float().mean().item()), 4), "mean_q": round(float(q_pr[m].mean().item()), 4)}
        else:
            e_s = err[m]
            fast = dphi_gt[m].abs() > (0.04 * 2.0 * math.pi)
            dir_acc = float(((dphi_gt[m][fast] * dphi_pr[m][fast]) > 0).float().mean().item()) if fast.any() else 1.0
            per_slice[name] = {"mae_rings": round(float(e_s.mean().item()), 5), "acc_005": round(float((e_s <= 0.05).float().mean().item()), 4), "dir_acc": round(dir_acc, 4), "valid_recall": round(float((q_pr[m] >= 0.5).float().mean().item()), 4)}
    return {"overall_valid_mae": round(float(err[q_gt > 0.5].mean().item()), 5), "wo_auroc": round(auroc, 4), "wo_f1": round(wo_f1, 4), "per_slice": per_slice}


@torch.no_grad()
def eval_b5(members, device, tta_mode="d4_4", n=400) -> Dict:
    torch.manual_seed(2026)
    lin = torch.linspace(-1.0, 1.0, 192, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    r2 = xx ** 2 + yy ** 2
    ap = torch.sigmoid((1.0 - torch.sqrt(r2 + 1e-6) / 0.72) * 26.0)
    t_c = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], device=device)
    errs, dir_ok, dir_tot, q_vals = [], 0, 0, []
    for _ in range(0, n, 40):
        bs = 40
        phi0 = torch.empty(bs, device=device).uniform_(-math.pi, math.pi)
        nr = torch.empty(bs, device=device).uniform_(3.0, 8.0)
        sign = torch.where(torch.rand(bs, device=device) < 0.5, -1.0, 1.0)
        spd = torch.empty(bs, device=device).uniform_(0.02, 0.32)
        dphi_gt = sign * spd * 2.0 * math.pi
        alpha = (2.0 * math.pi * nr) / (0.68 ** 2)
        fr = torch.zeros(bs, 6, 192, 192, device=device)
        for fi, tc in enumerate(t_c):
            im = ap.unsqueeze(0) * (0.45 + 0.32 * torch.cos((phi0 + dphi_gt * tc).view(bs, 1, 1) - alpha.view(bs, 1, 1) * r2.unsqueeze(0)))
            fr[:, fi] = (im + 0.01 * torch.randn_like(im)).clamp(0.0, 1.0)
        fr = normalize_roi_torch(_gaussian_blur_2d(fr, 0.5), bg_sigma=24.0, bg_blend=0.35)
        out = predict_het_ensemble_tta(members, fr, tta_mode=tta_mode)
        pr = out["dphi"]
        errs.extend((torch.atan2(torch.sin(pr - dphi_gt), torch.cos(pr - dphi_gt)).abs() / (2.0 * math.pi)).cpu().numpy().tolist())
        q_vals.extend(out["q_prob"].cpu().numpy().tolist())
        dir_ok += int(((pr * dphi_gt) > 0).sum().item())
        dir_tot += bs
    ea = np.array(errs)
    return {"mae_rings": round(float(ea.mean()), 5), "acc_005": round(float((ea <= 0.05).mean()), 4), "acc_002": round(float((ea <= 0.02).mean()), 4), "dir_acc": round(dir_ok / dir_tot, 4), "mean_q": round(float(np.mean(q_vals)), 4)}


@torch.no_grad()
def eval_real(members, manifest, index, roi_cache, trk_cache, device, tta_mode="d4_4") -> Dict:
    groups = {k: [] for k in ("C01-C04_d04e", "C06-C09_c104", "C10-C15_bright_lr", "C16-C18_saqvt", "C19-C23_0ff7_ell", "C24-C26_static_osc", "C27-C32_uncountable")}
    uncount, rows = {}, []
    rev_dev, rev_u, cyc_dev, cyc_u = [], [], [], []
    for entry in manifest:
        sv = entry["source_video"]
        info = index[sv]
        arr = roi_cache[sv]
        lost = trk_cache[sv]["is_lost"]
        nt = len(arr)
        s, e = int(entry["orig_count_start_frame"]), int(entry["orig_count_end_frame"])
        ts = list(range(s + 1, e + 1))
        dphi_a, q_a, lost_a = np.zeros(len(ts), np.float32), np.zeros(len(ts), np.float32), np.zeros(len(ts), bool)
        for b0 in range(0, len(ts), 48):
            bt = ts[b0:b0 + 48]
            x_np = np.empty((len(bt), 6, 192, 192), np.float32)
            for i, t in enumerate(bt):
                idxs = get_window_idxs(t, nt, 6)
                x_np[i] = arr[idxs].astype(np.float32) / 255.0
                lost_a[b0 + i] = lost[idxs[2]] or lost[idxs[3]]
            out = predict_het_ensemble_tta(members, torch.from_numpy(x_np).to(device), tta_mode=tta_mode)
            dphi_a[b0:b0 + len(bt)] = out["dphi"].cpu().numpy() / (2.0 * math.pi)
            q_a[b0:b0 + len(bt)] = out["q_prob"].cpu().numpy()
        q_a[lost_a] = 0.0
        val = q_a >= 0.5
        row = {"clip_id": entry["clip_id"], "net": round(float(dphi_a[val].sum()), 3), "abs": round(float(np.abs(dphi_a[val]).sum()), 3), "valid_ratio": round(float(val.mean()), 3), "mean_q": round(float(q_a.mean()), 3)}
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
            uncount[cid] = row

        if entry["category"] not in ("demo", "uncountable_alert"):
            s2, e2 = s + 5, e - 5
            if e2 > s2:
                cts = [int(t) for t in np.linspace(s2, e2, min(40, e2 - s2 + 1), dtype=int) if t - 5 >= 0 and t + 5 < nt and not any(lost[t - 5:t + 6])]
                if cts:
                    w23 = torch.from_numpy(np.stack([arr[[t - 3, t - 2, t - 1, t, t + 1, t + 2]].astype(np.float32) / 255.0 for t in cts])).to(device)
                    w34 = torch.from_numpy(np.stack([arr[[t - 2, t - 1, t, t + 1, t + 2, t + 3]].astype(np.float32) / 255.0 for t in cts])).to(device)
                    w24 = torch.from_numpy(np.stack([arr[[t - 5, t - 3, t - 1, t + 1, t + 3, t + 5]].astype(np.float32) / 255.0 for t in cts])).to(device)
                    o23 = predict_het_ensemble_tta(members, w23, tta_mode=tta_mode)
                    o34 = predict_het_ensemble_tta(members, w34, tta_mode=tta_mode)
                    o24 = predict_het_ensemble_tta(members, w24, tta_mode=tta_mode)
                    o34r = predict_het_ensemble_tta(members, torch.flip(w34, dims=[1]), tta_mode=tta_mode)
                    d23, d34, d24, d34r = o23["dphi"].cpu().numpy(), o34["dphi"].cpu().numpy(), o24["dphi"].cpu().numpy(), o34r["dphi"].cpu().numpy()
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
                        rev_u.extend(re.tolist())
                        if cm.any():
                            cyc_u.extend(ce[cm].tolist())

    gs = {g: {"mean_abs_net": round(float(np.mean([abs(x["net"]) for x in it])), 3), "mean_valid_ratio": round(float(np.mean([x["valid_ratio"] for x in it])), 3), "mean_q": round(float(np.mean([x["mean_q"] for x in it])), 3)} for g, it in groups.items()}
    cons = {"rev_all": round(float(np.mean(rev_dev + rev_u)), 5), "rev_unseen3": round(float(np.mean(rev_u)), 5), "cyc_all": round(float(np.mean(cyc_dev + cyc_u)), 5) if (cyc_dev + cyc_u) else None, "cyc_unseen3": round(float(np.mean(cyc_u)), 5) if cyc_u else None}
    return {"group_summary": gs, "uncount_detail": uncount, "consistency": cons, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--modes", nargs="+", default=["none", "rev", "d4_4"])
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for p in args.ckpts:
        m, meta = load_any_model(p, device)
        members.append((m, meta["in_frames"]))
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

    res = {"tag": args.tag, "ckpts": args.ckpts, "modes": {}}
    print(f"=== Evaluating {args.tag} ({[f'{inf}f' for _, inf in members]}) ===", flush=True)
    for mode in args.modes:
        v4 = eval_sim_v4(members, val_v4, device, tta_mode=mode)
        b5 = eval_b5(members, device, tta_mode=mode)
        rc = eval_real(members, manifest, index, roi_cache, trk_cache, device, tta_mode=mode)
        res["modes"][mode] = {"sim_v4": v4, "b5": b5, "real": rc}
        ps, gs, cs = v4["per_slice"], rc["group_summary"], rc["consistency"]
        print(
            f"  [{mode:4s}] V4={v4['overall_valid_mae']:.5f} (ext={ps['extreme_elliptic_edge']['mae_rings']:.4f} "
            f"spk={ps['heavy_speckle']['mae_rings']:.4f} nyq={ps['near_nyquist']['mae_rings']:.4f} brt={ps['bright_lowres_handheld']['mae_rings']:.4f} | "
            f"wo={ps['washout_motion_ae']['neg_recall']:.3f} bur={ps['speckle_buried_uncountable']['neg_recall']:.3f} F1={v4['wo_f1']:.4f}) | "
            f"B5={b5['mae_rings']:.5f} | cyc={cs['cyc_all']}(u3:{cs['cyc_unseen3']}) | "
            f"d04e_v={gs['C01-C04_d04e']['mean_valid_ratio']:.2f} c104_v={gs['C06-C09_c104']['mean_valid_ratio']:.2f} "
            f"sag_v={gs['C24-C26_static_osc']['mean_valid_ratio']:.2f} C24-26={gs['C24-C26_static_osc']['mean_abs_net']:.2f} "
            f"C27-32q={gs['C27-C32_uncountable']['mean_q']:.2f}",
            flush=True,
        )

    existing = json.load(open(args.out, encoding="utf-8")) if os.path.isfile(args.out) else {}
    existing[args.tag] = res
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
