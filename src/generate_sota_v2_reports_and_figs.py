#!/usr/bin/env python3
"""
Step 4b: Gold-leaderboard-compatible exports + publication-ready comparison & sensitivity figures.
  - Exports results/real_eval_SOTA_v2_ENS_3het_pre_d4_4.{json,csv}
  - Exports results/real_eval_SOTA_v2_ENS_3het_s2r_d4_4.{json,csv}
  - Generates results/figures/v1_vs_v2_sota_comparison.png
  - Generates results/figures/b4_sensitivity_v2.png (on local Sim-Val v4.3-Hard)
"""

import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_v3 import predict_het_ensemble_tta
from eval_v3_suite import load_any_model
from sim_michelson_v4 import generate_fixed_val_v4

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
INDEX_PATH = os.path.join(ROOT_DIR, "data", "stabilized_rois", "disjoint_index.json")
SOTA_SUM = os.path.join(RESULTS_DIR, "sota_v2_eval_summary.json")
P2_SUM = os.path.join(RESULTS_DIR, "phase2_pilots_summary.json")
VAL_V4 = os.path.join(ROOT_DIR, "data", "sim_val", "michelson_sim_val_v4_hard.pt")


def export_gold_schema(tag_key: str, out_tag: str, sota: dict, manifest_map: dict, index: dict):
    rows_in = sota[tag_key]["modes"]["d4_4"]["real"]["rows"]
    rows_out = []
    for r in rows_in:
        cid = r["clip_id"]
        me = manifest_map[cid]
        sv = me["source_video"]
        rows_out.append({
            "clip_id": cid,
            "category": me["category"],
            "split": index[sv]["split"],
            "source_video": sv,
            "active_duration_sec": me["active_duration_sec"],
            "net_rings": r["net"],
            "abs_rings": r["abs"],
            "raw_net_rings": r["net"],
            "valid_ratio": r["valid_ratio"],
            "mean_q": r["mean_q"],
        })
    out_j = os.path.join(RESULTS_DIR, f"real_eval_{out_tag}.json")
    out_c = os.path.join(RESULTS_DIR, f"real_eval_{out_tag}.csv")
    with open(out_j, "w", encoding="utf-8") as f:
        json.dump({"tag": out_tag, "ckpt": "deliverables/sota_v2/*", "rows": rows_out}, f, ensure_ascii=False, indent=2)
    with open(out_c, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"Exported Gold-compatible: {out_j}")


def make_comparison_fig(p2: dict, sota: dict):
    os.makedirs(FIG_DIR, exist_ok=True)
    v1 = p2["R014_sim2real_best"]["modes"]["none"]
    v2 = sota["ENS_3het_s2r"]["modes"]["d4_4"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=160)

    # Left: Phase error (MAE rings/frame, lower is better)
    labels = ["v4.3-Hard\nALL", "Extreme\nEllipse", "Heavy\nSpeckle", "Near\nNyquist", "Bright\nLow-Res", "B5 Ideal\nCircular", "Real Unseen\nCyc"]
    v1_vals = [
        v1["sim_v4"]["overall_valid_mae"],
        v1["sim_v4"]["per_slice"]["extreme_elliptic_edge"]["mae_rings"],
        v1["sim_v4"]["per_slice"]["heavy_speckle"]["mae_rings"],
        v1["sim_v4"]["per_slice"]["near_nyquist"]["mae_rings"],
        v1["sim_v4"]["per_slice"]["bright_lowres_handheld"]["mae_rings"],
        v1["b5"]["mae_rings"],
        v1["real"]["consistency"]["cyc_unseen3"],
    ]
    v2_vals = [
        v2["sim_v4"]["overall_valid_mae"],
        v2["sim_v4"]["per_slice"]["extreme_elliptic_edge"]["mae_rings"],
        v2["sim_v4"]["per_slice"]["heavy_speckle"]["mae_rings"],
        v2["sim_v4"]["per_slice"]["near_nyquist"]["mae_rings"],
        v2["sim_v4"]["per_slice"]["bright_lowres_handheld"]["mae_rings"],
        v2["b5"]["mae_rings"],
        v2["real"]["consistency"]["cyc_unseen3"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    ax = axes[0]
    b1 = ax.bar(x - w / 2, v1_vals, w, label="v1 R014 (4f, Sim v3)", color="#8c9bb0")
    b2 = ax.bar(x + w / 2, v2_vals, w, label="v2 SOTA ENS_3het_s2r + d4_4", color="#1b7f5a")
    for r in b2:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.0007, f"{r.get_height():.4f}", ha="center", va="bottom", fontsize=7, color="#0f5132", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Error (rings / frame) — Lower is Better")
    ax.set_title("Phase Error: v1 vs v2 SOTA (3-Model Heterogeneous + D4 TTA)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)

    # Right: Uncountable / Quality Detection (higher is better)
    qlabels = ["WO_AUROC", "WO_F1", "Washout\nRecall", "Speckle-Buried\nRecall", "Real d04e\nValid", "Real c104\nValid", "Real SAG33\nValid"]
    v1_q = [
        v1["sim_v4"]["wo_auroc"],
        v1["sim_v4"]["wo_f1"],
        v1["sim_v4"]["per_slice"]["washout_motion_ae"]["neg_recall"],
        v1["sim_v4"]["per_slice"]["speckle_buried_uncountable"]["neg_recall"],
        v1["real"]["group_summary"]["C01-C04_d04e"]["mean_valid_ratio"],
        v1["real"]["group_summary"]["C06-C09_c104"]["mean_valid_ratio"],
        v1["real"]["group_summary"]["C24-C26_static_osc"]["mean_valid_ratio"],
    ]
    v2_q = [
        v2["sim_v4"]["wo_auroc"],
        v2["sim_v4"]["wo_f1"],
        v2["sim_v4"]["per_slice"]["washout_motion_ae"]["neg_recall"],
        v2["sim_v4"]["per_slice"]["speckle_buried_uncountable"]["neg_recall"],
        v2["real"]["group_summary"]["C01-C04_d04e"]["mean_valid_ratio"],
        v2["real"]["group_summary"]["C06-C09_c104"]["mean_valid_ratio"],
        v2["real"]["group_summary"]["C24-C26_static_osc"]["mean_valid_ratio"],
    ]
    xq = np.arange(len(qlabels))
    ax2 = axes[1]
    ax2.bar(xq - w / 2, v1_q, w, label="v1 R014 (4f, Sim v3)", color="#8c9bb0")
    bq2 = ax2.bar(xq + w / 2, v2_q, w, label="v2 SOTA ENS_3het_s2r + d4_4", color="#2563eb")
    for r in bq2:
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=7, color="#1e3a8a", fontweight="bold")
    ax2.set_xticks(xq); ax2.set_xticklabels(qlabels, fontsize=8)
    ax2.set_ylim(0, 1.13)
    ax2.set_ylabel("Score / Recall — Higher is Better")
    ax2.set_title("Washout & Speckle-Burial Detection + Real Retention")
    ax2.grid(axis="y", alpha=0.3); ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "v1_vs_v2_sota_comparison.png")
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"Saved comparison figure: {out_p}")


@torch.no_grad()
def make_b4_v2_fig():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Ensure local v4_hard is Sim v4.3 matching cloud seed=2027
    if os.path.isfile(VAL_V4):
        ver = torch.load(VAL_V4, map_location="cpu", weights_only=False).get("sim_version", "")
    else:
        ver = ""
    if "v4.3" not in str(ver):
        print(f"Regenerating local Sim-Val v4.3-Hard (was '{ver}')...")
        generate_fixed_val_v4(VAL_V4, per_slice=400, num_frames=6, seed=2027, device=str(device))

    val = torch.load(VAL_V4, map_location="cpu", weights_only=False)
    sota_dir = os.path.join(ROOT_DIR, "deliverables", "sota_v2")
    members = [
        (load_any_model(os.path.join(sota_dir, "SOTA_M0_s2r_best_ema_light.pt"), device)[0], 6),
        (load_any_model(os.path.join(sota_dir, "SOTA_M1_s2r_best_ema_light.pt"), device)[0], 6),
        (load_any_model(os.path.join(sota_dir, "SOTA_M2_s2r_best_ema_light.pt"), device)[0], 4),
    ]
    frames_u8, dphi_gt, q_gt, meta = val["frames_u8"], val["dphi_gt"], val["q_gt"], val["meta"]
    n = len(dphi_gt)
    dphi_pr, q_pr = torch.zeros(n), torch.zeros(n)
    for s in range(0, n, 40):
        x = frames_u8[s:s + 40].to(device, dtype=torch.float32) / 255.0
        out = predict_het_ensemble_tta(members, x, tta_mode="d4_4")
        dphi_pr[s:s + 40] = out["dphi"].cpu()
        q_pr[s:s + 40] = out["q_prob"].cpu()

    err = (torch.atan2(torch.sin(dphi_pr - dphi_gt), torch.cos(dphi_pr - dphi_gt)).abs() / (2.0 * math.pi)).numpy()
    valid = q_gt.numpy() > 0.5
    spd, ell, spk, q_np = meta["speed_rings"].numpy(), meta["ellipticity"].numpy(), meta["speckle"].numpy(), q_pr.numpy()

    def bstat(x, edges, mask=None):
        out = []
        mb = np.ones_like(x, bool) if mask is None else mask
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = mb & (x >= lo) & (x < hi)
            if m.sum() == 0:
                continue
            out.append({"c": float(0.5 * (lo + hi)), "mae": float(err[m].mean()), "p90": float(np.percentile(err[m], 90)), "q": float(q_np[m].mean())})
        return out

    s_spd = bstat(spd, [0.0, 0.05, 0.12, 0.20, 0.30, 0.40, 0.50], mask=valid)
    s_q = bstat(spd, [0.0, 0.10, 0.25, 0.40, 0.55, 1.0, 2.5], mask=None)
    s_ell = bstat(ell, [1.0, 1.25, 1.50, 1.75, 2.00, 2.25], mask=valid)
    s_spk = bstat(spk, [0.04, 0.10, 0.15, 0.20, 0.25, 0.32], mask=valid)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), dpi=160)
    def pcurve(ax, bs, xl, title, vline=None):
        xs, ys, p90 = [b["c"] for b in bs], [b["mae"] for b in bs], [b["p90"] for b in bs]
        ax.plot(xs, ys, "-o", lw=2, color="#1b7f5a", label="v2 SOTA MAE (r/f)")
        ax.fill_between(xs, ys, p90, alpha=0.18, color="#1b7f5a", label="MAE to P90")
        if vline:
            ax.axvline(vline[0], color="#dc2626", ls="--", lw=1.4, label=vline[1])
        ax.set_xlabel(xl); ax.set_ylabel("Phase Error (r/f)"); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)

    pcurve(axes[0, 0], s_spd, "Speed (rings / frame)", "v2 Error vs Motion Speed (Valid)", (0.5, "Nyquist 0.5 r/f (~4.0 um/s)"))
    pcurve(axes[0, 1], s_ell, "Ellipse Aspect Ratio", "v2 Error vs Ellipticity (Valid)")
    pcurve(axes[1, 0], s_spk, "Speckle Amplitude", "v2 Error vs Clumpy Speckle (Valid)")

    axq = axes[1, 1]
    axq.plot([b["c"] for b in s_q], [b["q"] for b in s_q], "-s", lw=2, color="#2563eb", label="Mean Quality Gate q_t")
    axq.axvline(0.5, color="#dc2626", ls="--", lw=1.4, label="Nyquist 0.5 r/f")
    axq.axhline(0.5, color="#6b7280", ls=":", lw=1.2, label="Freeze Threshold (0.5)")
    axq.set_xlabel("Speed (rings / frame)"); axq.set_ylabel("Quality Score q_t"); axq.set_title("v2 Quality Gate Drop-Off Across Nyquist")
    axq.set_ylim(-0.05, 1.05); axq.grid(alpha=0.3); axq.legend(fontsize=8)

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "b4_sensitivity_v2.png")
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"Saved B4 v2 sensitivity figure: {out_p}")


def main():
    p2 = json.load(open(P2_SUM, encoding="utf-8"))
    sota = json.load(open(SOTA_SUM, encoding="utf-8"))
    manifest_map = {e["clip_id"]: e for e in json.load(open(MANIFEST_PATH, encoding="utf-8"))}
    index = json.load(open(INDEX_PATH, encoding="utf-8"))["videos"]
    export_gold_schema("ENS_3het_pre", "SOTA_v2_ENS_3het_pre_d4_4", sota, manifest_map, index)
    export_gold_schema("ENS_3het_s2r", "SOTA_v2_ENS_3het_s2r_d4_4", sota, manifest_map, index)
    make_comparison_fig(p2, sota)
    make_b4_v2_fig()


if __name__ == "__main__":
    main()
