#!/usr/bin/env python3
"""
Zero-shot / checkpoint inference on all 33 real smartphone clips (DEMO_00 + C01..C32).

Outputs:
  - results/real_eval_<tag>.json
  - results/real_eval_<tag>.csv
  - optional Gold scoring if --gold-json is provided
"""

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
INDEX_PATH = os.path.join(ROI_DIR, "disjoint_index.json")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


@torch.no_grad()
def predict_video_segment(
    model: FringeFlowNet,
    rois_u8: np.ndarray,
    is_lost: List[bool],
    s: int,
    e: int,
    device: torch.device,
    in_frames: int = 4,
    bs: int = 64,
    q_thr: float = 0.5,
) -> Dict:
    """
    Predict central transitions dphi_{t-1 -> t} for t in [s+1, e].
    Uses symmetric 4-frame window [t-2, t-1, t, t+1] clamped to video bounds.
    """
    n_total = len(rois_u8)
    ts = list(range(s + 1, e + 1))
    if not ts:
        return {"net_rings": 0.0, "abs_rings": 0.0, "raw_net_rings": 0.0, "valid_ratio": 0.0, "mean_q": 0.0, "dphi_seq": [], "q_seq": []}

    dphi_all = np.zeros(len(ts), dtype=np.float32)
    q_all = np.zeros(len(ts), dtype=np.float32)
    lost_all = np.zeros(len(ts), dtype=bool)

    for b0 in range(0, len(ts), bs):
        bt = ts[b0:b0 + bs]
        if in_frames == 4:
            x_np = np.empty((len(bt), 4, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                idxs = [
                    max(0, min(n_total - 1, t - 2)),
                    max(0, min(n_total - 1, t - 1)),
                    max(0, min(n_total - 1, t)),
                    max(0, min(n_total - 1, t + 1)),
                ]
                x_np[i] = rois_u8[idxs].astype(np.float32) / 255.0
                lost_all[b0 + i] = is_lost[idxs[1]] or is_lost[idxs[2]]
        else:
            x_np = np.empty((len(bt), 2, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                i0 = max(0, min(n_total - 1, t - 1))
                i1 = max(0, min(n_total - 1, t))
                x_np[i] = rois_u8[[i0, i1]].astype(np.float32) / 255.0
                lost_all[b0 + i] = is_lost[i0] or is_lost[i1]

        x = torch.from_numpy(x_np).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(x)
        dphi_all[b0:b0 + len(bt)] = out["dphi"].float().cpu().numpy() / (2.0 * math.pi)
        q_all[b0:b0 + len(bt)] = torch.sigmoid(out["q_logit"].float()).cpu().numpy()

    q_all[lost_all] = 0.0
    valid = q_all >= q_thr
    net_gated = float(dphi_all[valid].sum())
    abs_gated = float(np.abs(dphi_all[valid]).sum())
    raw_net = float(dphi_all.sum())
    return {
        "net_rings": round(net_gated, 3),
        "abs_rings": round(abs_gated, 3),
        "raw_net_rings": round(raw_net, 3),
        "valid_ratio": round(float(valid.mean()), 3),
        "mean_q": round(float(q_all.mean()), 3),
        "dphi_seq": dphi_all.tolist(),
        "q_seq": q_all.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--q-thr", type=float, default=0.5)
    ap.add_argument("--save-seq", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ck.get("args", {})
    model = FringeFlowNet(
        in_frames=int(ck_args.get("in_frames", 4)),
        base_ch=int(ck_args.get("base_ch", 32)),
        head_mode=str(ck_args.get("head_mode", "direct")),
        use_aux_quad=(not bool(ck_args.get("no_aux_quad", False))),
    ).to(device)
    model.load_state_dict(ck.get("ema", ck["model"]))
    model.eval()
    print(f"[RealEval:{args.tag}] ckpt={args.ckpt} (step={ck.get('step')}, best_sim_mae={ck.get('best_mae'):.5f})")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        index = json.load(f)["videos"]

    roi_cache, trk_cache = {}, {}
    rows = []
    seq_dump = {}

    for entry in manifest:
        sv = entry["source_video"]
        info = index[sv]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, info["roi_npy"]))
            with open(os.path.join(ROI_DIR, info["track_json"]), "r", encoding="utf-8") as tf:
                trk_cache[sv] = json.load(tf)

        s = int(entry["orig_count_start_frame"])
        e = int(entry["orig_count_end_frame"])
        res = predict_video_segment(
            model, roi_cache[sv], trk_cache[sv]["is_lost"], s, e, device,
            in_frames=int(ck_args.get("in_frames", 4)), q_thr=args.q_thr,
        )
        row = {
            "clip_id": entry["clip_id"],
            "category": entry["category"],
            "split": info["split"],
            "source_video": sv,
            "active_duration_sec": entry["active_duration_sec"],
            "net_rings": res["net_rings"],
            "abs_rings": res["abs_rings"],
            "raw_net_rings": res["raw_net_rings"],
            "valid_ratio": res["valid_ratio"],
            "mean_q": res["mean_q"],
        }
        rows.append(row)
        if args.save_seq:
            seq_dump[entry["clip_id"]] = {"dphi": res["dphi_seq"], "q": res["q_seq"]}
        print(
            f"  {row['clip_id']:7s} [{row['category']:17s}|{row['split']:11s}] | "
            f"net={row['net_rings']:+7.2f} abs={row['abs_rings']:6.2f} raw={row['raw_net_rings']:+7.2f} | "
            f"valid={row['valid_ratio']:.2f} mean_q={row['mean_q']:.2f}"
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(RESULTS_DIR, f"real_eval_{args.tag}.json")
    out_csv = os.path.join(RESULTS_DIR, f"real_eval_{args.tag}.csv")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "ckpt": args.ckpt, "rows": rows}, f, ensure_ascii=False, indent=2)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.save_seq:
        np.savez_compressed(os.path.join(RESULTS_DIR, f"real_seq_{args.tag}.npz"), **{k: np.array([v["dphi"], v["q"]], dtype=np.float32) for k, v in seq_dump.items()})
    print(f"Saved: {out_json}, {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
