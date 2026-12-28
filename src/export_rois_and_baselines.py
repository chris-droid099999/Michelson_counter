#!/usr/bin/env python3
"""
Milestone M1 (Stage 1 v0 ROI export + strict ±60f disjoint index + R003/R004 baselines):
  1. Runs HeuristicSpotTracker across all 9 smartphone videos, saving stabilized
     192x192 uint8 normalized ROI stacks to data/stabilized_rois/.
  2. Writes disjoint_index.json separating 6 dev videos from 3 unseen test videos
     and excluding [orig_start_frame - 60, orig_end_frame + 60] around all 33 clips.
  3. Runs classical baselines B-Center (R003) and B-Flow (R004) over all 33 clips
     and saves results/baselines_m1.json / results/baselines_m1.csv.
"""

import csv
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import (
    HeuristicSpotTracker,
    crop_square_roi,
    extract_laser_channel,
    normalize_roi_np,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIDEO_DIR = os.path.join(ROOT_DIR, "迈克尔逊视频")
MANIFEST_PATH = os.path.join(ROOT_DIR, "data", "annotation_pack", "clips_manifest.json")
ROI_DIR = os.path.join(ROOT_DIR, "data", "stabilized_rois")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

TEST_UNSEEN_TOKENS = ("SAEA2hA", "SAQvttQ", "SAHCrCg")
GUARD_FRAMES = 60
ROI_SIZE = 192


def short_id(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    return stem if len(stem) <= 12 else f"{stem[:6]}_{stem[-5:]}"


def get_split(filename: str) -> str:
    return "test_unseen" if any(tok in filename for tok in TEST_UNSEEN_TOKENS) else "dev"


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        ls, le = merged[-1]
        if s <= le + 1:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def complement_intervals(total: int, excluded: List[Tuple[int, int]], min_len: int = 16) -> List[List[int]]:
    allowed = []
    cur = 0
    for s, e in excluded:
        if s - cur >= min_len:
            allowed.append([cur, s - 1])
        cur = max(cur, e + 1)
    if total - cur >= min_len:
        allowed.append([cur, total - 1])
    return allowed


def export_all_rois(manifest: List[Dict]) -> Dict:
    os.makedirs(ROI_DIR, exist_ok=True)
    vids = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
    if not vids:
        raise FileNotFoundError(f"No MP4 videos in {VIDEO_DIR}")

    # Collect excluded intervals per video with ±60f guard band
    excl_map: Dict[str, List[Tuple[int, int]]] = {}
    for entry in manifest:
        sv = entry["source_video"]
        s = int(entry["orig_start_frame"]) - GUARD_FRAMES
        e = int(entry["orig_start_frame"]) + int(entry["total_frames"]) - 1 + GUARD_FRAMES
        excl_map.setdefault(sv, []).append((s, e))

    index: Dict[str, Dict] = {}
    print(f"=== [Stage 1 v0] Exporting stabilized {ROI_SIZE}x{ROI_SIZE} ROIs for {len(vids)} videos ===")

    for vp in vids:
        fname = os.path.basename(vp)
        sid = short_id(fname)
        split = get_split(fname)
        npy_path = os.path.join(ROI_DIR, f"{sid}_roi192.npy")
        trk_path = os.path.join(ROI_DIR, f"{sid}_track.json")

        t0 = time.perf_counter()
        cap = cv2.VideoCapture(vp)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tracker = HeuristicSpotTracker(ema_alpha=0.22, lost_gmax_thr=15.0)

        rois_list = []
        cx_arr, cy_arr, half_arr, lost_arr, gmax_arr, center_gex_arr = [], [], [], [], [], []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g_ex = extract_laser_channel(fr, mode="green")
            cx, cy, half, is_lost, g_max = tracker.update(g_ex)
            roi_gex = crop_square_roi(g_ex, cx, cy, half, out_size=ROI_SIZE)
            roi_norm = normalize_roi_np(roi_gex)
            rois_list.append((roi_norm * 255.0).round().astype(np.uint8))

            # Raw 11x11 center patch intensity for B-Center baseline
            c_mid = ROI_SIZE // 2
            center_gex = float(roi_gex[c_mid - 5:c_mid + 6, c_mid - 5:c_mid + 6].mean())

            cx_arr.append(round(cx, 2))
            cy_arr.append(round(cy, 2))
            half_arr.append(int(half))
            lost_arr.append(bool(is_lost))
            gmax_arr.append(round(g_max, 2))
            center_gex_arr.append(round(center_gex, 2))
        cap.release()

        rois_arr = np.stack(rois_list, axis=0)  # [N, 192, 192] uint8
        n_actual = int(rois_arr.shape[0])
        np.save(npy_path, rois_arr)

        # Build strict disjoint mask
        raw_excl = [(max(0, s), min(n_actual - 1, e)) for s, e in excl_map.get(fname, [])]
        merged_excl = merge_intervals(raw_excl)
        allowed_ranges = complement_intervals(n_actual, merged_excl, min_len=16)
        allowed_frames = sum(e - s + 1 for s, e in allowed_ranges)

        # Assert zero overlap with any manifest clip
        for entry in manifest:
            if entry["source_video"] != fname:
                continue
            cs = int(entry["orig_start_frame"])
            ce = cs + int(entry["total_frames"]) - 1
            for a_s, a_e in allowed_ranges:
                assert a_e < cs - GUARD_FRAMES or a_s > ce + GUARD_FRAMES, (
                    f"Leakage detected for {entry['clip_id']}: [{a_s},{a_e}] vs [{cs},{ce}]"
                )

        # Compute jitter std on valid frames
        valid_idx = [i for i, l in enumerate(lost_arr) if not l]
        if len(valid_idx) > 2:
            jitter_cx = float(np.std(np.diff(np.array(cx_arr)[valid_idx])))
            jitter_cy = float(np.std(np.diff(np.array(cy_arr)[valid_idx])))
        else:
            jitter_cx, jitter_cy = 0.0, 0.0
        lost_cnt = sum(lost_arr)

        track_data = {
            "source_video": fname,
            "short_id": sid,
            "split": split,
            "fps": round(fps, 4),
            "n_frames": n_actual,
            "lost_count": lost_cnt,
            "jitter_step_std_px": [round(jitter_cx, 2), round(jitter_cy, 2)],
            "cx": cx_arr,
            "cy": cy_arr,
            "half": half_arr,
            "is_lost": lost_arr,
            "g_max": gmax_arr,
            "center_gex": center_gex_arr,
        }
        with open(trk_path, "w", encoding="utf-8") as f:
            json.dump(track_data, f)

        index[fname] = {
            "short_id": sid,
            "split": split,
            "fps": round(fps, 4),
            "n_frames": n_actual,
            "roi_npy": f"{sid}_roi192.npy",
            "track_json": f"{sid}_track.json",
            "lost_count": lost_cnt,
            "jitter_step_std_px": [round(jitter_cx, 2), round(jitter_cy, 2)],
            "excluded_guard_intervals": [[s, e] for s, e in merged_excl],
            "allowed_unlabeled_ranges": allowed_ranges,
            "allowed_unlabeled_frames": int(allowed_frames),
        }
        print(
            f"  {sid:14s} [{split:11s}] | {n_actual:4d}f | lost={lost_cnt:3d} | "
            f"jitter=({jitter_cx:.2f},{jitter_cy:.2f})px | "
            f"unlabeled_pool={allowed_frames:4d}f | {rois_arr.nbytes/1e6:.1f}MB ({time.perf_counter()-t0:.1f}s)"
        )

    idx_path = os.path.join(ROI_DIR, "disjoint_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump({"guard_frames": GUARD_FRAMES, "roi_size": ROI_SIZE, "videos": index}, f, ensure_ascii=False, indent=2)
    print(f"  Saved disjoint index: {idx_path} (zero-leakage assertions PASSED)")
    return index


def run_b_center(center_sig: np.ndarray, fps: float) -> Dict:
    """
    R003: B-Center baseline (1D center intensity + Hilbert analytic phase).
    NOTE: 1D intensity alone cannot distinguish expanding vs collapsing direction;
    reports unsigned total rings (abs_cycles) and contrast visibility score.
    """
    if len(center_sig) < 8:
        return {"b_center_abs_rings": 0.0, "b_center_visibility": 0.0}
    sm = gaussian_filter1d(center_sig.astype(np.float64), sigma=1.2)
    # Remove very slow baseline drift
    bg = gaussian_filter1d(sm, sigma=max(10.0, fps * 1.5))
    ac = sm - bg
    vis = float(np.std(ac) / (np.mean(sm) + 1e-3))
    if np.std(ac) < 1e-3:
        return {"b_center_abs_rings": 0.0, "b_center_visibility": round(vis, 4)}
    analytic = hilbert(ac)
    phase = np.unwrap(np.angle(analytic))
    # Total cycles traversed (monotonically increasing for analytic signal)
    cycles = float((phase[-1] - phase[0]) / (2.0 * math.pi))
    return {
        "b_center_abs_rings": round(abs(cycles), 3),
        "b_center_visibility": round(vis, 4),
    }


def run_b_flow(rois_u8: np.ndarray, is_lost: List[bool]) -> Dict:
    """
    R004: B-Flow baseline (Farneback dense 2D optical flow projected onto radial vector
    from ROI center, scaled by local radial fringe spatial frequency).
    """
    n, h, w = rois_u8.shape
    if n < 2:
        return {"b_flow_net_rings": 0.0, "b_flow_abs_rings": 0.0, "b_flow_valid_ratio": 0.0}

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - w * 0.5
    dy = yy - h * 0.5
    r = np.hypot(dx, dy) + 1e-5
    ux, uy = dx / r, dy / r
    annulus = (r > 10.0) & (r < h * 0.42)

    net_rings = 0.0
    abs_rings = 0.0
    valid_steps = 0

    for i in range(1, n):
        if is_lost[i] or is_lost[i - 1]:
            continue
        im0 = rois_u8[i - 1]
        im1 = rois_u8[i]
        flow = cv2.calcOpticalFlowFarneback(
            im0, im1, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        v_rad = flow[..., 0] * ux + flow[..., 1] * uy

        # Estimate local radial spatial gradient to weight true fringe edges
        f0 = im0.astype(np.float32) / 255.0
        gx = cv2.Sobel(f0, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f0, cv2.CV_32F, 0, 1, ksize=3)
        g_mag = np.hypot(gx, gy)
        # Approximate local wavelength via |∇I| / (std_I * 2π)
        w_map = np.clip(g_mag - np.percentile(g_mag[annulus], 40), 0.0, None) * annulus
        w_sum = float(w_map.sum())
        if w_sum < 1e-3:
            continue

        # Robust radial displacement (px/frame) converted to phase delta using
        # weighted intensity-derivative proxy: Δφ ≈ -v_rad * k_rad
        v_mean = float((v_rad * w_map).sum() / w_sum)
        # Estimate dominant spatial wavelength from median radial period in ROI
        g_rad = np.abs(gx * ux + gy * uy)
        std_i = float(f0[annulus].std()) + 1e-3
        # For I = 0.5 + 0.5*cos(kx), rms(|dI/dr|) = 0.5 * k / sqrt(2) -> k = 2*sqrt(2)*rms/std*...
        k_est = float(np.clip(g_rad[annulus].mean() / (std_i * 4.0), 0.08, 1.2))
        d_rings = float(np.clip(v_mean * k_est / (2.0 * math.pi), -0.5, 0.5))

        net_rings += d_rings
        abs_rings += abs(d_rings)
        valid_steps += 1

    valid_ratio = valid_steps / max(1, n - 1)
    return {
        "b_flow_net_rings": round(net_rings, 3),
        "b_flow_abs_rings": round(abs_rings, 3),
        "b_flow_valid_ratio": round(valid_ratio, 3),
    }


def run_baselines(manifest: List[Dict], index: Dict) -> List[Dict]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"\n=== [R003 & R004] Running B-Center & B-Flow over {len(manifest)} clips ===")

    # Cache loaded arrays per video
    roi_cache = {}
    trk_cache = {}
    rows = []

    for entry in manifest:
        sv = entry["source_video"]
        info = index[sv]
        if sv not in roi_cache:
            roi_cache[sv] = np.load(os.path.join(ROI_DIR, info["roi_npy"]))
            with open(os.path.join(ROI_DIR, info["track_json"]), "r", encoding="utf-8") as f:
                trk_cache[sv] = json.load(f)

        s = int(entry["orig_count_start_frame"])
        e = int(entry["orig_count_end_frame"])
        rois_clip = roi_cache[sv][s:e + 1]
        lost_clip = trk_cache[sv]["is_lost"][s:e + 1]
        sig_clip = np.array(trk_cache[sv]["center_gex"][s:e + 1], dtype=np.float32)

        bc = run_b_center(sig_clip, info["fps"])
        bf = run_b_flow(rois_clip, lost_clip)

        row = {
            "clip_id": entry["clip_id"],
            "category": entry["category"],
            "split": info["split"],
            "source_video": sv,
            "active_duration_sec": entry["active_duration_sec"],
            "b_center_abs_rings": bc["b_center_abs_rings"],
            "b_center_visibility": bc["b_center_visibility"],
            "b_flow_net_rings": bf["b_flow_net_rings"],
            "b_flow_abs_rings": bf["b_flow_abs_rings"],
            "b_flow_valid_ratio": bf["b_flow_valid_ratio"],
        }
        rows.append(row)
        print(
            f"  {row['clip_id']:7s} [{row['category']:17s}|{row['split']:11s}] | "
            f"B-Center(abs)={row['b_center_abs_rings']:5.2f} vis={row['b_center_visibility']:.3f} | "
            f"B-Flow(net)={row['b_flow_net_rings']:+6.2f} (abs={row['b_flow_abs_rings']:5.2f})"
        )

    out_json = os.path.join(RESULTS_DIR, "baselines_m1.json")
    out_csv = os.path.join(RESULTS_DIR, "baselines_m1.csv")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved baselines: {out_json}, {out_csv}")
    return rows


def main() -> int:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    index = export_all_rois(manifest)
    run_baselines(manifest, index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
