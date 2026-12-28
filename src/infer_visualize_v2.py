#!/usr/bin/env python3
"""
Phase 4 SOTA v2 End-to-End Michelson Interferometer Fringe Counter & Demo Visualizer.

Features:
  - Flagship heterogeneous 3-model ensemble ENS_3het_s2r (M0 6f C48 + M1 6f C32 + M2 4f C32)
    with exact D4 x Z2_time TTA (default: d4_4)
  - Calibrated 5-signal mask-internal hard freeze gate (calibrated on scratch/gate_v2_calib.json):
      1. LOST     : Stage 1 tracker lost
      2. CLIP/FLAT: raw pre-norm clip_frac > 0.078 or raw_span < 12.0 (AE bloom / blackout)
      3. DOG      : mask-internal DoG modulation < 0.55 * dog_ref (eroded core, ignores rim seams)
      4. SPECKLE  : inner_hp_ratio < 0.85 AND inner_dog < 0.031 (speckle burial, C32 ac1e)
      5. UNCERT   : ens_std > 0.08 or R_cons < 0.85 (epistemic disagreement, catches c104 f=1320 burst!)
      6. QNET     : neural q_prob < 0.50
  - Clean header polish (resolves all Helium QA v1/v2 notes):
      - Displays `dphi=FROZEN` (never raw unintegrated dphi!) during WASHOUT/LOST
      - Displays live physical mirror displacement delta_d = (lambda / 2) * NET (um)
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from typing import List

import cv2
import imageio_ffmpeg
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_v3 import predict_het_ensemble_tta
from eval_v3_suite import get_window_idxs, load_any_model
from preprocess import (
    HeuristicSpotTracker,
    crop_square_roi,
    extract_laser_channel,
    normalize_roi_np,
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CKPTS = [
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M0_s2r_best_ema_light.pt"),
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M1_s2r_best_ema_light.pt"),
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M2_s2r_best_ema_light.pt"),
]


def encode_demo_video(out_path: str, width: int, height: int, fps: float, frames: List[np.ndarray]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "22", "-preset", "fast", "-movflags", "+faststart", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err}")
    except Exception:
        proc.kill()
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpts", nargs="+", default=DEFAULT_CKPTS)
    ap.add_argument("--out-video", required=True)
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--channel", choices=["auto", "green", "red", "gray"], default="auto")
    ap.add_argument("--tta-mode", choices=["none", "rev", "d4_4", "d4_8"], default="d4_4")
    ap.add_argument("--wavelength-nm", type=float, default=532.0)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--duration-sec", type=float, default=0.0)
    ap.add_argument("--q-thr", type=float, default=0.50)
    ap.add_argument("--clip-thr", type=float, default=0.078)
    ap.add_argument("--dog-rel-thr", type=float, default=0.45)
    ap.add_argument("--dog-abs-thr", type=float, default=0.0305)
    ap.add_argument("--spk-hpr-thr", type=float, default=0.85)
    ap.add_argument("--spk-dog-thr", type=float, default=0.032)
    ap.add_argument("--spk-hold-frames", type=int, default=6)
    ap.add_argument("--ens-std-thr", type=float, default=0.08)
    ap.add_argument("--rcons-thr", type=float, default=0.85)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for p in args.ckpts:
        m, meta = load_any_model(p, device)
        members.append((m, meta["in_frames"]))

    cap = cv2.VideoCapture(args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    s_f = max(0, int(round(args.start_sec * fps)))
    e_f = total_f - 1 if args.duration_sec <= 0 else min(total_f - 1, s_f + int(round(args.duration_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)

    tracker = HeuristicSpotTracker(ema_alpha=0.22, lost_gmax_thr=15.0)
    raw_frames, rois_ch, rois_norm, boxes, lost_flags = [], [], [], [], []
    clip_fracs, raw_spans = [], []
    while len(raw_frames) <= (e_f - s_f):
        ok, fr = cap.read()
        if not ok:
            break
        ch = extract_laser_channel(fr, mode=args.channel)
        cx, cy, half, is_lost, _ = tracker.update(ch)
        roi_ch = crop_square_roi(ch, cx, cy, half, out_size=192)
        roi_bgr_192 = crop_square_roi(fr, cx, cy, half, out_size=192)
        roi_n = normalize_roi_np(roi_ch)

        clip_frac = float((roi_bgr_192.max(axis=2) >= 248).mean())
        p2, p98 = float(np.percentile(roi_ch, 2.0)), float(np.percentile(roi_ch, 98.0))
        raw_frames.append(fr)
        rois_ch.append(roi_ch)
        rois_norm.append(roi_n)
        boxes.append((cx, cy, half))
        lost_flags.append(is_lost)
        clip_fracs.append(clip_frac)
        raw_spans.append(p98 - p2)
    cap.release()

    n = len(raw_frames)
    rois_arr = np.stack(rois_norm, axis=0)
    dphi = np.zeros(n, dtype=np.float32)
    q_prob = np.ones(n, dtype=np.float32)
    ens_std = np.zeros(n, dtype=np.float32)
    r_cons = np.ones(n, dtype=np.float32)
    inner_dog = np.full(n, -1.0, dtype=np.float32)
    inner_hpr = np.full(n, -1.0, dtype=np.float32)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

    with torch.no_grad():
        for b0 in range(1, n, 24):
            bt = list(range(b0, min(n, b0 + 24)))
            x_np = np.empty((len(bt), 6, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                x_np[i] = rois_arr[get_window_idxs(t, n, 6)]
            out = predict_het_ensemble_tta(members, torch.from_numpy(x_np).to(device), tta_mode=args.tta_mode, return_mask=True)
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

    valid_dog = [inner_dog[i] for i in range(1, n) if inner_dog[i] > 0 and not lost_flags[i] and clip_fracs[i] < args.clip_thr]
    dog_ref = float(np.percentile(valid_dog, 75)) if valid_dog else 0.0

    # 5-signal mask-internal hard freeze classification
    phys_wo = [False] * n
    reasons = ["OK"] * n
    for i in range(n):
        rs = []
        if lost_flags[i] or (i > 0 and lost_flags[i - 1]):
            rs.append("LOST")
        if clip_fracs[i] > args.clip_thr:
            phys_wo[i] = True
            rs.append("CLIP")
        if raw_spans[i] < 12.0:
            phys_wo[i] = True
            rs.append("FLAT")
        if dog_ref > 0.02 and inner_dog[i] >= 0.0 and inner_dog[i] < max(args.dog_abs_thr, args.dog_rel_thr * dog_ref):
            phys_wo[i] = True
            rs.append("DOG" if inner_dog[i] >= args.dog_abs_thr else "SPECKLE")
        if inner_hpr[i] >= 0.0 and inner_hpr[i] < args.spk_hpr_thr and inner_dog[i] < args.spk_dog_thr:
            phys_wo[i] = True
            if "SPECKLE" not in rs:
                rs.append("SPECKLE")
        if ens_std[i] > args.ens_std_thr or r_cons[i] < args.rcons_thr:
            phys_wo[i] = True
            rs.append("UNCERT")
        if q_prob[i] < args.q_thr:
            rs.append("QNET")
        if rs:
            reasons[i] = "+".join(rs)

    # Apply temporal hysteresis on SPECKLE-buried frames (require K consecutive clean frames to unfreeze)
    spk_flag = [("SPECKLE" in r) for r in reasons]
    # Also bridge small isolated non-speckle gaps if video is majority speckle-buried (>60%)
    if sum(spk_flag) > 0.60 * max(1, n - 1):
        for i in range(n):
            phys_wo[i] = True
            if "SPECKLE" not in reasons[i]:
                reasons[i] = "SPECKLE" if reasons[i] == "OK" else ("SPECKLE+" + reasons[i])
    else:
        clean_streak = args.spk_hold_frames
        for i in range(n):
            if spk_flag[i]:
                clean_streak = 0
            else:
                clean_streak += 1
                if clean_streak < args.spk_hold_frames:
                    phys_wo[i] = True
                    if "SPECKLE" not in reasons[i]:
                        reasons[i] = "SPECKLE" if reasons[i] == "OK" else ("SPECKLE+" + reasons[i])

    # Integrate with 1-frame dilation on hard physical washouts
    cum = np.zeros(n, dtype=np.float32)
    states = []
    frozen_cnt = 0
    for i in range(n):
        adj_wo = phys_wo[i] or (i > 0 and phys_wo[i - 1])
        if lost_flags[i]:
            st = "LOST"
            inc = 0.0
            frozen_cnt += 1
        elif adj_wo or q_prob[i] < args.q_thr:
            st = "WASHOUT"
            if reasons[i] == "OK" and i > 0:
                reasons[i] = reasons[i - 1]
            inc = 0.0
            frozen_cnt += 1
        elif q_prob[i] < 0.72:
            st = "LOW-SNR"
            inc = float(dphi[i])
        else:
            st = "VALID"
            inc = float(dphi[i])
        states.append(st)
        cum[i] = (cum[i - 1] if i > 0 else 0.0) + inc

    # Render crisp 960x456 H.264 overlay video
    OUT_W, OUT_H = 960, 456
    um_per_ring = (args.wavelength_nm * 1e-3) * 0.5
    c_min, c_max = float(cum.min()), float(cum.max())
    c_span = max(2.0, c_max - c_min)
    pad_l, pad_r, wf_t, wf_b = 50, 20, 352, 434
    out_frames = []

    for i in range(n):
        canvas = np.full((OUT_H, OUT_W, 3), (18, 20, 24), dtype=np.uint8)
        st = states[i]
        bar_col = (28, 128, 52) if st == "VALID" else ((35, 130, 175) if st == "LOW-SNR" else (40, 45, 185))
        cv2.rectangle(canvas, (0, 0), (OUT_W, 44), bar_col, -1)

        disp_um = cum[i] * um_per_ring
        dphi_disp = 0.0 if abs(float(dphi[i])) < 0.0005 else float(dphi[i])
        c_min_d = 0.0 if abs(c_min) < 0.05 else c_min
        c_max_d = 0.0 if abs(c_max) < 0.05 else c_max
        if st in ("WASHOUT", "LOST"):
            dphi_txt = "dphi=FROZEN"
            tag_short = reasons[i].split("+")[0] if reasons[i] != "OK" else st
            dir_txt = f"[{st}:{tag_short}]"
            q_txt = "q=--" if any(k in reasons[i] for k in ("LOST", "CLIP", "FLAT")) else f"q={q_prob[i]:.2f}"
        else:
            dphi_txt = f"dphi={dphi_disp:+.3f} r/f"
            base_dir = "EXPAND(+)" if dphi[i] > 0.015 else ("CONTRACT(-)" if dphi[i] < -0.015 else "HOLD(0)")
            dir_txt = f"{base_dir} [LOW-SNR]" if st == "LOW-SNR" else base_dir
            q_txt = f"q={q_prob[i]:.2f}"

        cv2.putText(
            canvas,
            f"NET={cum[i]:+7.2f} r ({disp_um:+6.2f} um) | {dphi_txt} | {dir_txt} | {q_txt} s={ens_std[i]:.3f}",
            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(canvas, f"f={s_f+i}", (OUT_W - 88, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)

        fr = raw_frames[i]
        sc = min(400 / src_w, 270 / src_h)
        nw, nh = int(round(src_w * sc)), int(round(src_h * sc))
        thumb = cv2.resize(fr, (nw, nh))
        cx, cy, half = boxes[i]
        cv2.rectangle(
            thumb,
            (int((cx - half) * sc), int((cy - half) * sc)),
            (int((cx + half) * sc), int((cy + half) * sc)),
            (255, 230, 0) if st in ("VALID", "LOW-SNR") else (0, 0, 255),
            2,
        )
        ox = 20 + (400 - nw) // 2
        oy = 56 + (270 - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = thumb

        roi_bgr = crop_square_roi(fr, cx, cy, half, out_size=260)
        canvas[61:321, 440:700] = roi_bgr
        cv2.rectangle(canvas, (440, 61), (700, 321), bar_col, 2)
        cv2.putText(canvas, "Tracked ROI", (448, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA)

        roi_u8 = (rois_arr[i] * 255.0).round().astype(np.uint8)
        roi_g = cv2.resize(cv2.cvtColor(roi_u8, cv2.COLOR_GRAY2BGR), (220, 220))
        canvas[81:301, 720:940] = roi_g
        cv2.rectangle(canvas, (720, 81), (940, 301), (100, 110, 125), 1)
        cv2.putText(canvas, "Model Input (3-Model+D4)", (722, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 220), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (pad_l, wf_t), (OUT_W - pad_r, wf_b), (55, 60, 70), 1)
        if c_min < 0.0 < c_max:
            y0 = wf_b - 4 - int(round((0.0 - c_min) / c_span * (wf_b - wf_t - 8)))
            for xx in range(pad_l, OUT_W - pad_r, 8):
                cv2.line(canvas, (xx, y0), (min(OUT_W - pad_r, xx + 4), y0), (90, 95, 105), 1)
        if i > 0:
            for k in range(1, i + 1):
                px0 = pad_l + int(round((k - 1) / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
                py0 = wf_b - 4 - int(round((cum[k - 1] - c_min) / c_span * (wf_b - wf_t - 8)))
                px1 = pad_l + int(round(k / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
                py1 = wf_b - 4 - int(round((cum[k] - c_min) / c_span * (wf_b - wf_t - 8)))
                seg_col = (55, 65, 240) if states[k] in ("WASHOUT", "LOST") else (90, 240, 130)
                cv2.line(canvas, (px0, py0), (px1, py1), seg_col, 2, cv2.LINE_AA)
        cur_x = pad_l + int(round(i / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
        cv2.line(canvas, (cur_x, wf_t), (cur_x, wf_b), (60, 70, 255), 2)
        cv2.putText(
            canvas,
            f"Cumulative Rings ({c_min_d:+.1f}..{c_max_d:+.1f})  [frozen={frozen_cnt}/{n}f | dog_ref={dog_ref:.3f}]",
            (pad_l + 6, wf_t - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 210, 220), 1, cv2.LINE_AA,
        )
        out_frames.append(canvas)

    encode_demo_video(args.out_video, OUT_W, OUT_H, fps, out_frames)
    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_sec", "dphi_rings", "cum_rings", "disp_um", "q_prob", "ens_std", "r_cons", "inner_dog", "inner_hpr", "state", "reason"])
            for i in range(n):
                w.writerow([s_f + i, f"{(s_f+i)/fps:.3f}", f"{dphi[i]:.5f}", f"{cum[i]:.4f}", f"{cum[i]*um_per_ring:.4f}", f"{q_prob[i]:.4f}", f"{ens_std[i]:.5f}", f"{r_cons[i]:.4f}", f"{inner_dog[i]:.4f}", f"{inner_hpr[i]:.4f}", states[i], reasons[i]])

    print(f"[DemoV2] {os.path.basename(args.video)} -> {os.path.basename(args.out_video)} ({n}f, net={cum[-1]:+.2f}r ({cum[-1]*um_per_ring:+.2f}um), frozen={frozen_cnt}/{n}f, elapsed={time.perf_counter()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
