#!/usr/bin/env python3
"""
Production end-to-end Michelson interferometer fringe counter & demo visualizer.

Takes ANY raw MP4 (supports green 532nm, red 632.8nm, gray, or auto channel),
runs Stage 1 anti-ghost tracking + symmetric 4-frame FringeFlowNet + quality gating,
and writes:
  - H.264 browser-playable annotated demo MP4
  - Per-frame JSON/CSV log (net count, fractional phase, direction, quality state)
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from typing import List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet
from preprocess import (
    HeuristicSpotTracker,
    crop_square_roi,
    extract_laser_channel,
    normalize_roi_np,
)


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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-video", required=True)
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--channel", choices=["auto", "green", "red", "gray"], default="auto")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--duration-sec", type=float, default=0.0, help="0 = full video")
    ap.add_argument("--q-thr", type=float, default=0.5)
    args = ap.parse_args()

    t0 = time.perf_counter()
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

    cap = cv2.VideoCapture(args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    s_f = max(0, int(round(args.start_sec * fps)))
    e_f = total_f - 1 if args.duration_sec <= 0 else min(total_f - 1, s_f + int(round(args.duration_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)

    tracker = HeuristicSpotTracker(ema_alpha=0.22, lost_gmax_thr=15.0)
    raw_frames, rois_norm, boxes, lost_flags = [], [], [], []
    clip_fracs, grad_ratios, raw_spans = [], [], []
    while len(raw_frames) <= (e_f - s_f):
        ok, fr = cap.read()
        if not ok:
            break
        ch = extract_laser_channel(fr, mode=args.channel)
        cx, cy, half, is_lost, _ = tracker.update(ch)
        roi_ch = crop_square_roi(ch, cx, cy, half, out_size=192)
        roi_bgr_192 = crop_square_roi(fr, cx, cy, half, out_size=192)
        roi_n = normalize_roi_np(roi_ch)

        # Raw physical washout / AE-bloom diagnostics (computed BEFORE percentile normalization)
        clip_frac = float((roi_bgr_192.max(axis=2) >= 248).mean())
        p2, p98 = float(np.percentile(roi_ch, 2.0)), float(np.percentile(roi_ch, 98.0))
        gx = cv2.Sobel(roi_ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_ch, cv2.CV_32F, 0, 1, ksize=3)
        # Focus gradient check inside bright active spot
        m_spot = roi_ch > max(10.0, p98 * 0.35)
        if m_spot.sum() > 150:
            # High-pass radial/local modulation relative to spot intensity
            blur_ch = cv2.GaussianBlur(roi_ch, (0, 0), sigmaX=6.0)
            hp_std = float(np.std((roi_ch - blur_ch)[m_spot])) / (float(np.mean(roi_ch[m_spot])) + 1e-3)
        else:
            hp_std = 0.0

        raw_frames.append(fr)
        rois_norm.append(roi_n)
        boxes.append((cx, cy, half))
        lost_flags.append(is_lost)
        clip_fracs.append(clip_frac)
        grad_ratios.append(hp_std)
        raw_spans.append(p98 - p2)
    cap.release()

    n = len(raw_frames)
    rois_arr = np.stack(rois_norm, axis=0)  # [N, 192, 192]
    dphi = np.zeros(n, dtype=np.float32)
    q_prob = np.ones(n, dtype=np.float32)

    with torch.no_grad():
        for b0 in range(1, n, 64):
            bt = list(range(b0, min(n, b0 + 64)))
            x_np = np.empty((len(bt), 4, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                idxs = [max(0, min(n - 1, t - 2)), max(0, min(n - 1, t - 1)), t, min(n - 1, t + 1)]
                x_np[i] = rois_arr[idxs]
            x = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(x)
            dphi[b0:b0 + len(bt)] = out["dphi"].float().cpu().numpy() / (2.0 * math.pi)
            q_prob[b0:b0 + len(bt)] = torch.sigmoid(out["q_logit"].float()).cpu().numpy()

    # Robust reference fringe modulation depth (upper quartile of non-lost frames)
    valid_hp = [grad_ratios[i] for i in range(n) if not lost_flags[i] and clip_fracs[i] < 0.08]
    hp_ref = float(np.percentile(valid_hp, 75)) if valid_hp else 0.10

    phys_washout = [False] * n
    for i in range(n):
        is_clipped = clip_fracs[i] > 0.10
        is_flat_blur = (raw_spans[i] < 12.0) or (hp_ref > 0.04 and grad_ratios[i] < 0.62 * hp_ref)
        if is_clipped or is_flat_blur:
            phys_washout[i] = True
            q_prob[i] = min(float(q_prob[i]), 0.15)
        if lost_flags[i] or (i > 0 and lost_flags[i - 1]):
            q_prob[i] = 0.0

    # Integrate valid steps (also dilate washout freeze by ±1 frame for clean transitions)
    cum = np.zeros(n, dtype=np.float32)
    states = []
    frozen_cnt = 0
    for i in range(n):
        adj_wo = phys_washout[i] or (i > 0 and phys_washout[i - 1])
        if lost_flags[i]:
            st = "LOST"
            inc = 0.0
            frozen_cnt += 1
        elif adj_wo or q_prob[i] < args.q_thr:
            st = "WASHOUT"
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

    # Render clean 960x440 overlay video
    OUT_W, OUT_H = 960, 440
    out_frames = []
    c_min, c_max = float(cum.min()), float(cum.max())
    c_span = max(2.0, c_max - c_min)
    pad_l, pad_r, wf_t, wf_b = 50, 20, 340, 420

    for i in range(n):
        canvas = np.full((OUT_H, OUT_W, 3), (18, 20, 24), dtype=np.uint8)
        st = states[i]
        bar_col = (28, 128, 52) if st == "VALID" else ((35, 130, 175) if st == "LOW-SNR" else (40, 45, 185))
        cv2.rectangle(canvas, (0, 0), (OUT_W, 42), bar_col, -1)
        direction = "EXPAND (+)" if dphi[i] > 0.015 else ("CONTRACT (-)" if dphi[i] < -0.015 else "HOLD (0)")
        if st in ("WASHOUT", "LOST"):
            direction = f"FROZEN [{st}]"
        cv2.putText(
            canvas,
            f"NET={cum[i]:+7.2f} rings  |  dphi={dphi[i]:+.3f} r/f  |  {direction}  |  q={q_prob[i]:.2f}",
            (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(canvas, f"f={s_f+i}", (OUT_W - 110, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        # Left: context with tracked box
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
        oy = 52 + (270 - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = thumb

        # Middle: zoomed raw ROI
        roi_bgr = crop_square_roi(fr, cx, cy, half, out_size=260)
        canvas[57:317, 440:700] = roi_bgr
        cv2.rectangle(canvas, (440, 57), (700, 317), bar_col, 2)
        cv2.putText(canvas, "Tracked ROI", (448, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)

        # Right: normalized network input
        roi_u8 = (rois_arr[i] * 255.0).round().astype(np.uint8)
        roi_g = cv2.resize(cv2.cvtColor(roi_u8, cv2.COLOR_GRAY2BGR), (220, 220))
        canvas[77:297, 720:940] = roi_g
        cv2.rectangle(canvas, (720, 77), (940, 297), (100, 110, 125), 1)
        cv2.putText(canvas, "Model Input (192x192)", (726, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 210, 220), 1, cv2.LINE_AA)

        # Bottom cumulative ring curve (green on VALID, red on frozen WASHOUT/LOST)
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
        cv2.putText(canvas, f"Cumulative Rings ({c_min:+.1f} .. {c_max:+.1f})  [frozen={frozen_cnt}/{n}f]", (pad_l + 6, wf_t - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 220), 1, cv2.LINE_AA)
        out_frames.append(canvas)

    encode_demo_video(args.out_video, OUT_W, OUT_H, fps, out_frames)
    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_sec", "dphi_rings", "cum_rings", "q_prob", "state"])
            for i in range(n):
                w.writerow([s_f + i, f"{(s_f+i)/fps:.3f}", f"{dphi[i]:.5f}", f"{cum[i]:.4f}", f"{q_prob[i]:.4f}", states[i]])

    print(f"[Demo] {os.path.basename(args.video)} -> {args.out_video} ({n}f, final_net={cum[-1]:+.2f}, elapsed={time.perf_counter()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
