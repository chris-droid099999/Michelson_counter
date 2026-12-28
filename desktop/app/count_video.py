#!/usr/bin/env python3
"""
Self-contained Michelson interferometer fringe counter (SOTA v2, 3-model ensemble + D4 TTA).

Outputs:
  1. Clean, HUD-free 960x286 3-panel MP4 video matching the student workbench layout:
       Left   (x=20..420,  y=10..280): original frame with cyan/red tracking box
       Center (x=440..700, y=15..275): magnified ring center with status border
       Right  (x=720..940, y=35..255): contrast-enhanced grayscale ROI
  2. Per-frame CSV table:
       frame,time_sec,dphi_rings,cum_rings,disp_um,q_prob,ens_std,r_cons,inner_dog,inner_hpr,state,reason
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
sys.path.insert(0, APP_DIR)

from model_fringe_flow_v3 import FringeFlowNetV3
from preprocess import (
    HeuristicSpotTracker,
    apply_route_roi_preprocess,
    crop_square_roi,
    detect_clip_laser_mode,
    detect_scene_route,
    extract_laser_channel,
    locate_moving_ring_prior,
)
from tta_utils import _apply_view, _get_tta_views, _invert_spatial

DEFAULT_CKPTS = [
    os.path.join(DIST_ROOT, "models", "SOTA_M0_s2r_best_ema_light.pt"),
    os.path.join(DIST_ROOT, "models", "SOTA_M1_s2r_best_ema_light.pt"),
    os.path.join(DIST_ROOT, "models", "SOTA_M2_s2r_best_ema_light.pt"),
]


def load_v3_model(ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    in_frames = int(a.get("in_frames", 6))
    base_ch = int(a.get("base_ch", 32))
    model = FringeFlowNetV3(
        in_frames=in_frames,
        base_ch=base_ch,
        head_mode="direct",
        use_aux_quad=True,
        use_stride2_diff=(in_frames >= 6),
    ).to(device)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    model.eval()
    return model, {"in_frames": in_frames, "base_ch": base_ch}


def get_window_idxs(t: int, n_total: int, in_frames: int) -> List[int]:
    offs = [-2, -1, 0, 1] if in_frames == 4 else [-3, -2, -1, 0, 1, 2]
    return [max(0, min(n_total - 1, t + o)) for o in offs]


@torch.no_grad()
def predict_het_ensemble_tta(
    members: List[Tuple[torch.nn.Module, int]],
    x6: torch.Tensor,
    tta_mode: str = "d4_4",
    use_amp: bool = True,
    return_mask: bool = False,
) -> Dict[str, torch.Tensor]:
    views = _get_tta_views(tta_mode)
    dev = x6.device
    amp_ok = use_amp and (dev.type == "cuda")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    b = x6.shape[0]
    seed_vecs, qs_all, masks_all = [], [], []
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

    res = {
        "dphi": dphi,
        "R_cons": r_cons,
        "ens_std": ens_std,
        "q_prob": torch.stack(qs_all, dim=0).mean(dim=0),
    }
    if return_mask:
        res["mask_prob"] = torch.stack(masks_all, dim=0).mean(dim=0)
    return res


def open_ffmpeg_writer(out_path: str, width: int, height: int, fps: float):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "21", "-preset", "fast", "-movflags", "+faststart", out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> int:
    ap = argparse.ArgumentParser(description="Michelson interferometer fringe counter")
    ap.add_argument("--video", required=True, help="Input video path (.mp4/.mov/.avi/.mkv)")
    ap.add_argument("--ckpts", nargs="+", default=DEFAULT_CKPTS, help="Model checkpoint paths")
    ap.add_argument("--out-video", required=True, help="Output clean 960x286 MP4 path")
    ap.add_argument("--out-csv", default="", help="Output CSV path")
    ap.add_argument("--channel", choices=["auto", "green", "red", "gray"], default="auto")
    ap.add_argument("--roi-mode", choices=["auto", "motion", "spot"], default="auto",
                    help="auto: smart switch between anchored moving-ring ROI and handheld spot tracker")
    ap.add_argument("--roi-box", default="",
                    help="Optional normalized region hint 'x0,y0,x1,y1' in [0,1] (e.g. for split-screen videos)")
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
    print(f"[INFO] Device: {device} | Models: {len(args.ckpts)} | TTA: {args.tta_mode}", flush=True)

    region_hint = None
    if args.roi_box.strip():
        parts = [float(x) for x in args.roi_box.split(",")]
        if len(parts) != 4:
            raise ValueError("--roi-box must be 'x0,y0,x1,y1' in [0,1]")
        region_hint = (parts[0], parts[1], parts[2], parts[3])

    members = []
    for p in args.ckpts:
        m, meta = load_v3_model(p, device)
        members.append((m, meta["in_frames"]))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    s_f = max(0, int(round(args.start_sec * fps)))
    e_f = total_f - 1 if args.duration_sec <= 0 else min(total_f - 1, s_f + int(round(args.duration_sec * fps)))
    if e_f <= s_f:
        cap.release()
        raise ValueError(f"Invalid video range ({s_f}..{e_f} of {total_f} frames).")

    # Pass 1: Sample up to 60 evenly spaced frames for laser channel & ROI prior (low RAM!)
    sample_idxs = np.linspace(s_f, e_f, min(60, max(2, e_f - s_f + 1)), dtype=int)
    sample_bgrs = []
    for fi in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok:
            sample_bgrs.append(fr)
    if len(sample_bgrs) < 2:
        cap.release()
        raise ValueError(f"Video segment too short ({len(sample_bgrs)} sampled frames).")

    _, roi_laser_mode = detect_clip_laser_mode(sample_bgrs, requested_mode=args.channel)
    prior = locate_moving_ring_prior(sample_bgrs, roi_laser_mode=roi_laser_mode, region_hint=region_hint)

    use_anchored = (args.roi_mode == "motion") or (
        args.roi_mode == "auto" and (prior["use_anchored_roi"] or region_hint is not None)
    )
    route_info = detect_scene_route(
        sample_bgrs,
        prior,
        requested_channel=args.channel,
        use_anchored=use_anchored,
    )
    del sample_bgrs
    if route_info["force_anchored"] and args.roi_mode == "auto":
        use_anchored = True

    infer_ch = route_info["infer_ch"]
    roi_label = "anchored_motion" if use_anchored else "handheld_spot"
    print(
        f"[INFO] Channel={infer_ch} (req={args.channel}) | Route={route_info['route']} "
        f"(laser={route_info['laser_family']}, bg={route_info['bg_med']:.1f}, "
        f"brt_neu={route_info['brt_neu']:.2f}, osc={route_info['spot_osc']:.1f}) | "
        f"ROI={roi_label} (req={args.roi_mode}) | osc_box={tuple(round(v, 1) for v in prior['osc_box'])} "
        f"peak={prior['osc_peak']:.2f} drift={prior['spot_drift_px']:.1f}px",
        flush=True,
    )

    # Adaptive clipping & speckle gate thresholds:
    # - green_excess: keep 100% calibrated green-laser pipeline (zero regression!)
    # - gray / bright-room routes: true white-out clip gate + luminance-adjusted speckle thresholds
    is_gray_mode = bool(route_info["is_gray_gate"])
    eff_dog_abs_thr = 0.016 if is_gray_mode else args.dog_abs_thr
    eff_spk_dog_thr = 0.018 if is_gray_mode else args.spk_dog_thr
    eff_spk_hpr_thr = 0.65 if is_gray_mode else args.spk_hpr_thr

    tracker = HeuristicSpotTracker(ema_alpha=0.22, lost_gmax_thr=15.0)
    if not use_anchored and prior["osc_peak"] > 1.0:
        tracker.last_valid_c = (prior["osc_box"][0], prior["osc_box"][1])
    acx, acy, ahalf = prior["osc_box"]

    # Pass 2: Sequential read storing ONLY compact thumbnails + cropped ROIs (zero full-res RAM bloat!)
    sc = min(400.0 / src_w, 270.0 / src_h)
    nw, nh = int(round(src_w * sc)), int(round(src_h * sc))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)

    thumbs, rois_bgr_260, rois_ch, rois_norm = [], [], [], []
    boxes, lost_flags, clip_fracs, raw_spans = [], [], [], []
    target_cnt = e_f - s_f + 1
    while len(rois_norm) < target_cnt:
        ok, fr = cap.read()
        if not ok:
            break
        ch = extract_laser_channel(fr, mode=infer_ch)
        if use_anchored:
            cx, cy, half = acx, acy, ahalf
            roi_ch = crop_square_roi(ch, cx, cy, half, out_size=192)
            roi_sig, roi_n = apply_route_roi_preprocess(roi_ch, route_info)
            p2, p98 = float(np.percentile(roi_sig, 2.0)), float(np.percentile(roi_sig, 98.0))
            is_lost = (p98 - p2) < 12.0
        else:
            cx, cy, half, is_lost, _ = tracker.update(ch)
            roi_ch = crop_square_roi(ch, cx, cy, half, out_size=192)
            roi_sig, roi_n = apply_route_roi_preprocess(roi_ch, route_info)
            p2, p98 = float(np.percentile(roi_sig, 2.0)), float(np.percentile(roi_sig, 98.0))

        roi_bgr_260 = crop_square_roi(fr, cx, cy, half, out_size=260)

        if is_gray_mode:
            clip_frac = float((roi_bgr_260.min(axis=2) >= 235).mean())
        else:
            clip_frac = float((roi_bgr_260.max(axis=2) >= 248).mean())

        thumbs.append(cv2.resize(fr, (nw, nh)))
        rois_bgr_260.append(roi_bgr_260)
        rois_ch.append(roi_sig)
        rois_norm.append(roi_n)
        boxes.append((cx, cy, half))
        lost_flags.append(is_lost)
        clip_fracs.append(clip_frac)
        raw_spans.append(p98 - p2)
    cap.release()

    n = len(rois_norm)
    if n < 2:
        raise ValueError(f"Video segment too short ({n} frames).")

    rois_arr = np.stack(rois_norm, axis=0)
    dphi = np.zeros(n, dtype=np.float32)
    q_prob = np.ones(n, dtype=np.float32)
    ens_std = np.zeros(n, dtype=np.float32)
    r_cons = np.ones(n, dtype=np.float32)
    inner_dog = np.full(n, -1.0, dtype=np.float32)
    inner_hpr = np.full(n, -1.0, dtype=np.float32)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    batch_sz = 24 if device.type == "cuda" else 8

    with torch.no_grad():
        for b0 in range(1, n, batch_sz):
            bt = list(range(b0, min(n, b0 + batch_sz)))
            x_np = np.empty((len(bt), 6, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                x_np[i] = rois_arr[get_window_idxs(t, n, 6)]
            out = predict_het_ensemble_tta(
                members, torch.from_numpy(x_np).to(device), tta_mode=args.tta_mode, return_mask=True
            )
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
            print(f"[PROGRESS] {min(n, b0 + len(bt))}/{n}", flush=True)

    valid_dog = [
        inner_dog[i] for i in range(1, n)
        if inner_dog[i] > 0 and not lost_flags[i] and clip_fracs[i] < args.clip_thr
    ]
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
        if is_gray_mode:
            # In gray mode (red He-Ne / yellow Na), keep absolute SPECKLE hard-freeze strict,
            # and skip only the relative DOG dip when the 3-model ensemble is super-confident & unanimous.
            unanimous_hi = (q_prob[i] > 0.90 and ens_std[i] < 0.02 and r_cons[i] > 0.98)
            if dog_ref > 0.02 and inner_dog[i] >= 0.0:
                if inner_dog[i] < eff_dog_abs_thr:
                    phys_wo[i] = True
                    rs.append("SPECKLE")
                elif inner_dog[i] < args.dog_rel_thr * dog_ref and not unanimous_hi:
                    phys_wo[i] = True
                    rs.append("DOG")
        else:
            if dog_ref > 0.02 and inner_dog[i] >= 0.0 and inner_dog[i] < max(eff_dog_abs_thr, args.dog_rel_thr * dog_ref):
                phys_wo[i] = True
                rs.append("DOG" if inner_dog[i] >= eff_dog_abs_thr else "SPECKLE")
        if inner_hpr[i] >= 0.0 and inner_hpr[i] < eff_spk_hpr_thr and inner_dog[i] < eff_spk_dog_thr:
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

    # Temporal hysteresis + majority-buried (>60%) clip lock
    spk_flag = [("SPECKLE" in r) for r in reasons]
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

    # Pass 3: Stream clean HUD-free 960x286 3-panel frames directly into ffmpeg stdin
    print("[STAGE] encoding", flush=True)
    OUT_W, OUT_H = 960, 286
    BG_COL = (14, 15, 14)
    um_per_ring = (args.wavelength_nm * 1e-3) * 0.5
    ox = 20 + (400 - nw) // 2
    oy = 10 + (270 - nh) // 2

    proc = open_ffmpeg_writer(args.out_video, OUT_W, OUT_H, fps)
    assert proc.stdin is not None
    try:
        for i in range(n):
            canvas = np.full((OUT_H, OUT_W, 3), BG_COL, dtype=np.uint8)
            st = states[i]
            border_col = (28, 128, 52) if st == "VALID" else ((35, 130, 175) if st == "LOW-SNR" else (40, 45, 185))
            box_col = (255, 230, 0) if st in ("VALID", "LOW-SNR") else (0, 0, 255)

            thumb = thumbs[i].copy()
            cx, cy, half = boxes[i]
            cv2.rectangle(
                thumb,
                (int((cx - half) * sc), int((cy - half) * sc)),
                (int((cx + half) * sc), int((cy + half) * sc)),
                box_col,
                2,
            )
            canvas[oy:oy + nh, ox:ox + nw] = thumb

            canvas[15:275, 440:700] = rois_bgr_260[i]
            cv2.rectangle(canvas, (440, 15), (700, 275), border_col, 2)

            roi_u8 = (rois_arr[i] * 255.0).round().astype(np.uint8)
            roi_g = cv2.resize(cv2.cvtColor(roi_u8, cv2.COLOR_GRAY2BGR), (220, 220))
            canvas[35:255, 720:940] = roi_g
            cv2.rectangle(canvas, (720, 35), (940, 255), (100, 110, 125), 1)

            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err}")
    except Exception:
        proc.kill()
        raise

    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "frame", "time_sec", "dphi_rings", "cum_rings", "disp_um",
                "q_prob", "ens_std", "r_cons", "inner_dog", "inner_hpr", "state", "reason",
            ])
            for i in range(n):
                w.writerow([
                    s_f + i,
                    f"{(s_f + i) / fps:.3f}",
                    f"{dphi[i]:.5f}",
                    f"{cum[i]:.4f}",
                    f"{cum[i] * um_per_ring:.4f}",
                    f"{q_prob[i]:.4f}",
                    f"{ens_std[i]:.5f}",
                    f"{r_cons[i]:.4f}",
                    f"{inner_dog[i]:.4f}",
                    f"{inner_hpr[i]:.4f}",
                    states[i],
                    reasons[i],
                ])

    print(
        f"[DONE] {os.path.basename(args.video)} -> {os.path.basename(args.out_video)} "
        f"({n}f, net={cum[-1]:+.2f}r ({cum[-1] * um_per_ring:+.2f}um), "
        f"frozen={frozen_cnt}/{n}f, elapsed={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
