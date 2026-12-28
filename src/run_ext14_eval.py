#!/usr/bin/env python3
"""
Batch zero-shot evaluation of SOTA v2 (ENS_3het_s2r: M0+M1+M2) on the 14 newly
added Bilibili Michelson interferometer videos in michaelson_rings/videos/.

Key adaptations for red He-Ne (632.8 nm) / yellow Na (589.3 nm) tutorial videos
(zero model weight changes — pure preprocessing / ROI / clip-gate fixes):
  1. Monotonic grayscale luminance (0.299*R + 0.587*G + 0.114*B) instead of
     excess-red subtraction, preventing saturated pink-white fringe cores from
     splitting into fake double-frequency valleys.
  2. True white-out clip gate: (roi_bgr.min(axis=2) >= 235).mean() > 0.078
     instead of max(BGR)>=248, avoiding 100% false-freeze on bright red lasers.
  3. Clip-level laser_weight * temporal_oscillation ROI targeting, locking onto
     moving interference fringes instead of static red beam splitters, hands,
     PPT slides, or subtitles.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "dist", "app"))

from model_fringe_flow_v3 import FringeFlowNetV3
from preprocess import crop_square_roi, normalize_roi_np
from tta_utils import _apply_view, _get_tta_views, _invert_spatial

DEFAULT_CKPTS = [
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M0_s2r_best_ema_light.pt"),
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M1_s2r_best_ema_light.pt"),
    os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M2_s2r_best_ema_light.pt"),
]
VIDEO_DIR = os.path.join(ROOT_DIR, "michaelson_rings", "videos")
OUT_DIR = os.path.join(ROOT_DIR, "results", "ext14_eval")

# 14 video configurations (region_hint = (x0, y0, x1, y1) normalized, optional)
VIDEO_CONFIGS = [
    {
        "id": "01",
        "file": "01_av113139471354036.mp4",
        "start_sec": 89.5,
        "end_sec": 115.0,
        "wavelength_nm": 632.8,
        "tta_mode": "d4_4",
        "group": "live_count",
        "expected_dir": "any",
        "stated_info": "实时字幕 9(99s)→13(104s)→18(111s), d≈6.5μm",
        "region_hint": (0.0, 0.0, 0.50, 1.0),
    },
    {
        "id": "02",
        "file": "02_av494872498.mp4",
        "start_sec": 292.0,
        "end_sec": 334.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "+",
        "stated_info": "规程250环(每50读); 字幕向外冒出(+)",
        "region_hint": None,
    },
    {
        "id": "03",
        "file": "03_av116782123783297.mp4",
        "start_sec": 199.0,
        "end_sec": 229.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程350环(每50读, 8数据)",
        "region_hint": None,
    },
    {
        "id": "04",
        "file": "04_av1453580877.mp4",
        "start_sec": 605.0,
        "end_sec": 688.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "-",
        "stated_info": "规程400环(每50读); 字幕吞进(-)",
        "region_hint": None,
    },
    {
        "id": "05",
        "file": "05_av117619776558517.mp4",
        "start_sec": 635.0,
        "end_sec": 755.0,
        "wavelength_nm": 632.8,
        "tta_mode": "d4_4",
        "group": "live_count",
        "expected_dir": "any",
        "stated_info": "实时手写计数 1..50 (750s处第50个)",
        "region_hint": None,
    },
    {
        "id": "06",
        "file": "06_av114471682973429.mp4",
        "start_sec": 143.0,
        "end_sec": 158.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程300环(50×6组)",
        "region_hint": None,
    },
    {
        "id": "07",
        "file": "07_av1853237082.mp4",
        "start_sec": 0.0,
        "end_sec": 45.5,
        "wavelength_nm": 589.3,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "-",
        "stated_info": "黄光钠灯; 旁白50/30环; 向里收缩(-)",
        "region_hint": None,
    },
    {
        "id": "08",
        "file": "08_av870176097.mp4",
        "start_sec": 412.0,
        "end_sec": 460.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "+",
        "stated_info": "规程500环(每100读); 往外冒(+)",
        "region_hint": (0.0, 0.10, 0.28, 0.85),
    },
    {
        "id": "09",
        "file": "09_av114437910495462.mp4",
        "start_sec": 286.0,
        "end_sec": 302.5,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程450环(每50读); 左侧分屏",
        "region_hint": (0.0, 0.0, 0.55, 0.88),
    },
    {
        "id": "10",
        "file": "10_av117427660652975.mp4",
        "start_sec": 330.0,
        "end_sec": 410.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程450环(每50读, 10数据)",
        "region_hint": None,
    },
    {
        "id": "11",
        "file": "11_av768940214.mp4",
        "start_sec": 145.0,
        "end_sec": 232.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程500条(每100读, 6数据)",
        "region_hint": None,
    },
    {
        "id": "12",
        "file": "12_av597634893.mp4",
        "start_sec": 0.0,
        "end_sec": 44.0,
        "wavelength_nm": 632.8,
        "tta_mode": "d4_4",
        "group": "live_count",
        "expected_dir": "any",
        "stated_info": "现场口数到50环 (30–41s数37..50)",
        "region_hint": (0.45, 0.42, 0.78, 0.65),
    },
    {
        "id": "13",
        "file": "13_av116537847520586.mp4",
        "start_sec": 200.0,
        "end_sec": 238.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程每50环记一次",
        "region_hint": (0.35, 0.0, 0.65, 0.90),
    },
    {
        "id": "14",
        "file": "14_av490934913.mp4",
        "start_sec": 915.0,
        "end_sec": 970.0,
        "wavelength_nm": 632.8,
        "tta_mode": "rev",
        "group": "tutorial",
        "expected_dir": "any",
        "stated_info": "规程350条(每50读, 8数据)",
        "region_hint": None,
    },
]


def to_gray_f32(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return 0.114 * b + 0.587 * g + 0.299 * r


def to_laser_excess_f32(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    r_ex = r - 0.5 * (g + b)
    g_ex = g - 0.5 * (r + b)
    y_ex = 0.5 * (r + g) - b
    return np.maximum(0.0, np.maximum(np.maximum(r_ex, g_ex), y_ex))


def compute_clip_roi_box(
    video_path: str,
    start_sec: float,
    end_sec: float,
    region_hint: Optional[Tuple[float, float, float, float]] = None,
    n_samples: int = 60,
) -> Tuple[Tuple[float, float, int], np.ndarray, float, int, int, int, int]:
    """
    Locate active moving interference rings via clip-level laser_weight * temporal_oscillation.
    Returns ((cx, cy, half), mid_frame_bgr, fps, s_f, e_f, src_w, src_h).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    s_f = max(0, int(round(start_sec * fps)))
    e_f = min(total_f - 1, int(round(end_sec * fps)))
    if e_f <= s_f:
        e_f = min(total_f - 1, s_f + 30)

    idxs = np.linspace(s_f, e_f, min(n_samples, max(2, e_f - s_f + 1)), dtype=int)
    mid_frame = None
    mid_pos = len(idxs) // 2

    prev_g = None
    tdiff_acc = np.zeros((src_h, src_w), dtype=np.float32)
    laser_acc = np.zeros((src_h, src_w), dtype=np.float32)
    cnt_g = 0
    cnt_l = 0

    for k, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        if k == mid_pos or mid_frame is None:
            mid_frame = fr.copy()
        g = to_gray_f32(fr)
        lex = to_laser_excess_f32(fr)
        laser_acc += lex
        cnt_l += 1
        if prev_g is not None:
            tdiff_acc += np.abs(g - prev_g)
            cnt_g += 1
        prev_g = g
    cap.release()

    assert mid_frame is not None, f"No frames read from {video_path}"
    tdiff = tdiff_acc / max(1, cnt_g)
    laser = laser_acc / max(1, cnt_l)
    # Suppress near-zero noise & normalize laser weight softly
    l_p99 = float(np.percentile(laser, 99.5)) + 1e-3
    l_wt = np.clip((laser - 10.0) / max(10.0, l_p99 * 0.65), 0.0, 1.0)
    l_wt = cv2.GaussianBlur(l_wt, (0, 0), sigmaX=max(3.0, min(src_w, src_h) * 0.01))

    score = l_wt * tdiff

    # Restrict by region hint if provided
    valid_mask = np.ones((src_h, src_w), dtype=np.float32)
    if region_hint is not None:
        rx0 = int(round(region_hint[0] * src_w))
        ry0 = int(round(region_hint[1] * src_h))
        rx1 = int(round(region_hint[2] * src_w))
        ry1 = int(round(region_hint[3] * src_h))
        valid_mask[:, :] = 0.0
        valid_mask[ry0:ry1, rx0:rx1] = 1.0
    elif src_w > src_h:
        # Suppress bottom 12% subtitle strip on horizontal videos if enough energy exists above
        sub_y = int(round(src_h * 0.88))
        above_sum = float(score[:sub_y, :].sum())
        total_sum = float(score.sum()) + 1e-6
        if above_sum > 0.35 * total_sum:
            valid_mask[sub_y:, :] = 0.0

    score = score * valid_mask
    sigma = max(10.0, 0.03 * min(src_w, src_h))
    s_blur = cv2.GaussianBlur(score, (0, 0), sigmaX=sigma)
    s_max = float(s_blur.max())

    if s_max < 1e-4:
        # Fallback to pure laser weight map
        s_blur = cv2.GaussianBlur(l_wt * valid_mask, (0, 0), sigmaX=sigma)
        s_max = float(s_blur.max())

    if s_max < 1e-4:
        cx, cy = src_w * 0.5, src_h * 0.5
        half = int(min(src_w, src_h) * 0.35)
        return (cx, cy, half), mid_frame, fps, s_f, e_f, src_w, src_h

    mask = (s_blur >= 0.40 * s_max).astype(np.uint8)
    n_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best_sc = -1.0
    best_box = (src_w * 0.5, src_h * 0.5, int(min(src_w, src_h) * 0.35))
    for lbl in range(1, n_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 50:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_w = s_blur[labels == lbl]
        sc = float(comp_w.sum())
        if sc > best_sc:
            best_sc = sc
            ys, xs = np.where(labels == lbl)
            cx = float(np.average(xs, weights=comp_w))
            cy = float(np.average(ys, weights=comp_w))
            half = int(np.clip(max(bw, bh) * 0.65, 64, 0.45 * min(src_w, src_h)))
            best_box = (cx, cy, half)

    return best_box, mid_frame, fps, s_f, e_f, src_w, src_h


def build_roi_check_sheet(configs: List[Dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cols, rows = 2, 7
    tile_w, tile_h = 720, 210
    sheet = np.full((rows * tile_h, cols * tile_w, 3), (24, 26, 30), dtype=np.uint8)

    for idx, cfg in enumerate(configs):
        vp = os.path.join(VIDEO_DIR, cfg["file"])
        (cx, cy, half), mid_fr, fps, s_f, e_f, sw, sh = compute_clip_roi_box(
            vp, cfg["start_sec"], cfg["end_sec"], cfg.get("region_hint")
        )
        r = idx // cols
        c = idx % cols
        ox = c * tile_w
        oy = r * tile_h

        # Left sub-panel: full mid-frame with green ROI box (300x176)
        sc = min(300.0 / sw, 172.0 / sh)
        nw, nh = int(round(sw * sc)), int(round(sh * sc))
        thumb = cv2.resize(mid_fr, (nw, nh))
        cv2.rectangle(
            thumb,
            (int((cx - half) * sc), int((cy - half) * sc)),
            (int((cx + half) * sc), int((cy + half) * sc)),
            (0, 255, 0),
            2,
        )
        px = ox + 10 + (300 - nw) // 2
        py = oy + 30 + (172 - nh) // 2
        sheet[py:py + nh, px:px + nw] = thumb

        # Middle sub-panel: 172x172 color ROI
        roi_bgr = crop_square_roi(mid_fr, cx, cy, half, out_size=172)
        sheet[oy + 30:oy + 202, ox + 324:ox + 496] = roi_bgr
        cv2.rectangle(sheet, (ox + 324, oy + 30), (ox + 496, oy + 202), (0, 220, 0), 1)

        # Right sub-panel: 172x172 normalized gray ROI fed to model
        roi_g = normalize_roi_np(crop_square_roi(to_gray_f32(mid_fr), cx, cy, half, out_size=192))
        roi_u8 = cv2.resize((roi_g * 255.0).round().astype(np.uint8), (172, 172))
        sheet[oy + 30:oy + 202, ox + 514:ox + 686] = cv2.cvtColor(roi_u8, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(sheet, (ox + 514, oy + 30), (ox + 686, oy + 202), (160, 170, 180), 1)

        label = (
            f"#{cfg['id']} [{cfg['start_sec']:.0f}-{cfg['end_sec']:.0f}s] "
            f"({sw}x{sh} @{fps:.1f}fps) box=({cx:.0f},{cy:.0f},r={half}) tta={cfg['tta_mode']}"
        )
        cv2.putText(sheet, label, (ox + 10, oy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 245), 1, cv2.LINE_AA)
        cv2.rectangle(sheet, (ox, oy), (ox + tile_w - 1, oy + tile_h - 1), (55, 60, 68), 1)
        print(f"[ROI] #{cfg['id']} {cfg['file'][:22]} box=({cx:.0f},{cy:.0f},r={half}) win={cfg['start_sec']}-{cfg['end_sec']}s", flush=True)

    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    with open(out_path, "wb") as f:
        f.write(buf.tobytes())
    print(f"[ROI CHECK] Saved contact sheet: {out_path} ({sheet.shape[1]}x{sheet.shape[0]})", flush=True)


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
    return_mask: bool = True,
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
        "-crf", "24", "-preset", "fast", "-movflags", "+faststart", out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def eval_one_video(
    cfg: Dict,
    members: List[Tuple[torch.nn.Module, int]],
    device: torch.device,
    batch_size: int = 32,
) -> Dict:
    t0 = time.perf_counter()
    vid_id = cfg["id"]
    vp = os.path.join(VIDEO_DIR, cfg["file"])
    out_csv = os.path.join(OUT_DIR, "csv", f"{vid_id}_out.csv")
    out_mp4 = os.path.join(OUT_DIR, "videos", f"{vid_id}_out.mp4")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    (cx, cy, half), _, fps, s_f, e_f, sw, sh = compute_clip_roi_box(
        vp, cfg["start_sec"], cfg["end_sec"], cfg.get("region_hint")
    )

    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)

    # Read segment frames: keep compact resized full thumbnail + 192x192 gray/norm/bgr ROIs
    sc_thumb = min(400.0 / sw, 236.0 / sh)
    tw, th = int(round(sw * sc_thumb)), int(round(sh * sc_thumb))

    thumbs = []
    rois_ch = []
    rois_norm = []
    rois_bgr_disp = []
    clip_whites = []
    raw_spans = []

    target_cnt = e_f - s_f + 1
    while len(rois_norm) < target_cnt:
        ok, fr = cap.read()
        if not ok:
            break
        thumbs.append(cv2.resize(fr, (tw, th)))
        g = to_gray_f32(fr)
        roi_ch = crop_square_roi(g, cx, cy, half, out_size=192)
        roi_bgr = crop_square_roi(fr, cx, cy, half, out_size=192)
        roi_n = normalize_roi_np(roi_ch)

        clip_white = float((roi_bgr.min(axis=2) >= 235).mean())
        p2, p98 = float(np.percentile(roi_ch, 2.0)), float(np.percentile(roi_ch, 98.0))
        rois_ch.append(roi_ch)
        rois_norm.append(roi_n)
        rois_bgr_disp.append(cv2.resize(roi_bgr, (220, 220)))
        clip_whites.append(clip_white)
        raw_spans.append(p98 - p2)
    cap.release()

    n = len(rois_norm)
    rois_arr = np.stack(rois_norm, axis=0)

    dphi = np.zeros(n, dtype=np.float32)
    q_prob = np.ones(n, dtype=np.float32)
    ens_std = np.zeros(n, dtype=np.float32)
    r_cons = np.ones(n, dtype=np.float32)
    inner_dog = np.full(n, -1.0, dtype=np.float32)
    inner_hpr = np.full(n, -1.0, dtype=np.float32)

    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    tta = cfg["tta_mode"]

    with torch.no_grad():
        for b0 in range(1, n, batch_size):
            bt = list(range(b0, min(n, b0 + batch_size)))
            x_np = np.empty((len(bt), 6, 192, 192), dtype=np.float32)
            for i, t in enumerate(bt):
                x_np[i] = rois_arr[get_window_idxs(t, n, 6)]
            out = predict_het_ensemble_tta(
                members, torch.from_numpy(x_np).to(device), tta_mode=tta, return_mask=True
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

    # Calibrated 5-signal mask-internal gate (using true white-out clip_white)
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
    reasons = ["OK"] * n
    for i in range(n):
        rs = []
        if clip_whites[i] > clip_thr:
            phys_wo[i] = True
            rs.append("CLIP_W")
        if raw_spans[i] < 12.0:
            phys_wo[i] = True
            rs.append("FLAT")
        if dog_ref > 0.02 and inner_dog[i] >= 0.0 and inner_dog[i] < max(dog_abs_thr, dog_rel_thr * dog_ref):
            phys_wo[i] = True
            rs.append("DOG" if inner_dog[i] >= dog_abs_thr else "SPECKLE")
        if inner_hpr[i] >= 0.0 and inner_hpr[i] < spk_hpr_thr and inner_dog[i] < spk_dog_thr:
            phys_wo[i] = True
            if "SPECKLE" not in rs:
                rs.append("SPECKLE")
        if ens_std[i] > ens_std_thr or r_cons[i] < rcons_thr:
            phys_wo[i] = True
            rs.append("UNCERT")
        if q_prob[i] < q_thr:
            rs.append("QNET")
        if rs:
            reasons[i] = "+".join(rs)

    spk_flag = [("SPECKLE" in r) for r in reasons]
    if sum(spk_flag) > 0.60 * max(1, n - 1):
        for i in range(n):
            phys_wo[i] = True
            if "SPECKLE" not in reasons[i]:
                reasons[i] = "SPECKLE" if reasons[i] == "OK" else ("SPECKLE+" + reasons[i])
    else:
        clean_streak = spk_hold
        for i in range(n):
            if spk_flag[i]:
                clean_streak = 0
            else:
                clean_streak += 1
                if clean_streak < spk_hold:
                    phys_wo[i] = True
                    if "SPECKLE" not in reasons[i]:
                        reasons[i] = "SPECKLE" if reasons[i] == "OK" else ("SPECKLE+" + reasons[i])

    cum_raw = np.cumsum(dphi).astype(np.float32)
    cum_gated = np.zeros(n, dtype=np.float32)
    states = []
    frozen_cnt = 0
    low_snr_cnt = 0
    for i in range(n):
        adj_wo = phys_wo[i] or (i > 0 and phys_wo[i - 1])
        if adj_wo or q_prob[i] < q_thr:
            st = "WASHOUT"
            if reasons[i] == "OK" and i > 0:
                reasons[i] = reasons[i - 1]
            inc = 0.0
            frozen_cnt += 1
        elif q_prob[i] < 0.72:
            st = "LOW-SNR"
            inc = float(dphi[i])
            low_snr_cnt += 1
        else:
            st = "VALID"
            inc = float(dphi[i])
        states.append(st)
        cum_gated[i] = (cum_gated[i - 1] if i > 0 else 0.0) + inc

    um_per_ring = (cfg["wavelength_nm"] * 1e-3) * 0.5

    # Write CSV
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "frame", "time_sec", "dphi_rings", "cum_rings_raw", "cum_rings_gated",
            "disp_um", "q_prob", "ens_std", "r_cons", "inner_dog", "inner_hpr", "state", "reason",
        ])
        for i in range(n):
            w.writerow([
                s_f + i,
                f"{(s_f + i) / fps:.3f}",
                f"{dphi[i]:.5f}",
                f"{cum_raw[i]:.4f}",
                f"{cum_gated[i]:.4f}",
                f"{cum_gated[i] * um_per_ring:.4f}",
                f"{q_prob[i]:.4f}",
                f"{ens_std[i]:.5f}",
                f"{r_cons[i]:.4f}",
                f"{inner_dog[i]:.4f}",
                f"{inner_hpr[i]:.4f}",
                states[i],
                reasons[i],
            ])

    # Render compact 960x360 H.264 diagnostic MP4 (streamed directly to ffmpeg for low RAM)
    OUT_W, OUT_H = 960, 360
    c_min, c_max = float(cum_gated.min()), float(cum_gated.max())
    c_span = max(2.0, c_max - c_min)
    pad_l, pad_r, wf_t, wf_b = 44, 18, 294, 346
    proc = open_ffmpeg_writer(out_mp4, OUT_W, OUT_H, fps)
    assert proc.stdin is not None
    try:
        for i in range(n):
            canvas = np.full((OUT_H, OUT_W, 3), (18, 20, 24), dtype=np.uint8)
            st = states[i]
            bar_col = (28, 128, 52) if st == "VALID" else ((35, 130, 175) if st == "LOW-SNR" else (40, 45, 185))
            cv2.rectangle(canvas, (0, 0), (OUT_W, 36), bar_col, -1)
            t_cur = (s_f + i) / fps
            tag = reasons[i].split("+")[0] if st == "WASHOUT" else st
            txt = (
                f"#{vid_id} t={t_cur:6.2f}s | NET={cum_gated[i]:+7.2f} r ({cum_gated[i]*um_per_ring:+6.2f} um) "
                f"| RAW={cum_raw[i]:+7.2f} r | [{tag}] q={q_prob[i]:.2f} s={ens_std[i]:.3f}"
            )
            cv2.putText(canvas, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

            # Left: thumbnail with ROI box
            th_img = thumbs[i].copy()
            cv2.rectangle(
                th_img,
                (int((cx - half) * sc_thumb), int((cy - half) * sc_thumb)),
                (int((cx + half) * sc_thumb), int((cy + half) * sc_thumb)),
                (255, 230, 0) if st != "WASHOUT" else (0, 0, 255),
                2,
            )
            ox = 16 + (400 - tw) // 2
            oy = 46 + (236 - th) // 2
            canvas[oy:oy + th, ox:ox + tw] = th_img

            # Center: color ROI 220x220
            canvas[54:274, 444:664] = rois_bgr_disp[i]
            cv2.rectangle(canvas, (444, 54), (664, 274), bar_col, 2)

            # Right: normalized gray ROI 220x220
            gu8 = cv2.resize((rois_arr[i] * 255.0).round().astype(np.uint8), (220, 220))
            canvas[54:274, 694:914] = cv2.cvtColor(gu8, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(canvas, (694, 54), (914, 274), (110, 120, 130), 1)

            # Bottom waveform
            cv2.rectangle(canvas, (pad_l, wf_t), (OUT_W - pad_r, wf_b), (55, 60, 70), 1)
            if i > 0:
                stride = max(1, i // 450)
                pts = list(range(0, i + 1, stride))
                if pts[-1] != i:
                    pts.append(i)
                for m in range(1, len(pts)):
                    k0, k1 = pts[m - 1], pts[m]
                    px0 = pad_l + int(round(k0 / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
                    py0 = wf_b - 3 - int(round((cum_gated[k0] - c_min) / c_span * (wf_b - wf_t - 6)))
                    px1 = pad_l + int(round(k1 / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
                    py1 = wf_b - 3 - int(round((cum_gated[k1] - c_min) / c_span * (wf_b - wf_t - 6)))
                    col = (55, 65, 240) if states[k1] == "WASHOUT" else (90, 240, 130)
                    cv2.line(canvas, (px0, py0), (px1, py1), col, 2, cv2.LINE_AA)
            cur_x = pad_l + int(round(i / max(1, n - 1) * (OUT_W - pad_l - pad_r)))
            cv2.line(canvas, (cur_x, wf_t), (cur_x, wf_b), (60, 70, 255), 2)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on #{vid_id}: {err}")
    except Exception:
        proc.kill()
        raise

    # Top freeze reason breakdown
    r_counts: Dict[str, int] = {}
    for st, rs in zip(states, reasons):
        if st == "WASHOUT":
            for tok in rs.split("+"):
                r_counts[tok] = r_counts.get(tok, 0) + 1
    top_reasons = sorted(r_counts.items(), key=lambda kv: -kv[1])[:3]

    elapsed = time.perf_counter() - t0
    net_g = float(cum_gated[-1])
    net_r = float(cum_raw[-1])
    abs_g = float(np.sum(np.abs(dphi[np.array([s != "WASHOUT" for s in states])])))
    valid_ratio = (n - frozen_cnt) / max(1, n)
    det_dir = "+" if net_g > 0.5 else ("-" if net_g < -0.5 else "~0")
    dir_match = "N/A" if cfg["expected_dir"] == "any" else ("PASS" if det_dir == cfg["expected_dir"] else "FAIL")

    summary = {
        "id": vid_id,
        "file": cfg["file"],
        "group": cfg["group"],
        "wavelength_nm": cfg["wavelength_nm"],
        "tta_mode": tta,
        "start_sec": cfg["start_sec"],
        "end_sec": cfg["end_sec"],
        "fps": round(fps, 3),
        "n_frames": n,
        "box": [round(cx, 1), round(cy, 1), int(half)],
        "valid_ratio": round(valid_ratio, 4),
        "frozen_frames": frozen_cnt,
        "low_snr_frames": low_snr_cnt,
        "top_freeze_reasons": top_reasons,
        "net_rings_gated": round(net_g, 3),
        "net_rings_raw": round(net_r, 3),
        "abs_rings_gated": round(abs_g, 3),
        "disp_um": round(net_g * um_per_ring, 3),
        "expected_dir": cfg["expected_dir"],
        "detected_dir": det_dir,
        "dir_match": dir_match,
        "stated_info": cfg["stated_info"],
        "elapsed_sec": round(elapsed, 1),
        "csv_path": os.path.relpath(out_csv, ROOT_DIR).replace("\\", "/"),
        "video_path": os.path.relpath(out_mp4, ROOT_DIR).replace("\\", "/"),
    }
    print(
        f"[DONE] #{vid_id} ({n:4d}f, {tta:4s}) | valid={valid_ratio:5.1%} frozen={frozen_cnt:4d} "
        f"| NET={net_g:+7.2f}r (raw={net_r:+7.2f}r) disp={net_g*um_per_ring:+6.2f}um | dir={dir_match:4s} | {elapsed:5.1f}s",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi-check-only", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None, help="Optional subset of IDs like 01 05 12")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    cfgs = [c for c in VIDEO_CONFIGS if (not args.ids or c["id"] in args.ids)]

    if args.roi_check_only:
        build_roi_check_sheet(cfgs, os.path.join(OUT_DIR, "roi_check_14.jpg"))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device={device} | Loading 3 SOTA v2 models...", flush=True)
    members = []
    for p in DEFAULT_CKPTS:
        m, meta = load_v3_model(p, device)
        members.append((m, meta["in_frames"]))

    t_all = time.perf_counter()
    results = []
    for cfg in cfgs:
        results.append(eval_one_video(cfg, members, device, batch_size=args.batch_size))

    sum_json = os.path.join(OUT_DIR, "ext14_summary.json")
    sum_csv = os.path.join(OUT_DIR, "ext14_summary.csv")
    with open(sum_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    cols = [
        "id", "file", "group", "wavelength_nm", "tta_mode", "start_sec", "end_sec",
        "fps", "n_frames", "valid_ratio", "frozen_frames", "low_snr_frames",
        "net_rings_gated", "net_rings_raw", "abs_rings_gated", "disp_um",
        "expected_dir", "detected_dir", "dir_match", "stated_info", "elapsed_sec",
    ]
    with open(sum_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\n[ALL DONE] {len(results)} videos finished in {(time.perf_counter()-t_all)/60.0:.2f} min -> {sum_csv}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
