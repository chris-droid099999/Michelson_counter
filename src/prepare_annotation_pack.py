#!/usr/bin/env python3
"""
Prepare the 2-annotator blind-labeling package and Stage 1 detector keyframes
from the 9 smartphone-recorded Michelson interferometer videos.

Outputs:
  - data/detector_dataset/images/*.jpg (270 keyframes: 30 per video)
  - data/detector_dataset/keyframes_manifest.csv
  - data/annotation_pack/clips/*.mp4 (DEMO_00 + C01..C32, H.264 yuv420p, short GOP)
  - data/annotation_pack/clips_manifest.json
  - data/annotation_pack/clips_manifest.js
"""

import csv
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.ndimage import gaussian_filter1d


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIDEO_DIR = os.path.join(ROOT_DIR, "迈克尔逊视频")
DET_DIR = os.path.join(ROOT_DIR, "data", "detector_dataset")
DET_IMG_DIR = os.path.join(DET_DIR, "images")
PACK_DIR = os.path.join(ROOT_DIR, "data", "annotation_pack")
CLIPS_DIR = os.path.join(PACK_DIR, "clips")


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    category: str  # demo | main_count | extreme_geom | static_osc | uncountable_alert
    match_token: str  # unique substring of source video filename
    start_sec: float
    end_sec: float
    align_extrema: bool
    description_zh: str


CLIP_SPECS: List[ClipSpec] = [
    # Calibration demo
    ClipSpec("DEMO_00", "demo", "d04ef7b5", 88.0, 96.0, True, "教学校准片：720p 慢速清晰环，两位同学先一起对齐正负方向"),

    # main_count (18 clips)
    ClipSpec("C01", "main_count", "d04ef7b5", 10.0, 17.0, True, "d04e 暗室720p清晰基准（中速）"),
    ClipSpec("C02", "main_count", "d04ef7b5", 30.0, 37.0, True, "d04e 暗室720p清晰基准（中速）"),
    ClipSpec("C03", "main_count", "d04ef7b5", 54.0, 61.0, True, "d04e 暗室720p清晰基准（中速）"),
    ClipSpec("C04", "main_count", "d04ef7b5", 72.0, 79.0, True, "d04e 暗室720p清晰基准（中速）"),
    ClipSpec("C05", "main_count", "d04ef7b5", 92.0, 102.0, True, "d04e 暗室720p慢速段"),
    ClipSpec("C06", "main_count", "c1040467", 8.0, 20.0, True, "c104 小光斑暗室清晰段（避开洗白）"),
    ClipSpec("C07", "main_count", "c1040467", 58.0, 70.0, True, "c104 小光斑暗室清晰段"),
    ClipSpec("C08", "main_count", "c1040467", 82.0, 94.0, True, "c104 小光斑暗室清晰段"),
    ClipSpec("C09", "main_count", "c1040467", 104.0, 116.0, True, "c104 小光斑暗室清晰段"),
    ClipSpec("C10", "main_count", "SAD35wg", 6.0, 14.0, True, "SAD35 亮室白板+偏心环心"),
    ClipSpec("C11", "main_count", "SAD35wg", 16.0, 24.0, True, "SAD35 亮室白板+偏心环心"),
    ClipSpec("C12", "main_count", "SAD35wg", 25.0, 33.0, True, "SAD35 亮室白板+偏心环心"),
    ClipSpec("C13", "main_count", "SAEA2hA", 3.0, 13.0, True, "SAEA2 亮室大幅手持漂移+斜向椭圆"),
    ClipSpec("C14", "main_count", "SAEA2hA", 14.0, 24.0, True, "SAEA2 亮室大幅手持漂移+斜向椭圆"),
    ClipSpec("C15", "main_count", "SAEA2hA", 25.0, 35.0, True, "SAEA2 亮室大幅手持漂移+斜向椭圆"),
    ClipSpec("C16", "main_count", "SAQvttQ", 30.0, 42.0, True, "SAQvt 暗室正拍慢速段"),
    ClipSpec("C17", "main_count", "SAQvttQ", 52.0, 64.0, True, "SAQvt 暗室正拍慢速段"),
    ClipSpec("C18", "main_count", "SAQvttQ", 128.0, 140.0, True, "SAQvt 暗室斜拍慢速段"),

    # extreme_geom (5 clips)
    ClipSpec("C19", "extreme_geom", "0ff75f84", 2.0, 8.0, True, "0ff7 1:1.9极端椭圆+贴边抖动环心"),
    ClipSpec("C20", "extreme_geom", "0ff75f84", 24.0, 29.0, True, "0ff7 1:1.9极端椭圆+快移近极限"),
    ClipSpec("C21", "extreme_geom", "0ff75f84", 54.0, 59.0, True, "0ff7 1:1.9极端椭圆+贴边抖动环心"),
    ClipSpec("C22", "extreme_geom", "0ff75f84", 82.0, 88.0, True, "0ff7 1:1.9极端椭圆+中速段"),
    ClipSpec("C23", "extreme_geom", "0ff75f84", 122.0, 128.0, True, "0ff7 1:1.9极端椭圆+贴边抖动环心"),

    # static_osc (3 clips)
    ClipSpec("C24", "static_osc", "SAG_33A", 12.0, 24.0, True, "SAG33 纯静止零漂移检验"),
    ClipSpec("C25", "static_osc", "SAG_33A", 50.0, 62.0, True, "SAG33 缓慢犹豫半环往返振荡"),
    ClipSpec("C26", "static_osc", "SAQvttQ", 5.0, 17.0, True, "SAQvt 低速微动/近静止段"),

    # uncountable_alert (6 clips)
    ClipSpec("C27", "uncountable_alert", "c1040467", 40.0, 48.0, False, "c104 含 f=1318–1323 连续200ms运动洗白爆发"),
    ClipSpec("C28", "uncountable_alert", "SAG_33A", 42.0, 50.0, False, "SAG33 含 00:44 半环起伏与 00:47 突发洗白"),
    ClipSpec("C29", "uncountable_alert", "SAD35wg", 0.0, 6.0, False, "SAD35 含 00:01 严重运动糊化洗白"),
    ClipSpec("C30", "uncountable_alert", "SAQvttQ", 104.0, 114.0, False, "SAQvt 含甩镜/AE暴冲/01:49黑屏切换"),
    ClipSpec("C31", "uncountable_alert", "SAHCrCg", 28.0, 38.0, False, "SAHCrC 暗室长快门糊化+00:32 AE暴冲"),
    ClipSpec("C32", "uncountable_alert", "ac1e0da9", 30.0, 40.0, False, "ac1e 极端低信噪比粗散斑淹没细环"),
]


CATEGORY_LABELS_ZH = {
    "demo": "校准演示",
    "main_count": "主力计数",
    "extreme_geom": "极端几何",
    "static_osc": "静止/往返",
    "uncountable_alert": "不可数/告警",
}


def find_video_map() -> List[str]:
    vids = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
    if not vids:
        raise FileNotFoundError(f"No MP4 files found in {VIDEO_DIR}")
    return vids


def resolve_video_path(vids: List[str], token: str) -> str:
    matches = [v for v in vids if token in os.path.basename(v)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 video matching '{token}', got {len(matches)}: {matches}")
    return matches[0]


def short_id(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    if len(stem) <= 12:
        return stem
    return f"{stem[:6]}_{stem[-5:]}"


def compute_green_excess(bgr: np.ndarray) -> np.ndarray:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    return np.maximum(0.0, g - 0.5 * (r + b))


def detect_main_spot(
    g_ex: np.ndarray,
    prev_center: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[Tuple[float, float, float, float]], float]:
    """
    Detect the main fringed interference spot while suppressing smooth unfringed ghost disks.
    Returns ((cx, cy, bw, bh) or None, g_max).
    """
    h, w = g_ex.shape
    g_max = float(np.percentile(g_ex, 99.5))
    if g_max < 15.0:
        return None, g_max

    thr = max(12.0, g_max * 0.32)
    mask = (g_ex > thr).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None, g_max

    gx = cv2.Sobel(g_ex, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_ex, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    min_area = max(150, int(w * h * 0.004))
    best_score = -1.0
    best_box = None

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        comp_mask = labels[y:y + bh, x:x + bw] == lbl
        mean_grad = float(grad[y:y + bh, x:x + bw][comp_mask].mean())
        mean_val = float(g_ex[y:y + bh, x:x + bw][comp_mask].mean()) + 1e-3

        # Score favors larger fringed blobs over smaller or smooth ghost disks.
        area_weight = float(np.sqrt(area))
        score = area_weight * (mean_grad + 0.25 * mean_val)

        # Mild temporal proximity bonus to prevent jumping to bright ghost surges.
        if prev_center is not None:
            dist = float(np.hypot(cx - prev_center[0], cy - prev_center[1]))
            diag = float(np.hypot(w, h))
            prox = max(0.35, 1.0 - 0.65 * min(1.0, dist / (0.35 * diag)))
            score *= prox

        if score > best_score:
            best_score = score
            best_box = (cx, cy, float(bw), float(bh))

    return best_box, g_max


def extract_detector_keyframes(vids: List[str], per_video: int = 30) -> int:
    os.makedirs(DET_IMG_DIR, exist_ok=True)
    manifest_path = os.path.join(DET_DIR, "keyframes_manifest.csv")
    rows = []

    print(f"[Job 1] Extracting {per_video} keyframes x {len(vids)} videos -> {DET_IMG_DIR}")
    for vp in vids:
        fname = os.path.basename(vp)
        sid = short_id(fname)
        cap = cv2.VideoCapture(vp)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue

        idxs = np.linspace(0, total - 1, per_video, dtype=int)
        prev_c: Optional[Tuple[float, float]] = None
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            g_ex = compute_green_excess(frame)
            box, g_max = detect_main_spot(g_ex, prev_center=prev_c)
            if box is not None:
                cx, cy, bw, bh = box
                prev_c = (cx, cy)
                ax = max(0, int(round(cx - bw / 2.0)))
                ay = max(0, int(round(cy - bh / 2.0)))
                aw = min(w - ax, int(round(bw)))
                ah = min(h - ay, int(round(bh)))
            else:
                ax, ay, aw, ah = 0, 0, 0, 0

            out_name = f"{sid}_f{int(idx):06d}.jpg"
            out_path = os.path.join(DET_IMG_DIR, out_name)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok_enc:
                continue
            buf.tofile(out_path)
            rows.append({
                "image_file": f"images/{out_name}",
                "source_video": fname,
                "frame_idx": int(idx),
                "time_sec": f"{idx / fps:.3f}",
                "width": w,
                "height": h,
                "auto_x": ax,
                "auto_y": ay,
                "auto_w": aw,
                "auto_h": ah,
                "g_max": f"{g_max:.2f}",
            })
        cap.release()

    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_file", "source_video", "frame_idx", "time_sec",
                "width", "height", "auto_x", "auto_y", "auto_w", "auto_h", "g_max"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Job 1] Done: {len(rows)} keyframes written, manifest={manifest_path}")
    return len(rows)


def snap_to_local_extremum(trace: np.ndarray, nominal_idx: int, radius: int = 12) -> int:
    n = len(trace)
    lo = max(0, nominal_idx - radius)
    hi = min(n - 1, nominal_idx + radius)
    if hi <= lo:
        return int(np.clip(nominal_idx, 0, n - 1))

    best_idx = None
    best_dist = 10**9
    for i in range(max(1, lo), min(n - 2, hi) + 1):
        is_peak = (trace[i] >= trace[i - 1]) and (trace[i] >= trace[i + 1]) and (trace[i] > trace[i - 1] or trace[i] > trace[i + 1])
        is_trough = (trace[i] <= trace[i - 1]) and (trace[i] <= trace[i + 1]) and (trace[i] < trace[i - 1] or trace[i] < trace[i + 1])
        if is_peak or is_trough:
            d = abs(i - nominal_idx)
            if d < best_dist:
                best_dist = d
                best_idx = i

    return int(best_idx) if best_idx is not None else int(np.clip(nominal_idx, 0, n - 1))


def make_clahe_roi(g_ex_roi: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    lo = float(np.percentile(g_ex_roi, 1.0))
    hi = float(np.percentile(g_ex_roi, 99.5))
    if hi - lo < 4.0:
        norm = np.zeros_like(g_ex_roi, dtype=np.uint8)
    else:
        norm = np.clip((g_ex_roi - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    eq = clahe.apply(norm)
    # Render crisp pseudo-green-enhanced BGR for easy visual inspection
    out = np.zeros((eq.shape[0], eq.shape[1], 3), dtype=np.uint8)
    out[:, :, 1] = eq
    out[:, :, 0] = (eq * 0.25).astype(np.uint8)
    out[:, :, 2] = (eq * 0.25).astype(np.uint8)
    return out


def render_waveform_base(
    trace_smooth: np.ndarray,
    count_start: int,
    count_end: int,
    width: int = 960,
    height: int = 120,
) -> np.ndarray:
    canvas = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 48, 20, 18, 22
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    n = len(trace_smooth)
    if n < 2:
        return canvas

    def fx(idx: float) -> int:
        return pad_l + int(round(idx / max(1, n - 1) * pw))

    # Shaded active counting window
    x_s = fx(count_start)
    x_e = fx(count_end)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x_s, pad_t), (x_e, pad_t + ph), (28, 72, 42), -1)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

    # Border & horizontal mid-line
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (70, 75, 85), 1)
    mid_y = pad_t + ph // 2
    cv2.line(canvas, (pad_l, mid_y), (pad_l + pw, mid_y), (45, 50, 58), 1)

    # Waveform polyline
    t_min = float(np.percentile(trace_smooth, 1))
    t_max = float(np.percentile(trace_smooth, 99))
    span = max(1e-3, t_max - t_min)
    pts = []
    for i, val in enumerate(trace_smooth):
        v = np.clip((val - t_min) / span, 0.0, 1.0)
        py = pad_t + ph - 3 - int(round(v * (ph - 6)))
        pts.append([fx(i), py])
    pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts_arr], False, (100, 235, 130), 2, cv2.LINE_AA)

    # Dashed vertical start/end lines
    for xx, col in ((x_s, (70, 255, 120)), (x_e, (90, 200, 255))):
        for yy in range(pad_t, pad_t + ph, 6):
            cv2.line(canvas, (xx, yy), (xx, min(pad_t + ph, yy + 3)), col, 1)

    # Labels (ASCII only for cv2.putText safety)
    cv2.putText(canvas, "Center Intensity (G-ex)", (pad_l + 6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 210, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"START f={count_start}", (max(pad_l, min(width - 130, x_s - 25)), height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 255, 140), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"END f={count_end}", (max(pad_l, min(width - 105, x_e - 20)), height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "HI", (18, pad_t + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 170, 180), 1, cv2.LINE_AA)
    cv2.putText(canvas, "LO", (18, pad_t + ph - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 170, 180), 1, cv2.LINE_AA)

    return canvas


def draw_crosshair(img: np.ndarray, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 12, cy), (cx + 12, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 12), (cx, cy + 12), color, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 4, color, 1, cv2.LINE_AA)


def fit_into_box(img: np.ndarray, box_w: int, box_h: int) -> Tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(box_w / w, box_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((box_h, box_w, 3), (18, 20, 24), dtype=np.uint8)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas, scale, ox, oy


def encode_frames_ffmpeg(
    ffmpeg_exe: str,
    out_path: str,
    width: int,
    height: int,
    fps: float,
    frames_iter,
) -> None:
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-g", "5",
        "-crf", "22",
        "-preset", "fast",
        "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames_iter:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}: {stderr}")
    except Exception:
        proc.kill()
        raise


def build_clip(spec: ClipSpec, src_path: str, ffmpeg_exe: str) -> Dict:
    cap = cv2.VideoCapture(src_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    nom_start = max(0, int(round(spec.start_sec * fps)))
    nom_end = min(src_total - 1, int(round(spec.end_sec * fps)))
    buf_frames = int(round(1.0 * fps))

    orig_start = max(0, nom_start - buf_frames)
    orig_end = min(src_total - 1, nom_end + buf_frames)

    cap.set(cv2.CAP_PROP_POS_FRAMES, orig_start)
    frames: List[np.ndarray] = []
    for _ in range(orig_start, orig_end + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    n = len(frames)
    if n < 10:
        raise RuntimeError(f"Clip {spec.clip_id} too short: {n} frames")

    # Track main spot with EMA smoothing
    raw_boxes: List[Tuple[float, float, float, float, bool]] = []
    prev_c: Optional[Tuple[float, float]] = None
    last_valid = (src_w / 2.0, src_h / 2.0, min(src_w, src_h) * 0.35, min(src_w, src_h) * 0.35)
    g_ex_list: List[np.ndarray] = []

    for fr in frames:
        g_ex = compute_green_excess(fr)
        g_ex_list.append(g_ex)
        box, g_max = detect_main_spot(g_ex, prev_center=prev_c)
        if box is not None:
            cx, cy, bw, bh = box
            # Guard against extreme frame-to-frame size jump
            if prev_c is not None and np.hypot(cx - prev_c[0], cy - prev_c[1]) > 0.35 * min(src_w, src_h):
                # Keep previous if likely AE bloom jump
                raw_boxes.append((last_valid[0], last_valid[1], last_valid[2], last_valid[3], False))
            else:
                last_valid = (cx, cy, bw, bh)
                prev_c = (cx, cy)
                raw_boxes.append((cx, cy, bw, bh, True))
        else:
            raw_boxes.append((last_valid[0], last_valid[1], last_valid[2], last_valid[3], False))

    # First valid initialization if early frames were blackouts
    valid_idxs = [i for i, b in enumerate(raw_boxes) if b[4]]
    if valid_idxs:
        first_v = raw_boxes[valid_idxs[0]]
        for i in range(valid_idxs[0]):
            raw_boxes[i] = (first_v[0], first_v[1], first_v[2], first_v[3], False)

    # EMA smooth box center and fixed robust crop half-size
    alpha = 0.22
    smooth_cx = np.zeros(n, dtype=np.float32)
    smooth_cy = np.zeros(n, dtype=np.float32)
    sizes = [max(b[2], b[3]) for b in raw_boxes if b[4]]
    base_size = float(np.percentile(sizes, 80)) if sizes else min(src_w, src_h) * 0.4
    crop_half = int(np.clip(round(base_size * 0.65), 64, max(src_w, src_h) // 2))

    smooth_cx[0], smooth_cy[0] = raw_boxes[0][0], raw_boxes[0][1]
    for i in range(1, n):
        cx, cy, _, _, is_valid = raw_boxes[i]
        a = alpha if is_valid else 0.0
        smooth_cx[i] = (1.0 - a) * smooth_cx[i - 1] + a * cx
        smooth_cy[i] = (1.0 - a) * smooth_cy[i - 1] + a * cy

    # 1D center-intensity trace (11x11 patch around tracked ROI center)
    trace_raw = np.zeros(n, dtype=np.float32)
    for i in range(n):
        cx, cy = int(round(smooth_cx[i])), int(round(smooth_cy[i]))
        x0, x1 = max(0, cx - 5), min(src_w, cx + 6)
        y0, y1 = max(0, cy - 5), min(src_h, cy + 6)
        patch = g_ex_list[i][y0:y1, x0:x1]
        trace_raw[i] = float(patch.mean()) if patch.size else 0.0
    trace_smooth = gaussian_filter1d(trace_raw, sigma=1.2)

    nom_start_local = int(np.clip(nom_start - orig_start, 0, n - 1))
    nom_end_local = int(np.clip(nom_end - orig_start, 0, n - 1))
    if spec.align_extrema:
        count_start_local = snap_to_local_extremum(trace_smooth, nom_start_local, radius=12)
        count_end_local = snap_to_local_extremum(trace_smooth, nom_end_local, radius=12)
        if count_end_local <= count_start_local + 10:
            count_start_local, count_end_local = nom_start_local, nom_end_local
    else:
        count_start_local, count_end_local = nom_start_local, nom_end_local

    # Render composite 960x440 frames
    OUT_W, OUT_H = 960, 440
    TOP_H = 40
    MID_H = 280
    BOT_H = 120
    wf_base = render_waveform_base(trace_smooth, count_start_local, count_end_local, width=OUT_W, height=BOT_H)
    pad_l, pad_r = 48, 20
    pw = OUT_W - pad_l - pad_r
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    out_rel = f"clips/{spec.clip_id}.mp4"
    out_path = os.path.join(PACK_DIR, out_rel)

    def frame_generator():
        for i in range(n):
            canvas = np.full((OUT_H, OUT_W, 3), (18, 20, 24), dtype=np.uint8)
            fr = frames[i]
            g_ex = g_ex_list[i]
            cx, cy = int(round(smooth_cx[i])), int(round(smooth_cy[i]))

            # Crop square ROI with zero padding if near image edge
            x0, x1 = cx - crop_half, cx + crop_half
            y0, y1 = cy - crop_half, cy + crop_half
            px0, py0 = max(0, -x0), max(0, -y0)
            px1, py1 = max(0, x1 - src_w), max(0, y1 - src_h)
            sx0, sx1 = max(0, x0), min(src_w, x1)
            sy0, sy1 = max(0, y0), min(src_h, y1)

            roi_bgr = fr[sy0:sy1, sx0:sx1]
            roi_gex = g_ex[sy0:sy1, sx0:sx1]
            if px0 or py0 or px1 or py1:
                roi_bgr = cv2.copyMakeBorder(roi_bgr, py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                roi_gex = cv2.copyMakeBorder(roi_gex, py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=0)

            roi_orig_260 = cv2.resize(roi_bgr, (260, 260), interpolation=cv2.INTER_LINEAR)
            roi_enh_260 = cv2.resize(make_clahe_roi(roi_gex, clahe), (260, 260), interpolation=cv2.INTER_LINEAR)
            draw_crosshair(roi_orig_260, (255, 255, 255))
            draw_crosshair(roi_enh_260, (255, 255, 255))

            # Determine counting state
            if i < count_start_local:
                state_text = "PRE-BUFFER: WATCH DIRECTION"
                bar_col = (55, 58, 66)
                border_col = (120, 125, 135)
            elif i <= count_end_local:
                state_text = "COUNTING ACTIVE [COUNT NOW]"
                bar_col = (28, 128, 52)
                border_col = (70, 255, 120)
            else:
                state_text = "POST-BUFFER: STOP COUNTING"
                bar_col = (60, 82, 115)
                border_col = (100, 175, 255)

            # Top banner
            cv2.rectangle(canvas, (0, 0), (OUT_W, TOP_H), bar_col, -1)
            cv2.putText(
                canvas,
                f"{spec.clip_id} [{spec.category}]  f={i:03d}/{n-1:03d} (orig={orig_start+i})  fps={fps:.2f}",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                state_text,
                (OUT_W - 300, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Left panel: full-frame context
            left_box, scale, ox, oy = fit_into_box(fr, 320, 260)
            bx0 = ox + int(round(sx0 * scale))
            by0 = oy + int(round(sy0 * scale))
            bx1 = ox + int(round(sx1 * scale))
            by1 = oy + int(round(sy1 * scale))
            cv2.rectangle(left_box, (bx0, by0), (bx1, by1), (255, 230, 0), 2)
            canvas[TOP_H + 10:TOP_H + 270, 10:330] = left_box
            cv2.putText(canvas, "Full Context", (18, TOP_H + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

            # Middle panel: Zoomed original ROI
            mx = 355
            canvas[TOP_H + 10:TOP_H + 270, mx:mx + 260] = roi_orig_260
            cv2.rectangle(canvas, (mx, TOP_H + 10), (mx + 260, TOP_H + 270), border_col, 2)
            cv2.putText(canvas, "Zoomed ROI (Original)", (mx + 8, TOP_H + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

            # Right panel: Zoomed CLAHE Green-Excess ROI
            rx = 640
            canvas[TOP_H + 10:TOP_H + 270, rx:rx + 260] = roi_enh_260
            cv2.rectangle(canvas, (rx, TOP_H + 10), (rx + 260, TOP_H + 270), border_col, 2)
            cv2.putText(canvas, "Zoomed G-ex + CLAHE", (rx + 8, TOP_H + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)

            # Bottom waveform + playhead cursor
            wf = wf_base.copy()
            px = pad_l + int(round(i / max(1, n - 1) * pw))
            cv2.line(wf, (px, 18), (px, BOT_H - 22), (40, 60, 255), 2)
            canvas[TOP_H + MID_H:OUT_H, 0:OUT_W] = wf

            yield canvas

    encode_frames_ffmpeg(ffmpeg_exe, out_path, OUT_W, OUT_H, fps, frame_generator())

    return {
        "clip_id": spec.clip_id,
        "category": spec.category,
        "category_zh": CATEGORY_LABELS_ZH[spec.category],
        "source_video": os.path.basename(src_path),
        "video_rel_path": out_rel,
        "fps": round(fps, 4),
        "total_frames": int(n),
        "orig_start_frame": int(orig_start),
        "count_start_local": int(count_start_local),
        "count_end_local": int(count_end_local),
        "orig_count_start_frame": int(orig_start + count_start_local),
        "orig_count_end_frame": int(orig_start + count_end_local),
        "active_duration_sec": round((count_end_local - count_start_local) / fps, 2),
        "description_zh": spec.description_zh,
        "file_size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
    }


def main() -> int:
    t0 = time.time()
    os.makedirs(CLIPS_DIR, exist_ok=True)
    vids = find_video_map()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Found {len(vids)} source videos; ffmpeg={ffmpeg_exe}")

    # Job 1: Stage 1 detector keyframes
    extract_detector_keyframes(vids, per_video=30)

    # Job 2: Stratified 33-clip annotation pack
    print(f"\n[Job 2] Rendering {len(CLIP_SPECS)} composite annotation clips -> {CLIPS_DIR}")
    manifest: List[Dict] = []
    for idx, spec in enumerate(CLIP_SPECS, 1):
        src_path = resolve_video_path(vids, spec.match_token)
        ts = time.time()
        entry = build_clip(spec, src_path, ffmpeg_exe)
        manifest.append(entry)
        print(
            f"  [{idx:02d}/{len(CLIP_SPECS)}] {entry['clip_id']} ({entry['category']}) "
            f"{entry['total_frames']}f active={entry['active_duration_sec']:.1f}s "
            f"[{entry['count_start_local']}..{entry['count_end_local']}] "
            f"{entry['file_size_mb']:.2f}MB ({time.time() - ts:.1f}s)"
        )

    json_path = os.path.join(PACK_DIR, "clips_manifest.json")
    js_path = os.path.join(PACK_DIR, "clips_manifest.js")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.CLIPS_MANIFEST = ")
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write(";\n")

    print(f"\nAll done in {time.time() - t0:.1f}s.")
    print(f"Manifest JSON: {json_path}")
    print(f"Manifest JS:   {js_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
