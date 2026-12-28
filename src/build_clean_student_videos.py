#!/usr/bin/env python3
"""
Create 100% jargon-free student optical videos & poster frames by cleanly cropping
out the developer HUD header (y=0..44) and bottom chart (y=332..456) from deliverables/demos_v2/*.mp4,
and cleanly masking the two tiny English subplot captions ("Tracked ROI", "Model Input (3-Model+D4)").

Does NOT modify deliverables/demos_v2/ (preserves archived Phase 4 engineering demos untouched).
"""

import json
import os
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT, "deliverables", "demos_v2")
OUT_VID_DIR = os.path.join(ROOT, "web", "demos_clean")
OUT_POS_DIR = os.path.join(ROOT, "web", "posters_clean")
BUNDLE_JS = os.path.join(ROOT, "web", "data", "telemetry_bundle.js")
os.makedirs(OUT_VID_DIR, exist_ok=True)
os.makedirs(OUT_POS_DIR, exist_ok=True)

ITEMS = [
    ("d04e", "demo_v2_d04e_clean.mp4", 120),
    ("0ff7", "demo_v2_0ff7_extreme_ellipse.mp4", 120),
    ("sag33", "demo_v2_sag33_oscillation.mp4", 150),
    ("ac1e", "demo_v2_ac1e_speckle_buried.mp4", 100),
    ("c104", "demo_v2_c104_washout_burst.mp4", 120),
    ("saqvt", "demo_v2_saqvt_unseen_stress.mp4", 160),
]

OUT_W, OUT_H = 960, 286  # Crop y=46..332 from 960x456 (clean 3-panel optical strip, zero HUD!)
BG = (14, 15, 14)


def clean_frame(fr: np.ndarray) -> np.ndarray:
    crop = fr[46:332, 0:960].copy()
    # Replace dark background margin subtly to match web optical viewport
    # Mask tiny English subplot labels above the right two squares:
    #   "Tracked ROI" was drawn inside 440..700, 61..321 at (448, 78)
    #   "Model Input (3-Model+D4)" was drawn above 720..940, 81..301 at (722, 74)
    cv2.rectangle(crop, (718, 10), (945, 34), BG, -1)
    # Keep top edge of Tracked ROI border intact while painting out the text line inside (y=17..35 in cropped coords -> orig y=63..81)
    roi_patch = crop[35:52, 444:546].copy()
    # Soft median fill from the clean strip just below the caption inside ROI
    fill_color = np.median(crop[36:44, 444:546].reshape(-1, 3), axis=0).astype(np.uint8)
    cv2.rectangle(crop, (443, 18), (548, 36), tuple(int(c) for c in fill_color), -1)
    return crop


def process_one(sid: str, fname: str, poster_idx: int):
    in_path = os.path.join(SRC_DIR, fname)
    out_name = f"clean_{sid}.mp4"
    out_path = os.path.join(OUT_VID_DIR, out_name)
    poster_path = os.path.join(OUT_POS_DIR, f"{sid}.jpg")

    cap = cv2.VideoCapture(in_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps:.6f}", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "21", "-preset", "fast", "-movflags", "+faststart", out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    cnt = 0
    saved_poster = False
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        cf = clean_frame(fr)
        proc.stdin.write(cf.tobytes())
        if cnt == min(poster_idx, nf - 1):
            ok_j, buf = cv2.imencode(".jpg", cf, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok_j:
                with open(poster_path, "wb") as fp:
                    fp.write(buf.tobytes())
                saved_poster = True
        cnt += 1
    cap.release()
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {fname}: {err}")
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[CLEAN] {sid:6s} -> {out_name} ({cnt}f, {OUT_W}x{OUT_H}, {sz_mb:.2f} MB, poster={saved_poster})")


def main():
    for sid, fname, p_idx in ITEMS:
        process_one(sid, fname, p_idx)
    print("All clean student videos & posters generated.")


if __name__ == "__main__":
    main()
