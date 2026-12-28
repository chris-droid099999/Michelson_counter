#!/usr/bin/env python3
"""
Build offline telemetry bundle & poster frames for the MI-02 Optical Metrology Workbench (web/index.html).

Outputs:
  - web/posters/<specimen_id>.jpg   (6 representative crisp poster frames)
  - web/data/telemetry_bundle.js    (window.MICHELSON_BUNDLE = {...}, zero-server file:// ready)
"""

import csv
import json
import os
import re
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMOS_DIR = os.path.join(ROOT, "deliverables", "demos_v2")
POSTERS_DIR = os.path.join(ROOT, "web", "posters")
DATA_DIR = os.path.join(ROOT, "web", "data")
os.makedirs(POSTERS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

SPECIMEN_DEFS = [
    {
        "id": "d04e",
        "index": "01",
        "shortName": "d04e",
        "file": "demo_v2_d04e_clean",
        "posterFrame": 120,
        "titleZh": "暗室基准单向连续计数",
        "tagZh": "CLEAN",
        "qaStatus": "PASS",
        "qaNoteZh": "零误冻，曲线平滑，无鬼影渗入。",
        "summaryZh": "720p 暗室绿光稳定基准视频，测试标准慢速至中速单向吐环连续跟踪与零偏置累积精度。",
    },
    {
        "id": "0ff7",
        "index": "02",
        "shortName": "0ff7",
        "file": "demo_v2_0ff7_extreme_ellipse",
        "posterFrame": 120,
        "titleZh": "陡斜大椭圆反向计数",
        "tagZh": "ELLIPSE",
        "qaStatus": "PASS",
        "qaNoteZh": "陡斜椭圆稳定跟踪，低对比开段与不确定区间已保护。",
        "summaryZh": "大倾角椭圆干涉环（负向陷入计数），检验非圆对称条件下的群等变方向稳定性。",
    },
    {
        "id": "sag33",
        "index": "03",
        "shortName": "SAG33",
        "file": "demo_v2_sag33_oscillation",
        "posterFrame": 150,
        "titleZh": "低信噪比往返过零振荡",
        "tagZh": "LOW-SNR",
        "qaStatus": "PASS",
        "qaNoteZh": "过零往返清晰，低信噪比区间明确标注 [LOW-SNR]。",
        "summaryZh": "微调旋钮来回过零抖动与低对比度片段，验证双向对称性与零净漂移保持能力。",
    },
    {
        "id": "ac1e",
        "index": "04",
        "shortName": "ac1e",
        "file": "demo_v2_ac1e_speckle_buried",
        "posterFrame": 100,
        "titleZh": "散斑淹没不可数全片锁定",
        "tagZh": "LOCKED",
        "qaStatus": "PASS",
        "qaNoteZh": "全部帧果断标红 dφ=FROZEN，零幻觉漂移（含 >60% 离线全片锁定保护）。",
        "summaryZh": "严重静态团块散斑完全淹没干涉条纹，检验门控系统的零误计、零累计漂移拒识能力。",
    },
    {
        "id": "c104",
        "index": "05",
        "shortName": "c104",
        "file": "demo_v2_c104_washout_burst",
        "posterFrame": 120,
        "titleZh": "突发局部洗白门控拦截",
        "tagZh": "BURST",
        "qaStatus": "PASS WITH NOTES",
        "qaNoteZh": "精准冻住 f=1320 突发（ens_std=0.116）；相邻轻模糊帧仍保持绿框。",
        "summaryZh": "主体清晰但含短时局部过曝洗白突发，依靠 3 模型认知分歧 ens_std 精确触发冻结。",
    },
    {
        "id": "saqvt",
        "index": "06",
        "shortName": "saqvt",
        "file": "demo_v2_saqvt_unseen_stress",
        "posterFrame": 160,
        "titleZh": "未见强过曝与黑屏恢复",
        "tagZh": "STRESS",
        "qaStatus": "PASS WITH NOTES",
        "qaNoteZh": "过曝/黑屏准确冻结并屏蔽 q=--，自动恢复绿框；偶见左侧鬼影入框。",
        "summaryZh": "未参与微调的极端自动曝光波动片段（含全黑与大面积削顶过曝），验证冻结-恢复闭环。",
    },
]


def load_manifest():
    p = os.path.join(ROOT, "data", "annotation_pack", "clips_manifest.js")
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"window\.CLIPS_MANIFEST\s*=\s*(\[.*\]);?\s*$", txt, flags=re.S)
    if not m:
        raise RuntimeError("Failed to parse clips_manifest.js")
    return json.loads(m.group(1))


def extract_poster(video_path: str, out_jpg: str, target_frame: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = max(0, min(nf - 1, target_frame))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame from {video_path}")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError(f"Failed to encode poster JPEG for {video_path}")
    with open(out_jpg, "wb") as fp:
        fp.write(buf.tobytes())
    return w, h, round(fps, 3), nf


def build_specimens():
    specimens = []
    for d in SPECIMEN_DEFS:
        mp4_name = d["file"] + ".mp4"
        csv_name = d["file"] + ".csv"
        mp4_path = os.path.join(DEMOS_DIR, mp4_name)
        csv_path = os.path.join(DEMOS_DIR, csv_name)
        poster_path = os.path.join(POSTERS_DIR, f"{d['id']}.jpg")

        w, h, fps, nf = extract_poster(mp4_path, poster_path, d["posterFrame"])

        frames, t, dphi, cum, q, std, rcons, dog, hpr, state, reason = [], [], [], [], [], [], [], [], [], [], []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                frames.append(int(row["frame"]))
                t.append(round(float(row["time_sec"]), 3))
                dphi.append(round(float(row["dphi_rings"]), 5))
                cum.append(round(float(row["cum_rings"]), 4))
                q.append(round(float(row["q_prob"]), 4))
                std.append(round(float(row["ens_std"]), 5))
                rcons.append(round(float(row["r_cons"]), 4))
                dog.append(round(float(row["inner_dog"]), 4))
                hpr.append(round(float(row["inner_hpr"]), 4))
                state.append(row["state"])
                reason.append(row["reason"])

        n = len(frames)
        valid_count = sum(1 for s in state if s == "VALID")
        low_snr_count = sum(1 for s in state if s == "LOW-SNR")
        # Strictly count ONLY WASHOUT / LOST as frozen (LOW-SNR is caution, NOT frozen!)
        frozen_count = sum(1 for s in state if s in ("WASHOUT", "LOST"))

        # Contiguous freeze spans [startIdx, endIdx, primaryReason]
        freeze_ranges = []
        i = 0
        while i < n:
            if state[i] in ("WASHOUT", "LOST"):
                j = i
                rc = {}
                while j < n and state[j] in ("WASHOUT", "LOST"):
                    r = reason[j] if reason[j] and reason[j] != "OK" else state[j]
                    rc[r] = rc.get(r, 0) + 1
                    j += 1
                primary = max(rc.items(), key=lambda x: x[1])[0]
                freeze_ranges.append([i, j - 1, primary])
                i = j
            else:
                i += 1

        spec = {
            "id": d["id"],
            "index": d["index"],
            "shortName": d["shortName"],
            "titleZh": d["titleZh"],
            "tagZh": d["tagZh"],
            "qaStatus": d["qaStatus"],
            "qaNoteZh": d["qaNoteZh"],
            "summaryZh": d["summaryZh"],
            "videoPath": f"../deliverables/demos_v2/{mp4_name}",
            "csvPath": f"../deliverables/demos_v2/{csv_name}",
            "posterPath": f"./posters/{d['id']}.jpg",
            "csvFilename": csv_name,
            "fps": fps,
            "width": w,
            "height": h,
            "nFrames": n,
            "videoFrames": nf,
            "validCount": valid_count,
            "lowSnrCount": low_snr_count,
            "frozenCount": frozen_count,
            "netRings": cum[-1] if cum else 0.0,
            "dispUm532": round((cum[-1] * 532.0 / 2000.0) if cum else 0.0, 4),
            "posterFrame": d["posterFrame"],
            "freezeRanges": freeze_ranges,
            "frames": frames,
            "t": t,
            "dphi": dphi,
            "cum": cum,
            "q": q,
            "std": std,
            "rcons": rcons,
            "dog": dog,
            "hpr": hpr,
            "state": state,
            "reason": reason,
        }
        specimens.append(spec)
        print(
            f"[SPEC {d['index']}] {d['id']:6s}  n={n:3d}  valid={valid_count:3d}  "
            f"low_snr={low_snr_count:2d}  frozen={frozen_count:3d}  "
            f"spans={len(freeze_ranges):2d}  net={spec['netRings']:+.2f} r  ({spec['dispUm532']:+.2f} um)"
        )
    return specimens


def build_benchmarks():
    sota = json.load(open(os.path.join(ROOT, "results", "sota_v2_eval_summary.json"), encoding="utf-8"))
    v1_bench = json.load(open(os.path.join(ROOT, "results", "v2_baseline_r014_benchmark.json"), encoding="utf-8"))
    deploy_v2 = json.load(open(os.path.join(ROOT, "results", "deploy_benchmark_v2.json"), encoding="utf-8"))

    # Optional v1 b5/cyc reference
    b5_v1_mae = 0.00899
    cyc_u3_v1 = 0.03521
    b5_path = os.path.join(ROOT, "results", "b5_clean_ideal.json")
    if os.path.exists(b5_path):
        b5j = json.load(open(b5_path, encoding="utf-8"))
        for key in ("R014_sim2real_best", "R014", "best"):
            if isinstance(b5j, dict) and key in b5j and isinstance(b5j[key], dict) and "mae_rings" in b5j[key]:
                b5_v1_mae = round(float(b5j[key]["mae_rings"]), 5)
                break
    rc_path = os.path.join(ROOT, "results", "real_consistency.json")
    if os.path.exists(rc_path):
        rcj = json.load(open(rc_path, encoding="utf-8"))
        if isinstance(rcj, dict) and "unseen3_cyc_mean" in rcj:
            cyc_u3_v1 = round(float(rcj["unseen3_cyc_mean"]), 5)

    v1_sv = v1_bench["sim_v4_hard"]["none"]
    v1_ps = v1_sv["per_slice"]

    def extract_sota_row(label, key, mode="d4_4"):
        m = sota[key]["modes"][mode]
        sv = m["sim_v4"]
        ps = sv["per_slice"]
        cons = m["real"]["consistency"]
        gs = m["real"]["group_summary"]
        return {
            "label": label,
            "key": f"{key}_{mode}",
            "mae": sv["overall_valid_mae"],
            "woF1": sv["wo_f1"],
            "woAuroc": sv["wo_auroc"],
            "b5": m["b5"]["mae_rings"],
            "cycAll": cons["cyc_all"],
            "cycU3": cons["cyc_unseen3"],
            "clean": ps["clean"]["mae_rings"],
            "ext": ps["extreme_elliptic_edge"]["mae_rings"],
            "spk": ps["heavy_speckle"]["mae_rings"],
            "nyq": ps["near_nyquist"]["mae_rings"],
            "brt": ps["bright_lowres_handheld"]["mae_rings"],
            "woRec": ps["washout_motion_ae"]["neg_recall"],
            "burRec": ps["speckle_buried_uncountable"]["neg_recall"],
            "retD04e": gs["C01-C04_d04e"]["mean_valid_ratio"],
            "retC104": gs["C06-C09_c104"]["mean_valid_ratio"],
            "retSag": gs["C24-C26_static_osc"]["mean_valid_ratio"],
        }

    models = [
        {
            "label": "v1 R014 (基准)",
            "key": "v1_R014_none",
            "mae": v1_sv["overall_valid_mae"],
            "woF1": v1_sv["wo_f1"],
            "woAuroc": v1_sv["wo_auroc"],
            "b5": b5_v1_mae,
            "cycAll": None,
            "cycU3": cyc_u3_v1,
            "clean": v1_ps["clean"]["mae_rings"],
            "ext": v1_ps["extreme_elliptic_edge"]["mae_rings"],
            "spk": v1_ps["heavy_speckle"]["mae_rings"],
            "nyq": v1_ps["near_nyquist"]["mae_rings"],
            "brt": v1_ps["bright_lowres_handheld"]["mae_rings"],
            "woRec": v1_ps["washout_motion_ae"]["neg_recall"],
            "burRec": v1_ps["speckle_buried_uncountable"]["neg_recall"],
            "retD04e": 1.0,
            "retC104": 1.0,
            "retSag": 1.0,
        },
        extract_sota_row("M2 (4f C32)", "M2_pre", "d4_4"),
        extract_sota_row("M1 (6f C32)", "M1_pre", "d4_4"),
        extract_sota_row("M0 (6f C48)", "M0_pre", "d4_4"),
        extract_sota_row("ENS_3het_pre", "ENS_3het_pre", "d4_4"),
        extract_sota_row("ENS_3het_s2r ★", "ENS_3het_s2r", "d4_4"),
    ]

    v2_flag = models[-1]
    slice_defs = [
        ("clean", "理想暗室基准", "clean", "mae", "MAE r/f ↓"),
        ("ext", "极端 1:2 椭圆", "ext", "mae", "MAE r/f ↓"),
        ("spk", "重度散斑干扰", "spk", "mae", "MAE r/f ↓"),
        ("nyq", "近奈奎斯特极速", "nyq", "mae", "MAE r/f ↓"),
        ("brt", "亮室低清手持", "brt", "mae", "MAE r/f ↓"),
        ("woRec", "瞬时洗白召回", "woRec", "rec", "Recall ↑"),
        ("burRec", "散斑淹没召回", "burRec", "rec", "Recall ↑"),
    ]
    slices = [
        {
            "id": sid,
            "nameZh": name,
            "kind": kind,
            "unit": unit,
            "v1": models[0][field],
            "v2": v2_flag[field],
        }
        for sid, name, field, kind, unit in slice_defs
    ]

    deploy_rows = [
        {
            "label": "M1_6f_C32 (none)",
            "note": "最快单模型 · 18.22 MB TS",
            "gpuMs": deploy_v2["gpu_bf16_b1"]["M1_6f_C32_none"]["ms"],
            "gpuFps": deploy_v2["gpu_bf16_b1"]["M1_6f_C32_none"]["fps"],
            "cpuMs": deploy_v2["torchscript"]["M1_6f_C32"]["cpu_b1_ms"],
            "cpuFps": deploy_v2["torchscript"]["M1_6f_C32"]["cpu_b1_fps"],
            "sizeMb": deploy_v2["torchscript"]["M1_6f_C32"]["size_mb"],
            "parity": deploy_v2["torchscript"]["M1_6f_C32"]["max_abs_diff"],
        },
        {
            "label": "M0_6f_C48 (none)",
            "note": "最强单模型 · 39.54 MB TS",
            "gpuMs": deploy_v2["gpu_bf16_b1"]["M0_6f_C48_none"]["ms"],
            "gpuFps": deploy_v2["gpu_bf16_b1"]["M0_6f_C48_none"]["fps"],
            "cpuMs": deploy_v2["torchscript"]["M0_6f_C48"]["cpu_b1_ms"],
            "cpuFps": deploy_v2["torchscript"]["M0_6f_C48"]["cpu_b1_fps"],
            "sizeMb": deploy_v2["torchscript"]["M0_6f_C48"]["size_mb"],
            "parity": deploy_v2["torchscript"]["M0_6f_C48"]["max_abs_diff"],
        },
        {
            "label": "ENS_3het_s2r (none)",
            "note": "3模型实时流 (>30 FPS)",
            "gpuMs": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_none"]["ms"],
            "gpuFps": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_none"]["fps"],
            "cpuMs": None,
            "cpuFps": None,
            "sizeMb": None,
            "parity": None,
        },
        {
            "label": "ENS_3het_s2r (rev)",
            "note": "双向对称零偏置模式",
            "gpuMs": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_rev"]["ms"],
            "gpuFps": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_rev"]["fps"],
            "cpuMs": None,
            "cpuFps": None,
            "sizeMb": None,
            "parity": None,
        },
        {
            "label": "ENS_3het_s2r (d4_4)",
            "note": "离线最高精度 SOTA 模式",
            "gpuMs": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_d4_4"]["ms"],
            "gpuFps": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_d4_4"]["fps"],
            "cpuMs": None,
            "cpuFps": None,
            "sizeMb": None,
            "parity": None,
        },
    ]

    return {
        "device": deploy_v2["gpu_bf16_b1"]["device"],
        "models": models,
        "slices": slices,
        "deploy": deploy_rows,
        "headline": {
            "v1Mae": models[0]["mae"],
            "v2Mae": v2_flag["mae"],
            "v2PreMae": models[4]["mae"],
            "v1WoF1": models[0]["woF1"],
            "v2WoF1": v2_flag["woF1"],
            "v1B5": models[0]["b5"],
            "v2B5": v2_flag["b5"],
            "v1CycU3": models[0]["cycU3"],
            "v2CycU3": v2_flag["cycU3"],
            "m1Fps": deploy_v2["gpu_bf16_b1"]["M1_6f_C32_none"]["fps"],
            "ensFps": deploy_v2["gpu_bf16_b1"]["ENS_3het_s2r_none"]["fps"],
        },
    }


def build_clips33():
    manifest = load_manifest()
    v1_eval = json.load(open(os.path.join(ROOT, "results", "real_eval_R014_sim2real_best.json"), encoding="utf-8"))
    v2_eval = json.load(open(os.path.join(ROOT, "results", "real_eval_SOTA_v2_ENS_3het_s2r_d4_4.json"), encoding="utf-8"))
    v1_map = {r["clip_id"]: r for r in v1_eval["rows"]}
    v2_map = {r["clip_id"]: r for r in v2_eval["rows"]}

    joined = []
    for m in manifest:
        cid = m["clip_id"]
        r1 = v1_map.get(cid, {})
        r2 = v2_map.get(cid, {})
        joined.append({
            "clip_id": cid,
            "category": m.get("category", ""),
            "category_zh": m.get("category_zh", ""),
            "description_zh": m.get("description_zh", ""),
            "source_video": m.get("source_video", ""),
            "active_duration_sec": m.get("active_duration_sec", 0),
            "v1_net": r1.get("net_rings"),
            "v2_net": r2.get("net_rings"),
            "v2_abs": r2.get("abs_rings"),
            "v2_valid_ratio": r2.get("valid_ratio"),
            "v2_mean_q": r2.get("mean_q"),
        })
    return joined


def main():
    specimens = build_specimens()
    benchmarks = build_benchmarks()
    clips33 = build_clips33()
    raw_dir = os.path.join(ROOT, "迈克尔逊视频")
    raw_videos = sorted(
        f for f in os.listdir(raw_dir) if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
    ) if os.path.isdir(raw_dir) else []

    bundle = {
        "generatedAt": "2026-12-25",
        "version": "MI-02 / SOTA v2 (ENS_3het_s2r)",
        "specimens": specimens,
        "benchmarks": benchmarks,
        "clips33": clips33,
        "rawVideos": raw_videos,
    }

    out_js = os.path.join(DATA_DIR, "telemetry_bundle.js")
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.MICHELSON_BUNDLE = ")
        json.dump(bundle, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    size_kb = os.path.getsize(out_js) / 1024.0
    print(f"\nWrote {out_js} ({size_kb:.1f} KB), clips33={len(clips33)}, rawVideos={len(raw_videos)}")


if __name__ == "__main__":
    main()
