#!/usr/bin/env python3
"""
Export pruned browser-ready ONNX models for realtime_web/:
  - FringeFlowNetV4Nano (4f, 128x128) -> FP32 (~1.6 MB) + FP16 (~0.85 MB)
  - SOTA M1-Pro (6f, 192x192)         -> FP32 (~18.2 MB) + FP16 (~9.2 MB)

Omits training-only quad_head & mask_logit output for minimum memory bandwidth.
Verifies exact PyTorch vs ONNX Runtime parity and benchmarks CPU B=1 latency/FPS.
"""

import json
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxconverter_common import float16

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, SRC_DIR)

from model_fringe_flow_nano import FringeFlowNetV4Nano
from model_fringe_flow_v3 import FringeFlowNetV3

OUT_DIR = os.path.join(ROOT_DIR, "realtime_web", "models")
OUT_JSON = os.path.join(ROOT_DIR, "results", "nano_web_benchmark.json")


class NanoExportWrapper(nn.Module):
    def __init__(self, core: FringeFlowNetV4Nano):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        return self.core.export_forward(x)


class M1ExportWrapper(nn.Module):
    def __init__(self, core: FringeFlowNetV3):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        out = self.core(x)
        return out["vec"], out["q_logit"]


def bench_ort(onnx_path: str, dummy_np: np.ndarray, n_rep: int = 40):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    o_vec, o_q = sess.run(None, {"frames": dummy_np})
    for _ in range(5):
        sess.run(None, {"frames": dummy_np})
    t0 = time.perf_counter()
    for _ in range(n_rep):
        sess.run(None, {"frames": dummy_np})
    ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    return o_vec, o_q, ms


def export_one(tag: str, wrap: nn.Module, in_shape: tuple, out_fp32: str, out_fp16: str) -> dict:
    wrap.eval()
    dummy = torch.randn(*in_shape, dtype=torch.float32)
    with torch.no_grad():
        ref_vec, ref_q = wrap(dummy)
    ref_v_np, ref_q_np = ref_vec.numpy(), ref_q.numpy()

    os.makedirs(os.path.dirname(out_fp32), exist_ok=True)
    torch.onnx.export(
        wrap,
        dummy,
        out_fp32,
        input_names=["frames"],
        output_names=["dphi_vec", "q_logit"],
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(out_fp32))

    # Verify FP32 parity & CPU speed
    o32_v, o32_q, ms32 = bench_ort(out_fp32, dummy.numpy(), n_rep=60 if in_shape[-1] == 128 else 20)
    diff32 = float(max(np.abs(o32_v - ref_v_np).max(), np.abs(o32_q - ref_q_np).max()))
    sz32_mb = os.path.getsize(out_fp32) / (1024 * 1024)

    # Convert to FP16 with FP32 I/O (skip gracefully if exporter hits internal Cast mismatch)
    fp16_info = None
    try:
        m_fp32 = onnx.load(out_fp32)
        m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True, op_block_list=["Cast"])
        onnx.save(m_fp16, out_fp16)
        o16_v, o16_q, ms16 = bench_ort(out_fp16, dummy.numpy(), n_rep=60 if in_shape[-1] == 128 else 20)
        diff16 = float(max(np.abs(o16_v - ref_v_np).max(), np.abs(o16_q - ref_q_np).max()))
        sz16_mb = os.path.getsize(out_fp16) / (1024 * 1024)
        fp16_info = {
            "path": out_fp16,
            "size_mb": round(sz16_mb, 2),
            "max_abs_diff": round(diff16, 6),
            "ort_cpu_ms": round(ms16, 2),
            "ort_cpu_fps": round(1000.0 / ms16, 1),
        }
    except Exception as exc:
        if os.path.isfile(out_fp16):
            os.remove(out_fp16)
        fp16_info = {"skipped": str(exc)}

    res = {
        "tag": tag,
        "input_shape": list(in_shape),
        "fp32": {
            "path": out_fp32,
            "size_mb": round(sz32_mb, 2),
            "max_abs_diff": round(diff32, 6),
            "ort_cpu_ms": round(ms32, 2),
            "ort_cpu_fps": round(1000.0 / ms32, 1),
        },
        "fp16": fp16_info,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def main():
    nano_ck = os.path.join(ROOT_DIR, "deliverables", "realtime_nano", "FringeFlow_Nano_best_ema_light.pt")
    m1_ck = os.path.join(ROOT_DIR, "deliverables", "sota_v2", "SOTA_M1_s2r_best_ema_light.pt")

    ck_n = torch.load(nano_ck, map_location="cpu", weights_only=False)
    bc_n = int(ck_n.get("args", {}).get("base_ch", 32))
    m_nano = FringeFlowNetV4Nano(in_frames=4, base_ch=bc_n, use_aux_quad=False)
    sd_n = ck_n["ema"] if "ema" in ck_n else ck_n["model"]
    # Strict=False only for dropping unused quad_head if needed; here quad_head exists so strict=True works
    m_nano.load_state_dict(sd_n, strict=True)
    res_n = export_one(
        f"FringeFlow-Nano-C{bc_n}",
        NanoExportWrapper(m_nano),
        (1, 4, 128, 128),
        os.path.join(OUT_DIR, "fringe_flow_nano.onnx"),
        os.path.join(OUT_DIR, "fringe_flow_nano_fp16.onnx"),
    )

    ck_m1 = torch.load(m1_ck, map_location="cpu", weights_only=False)
    m_m1 = FringeFlowNetV3(in_frames=6, base_ch=32, head_mode="direct", use_aux_quad=True, use_stride2_diff=True)
    m_m1.load_state_dict(ck_m1["ema"] if "ema" in ck_m1 else ck_m1["model"], strict=True)
    res_m1 = export_one(
        "M1-Pro-6f-C32",
        M1ExportWrapper(m_m1),
        (1, 6, 192, 192),
        os.path.join(OUT_DIR, "fringe_flow_m1_pro.onnx"),
        os.path.join(OUT_DIR, "fringe_flow_m1_pro_fp16.onnx"),
    )

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"nano": res_n, "m1_pro": res_m1}, f, ensure_ascii=False, indent=2)
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
