#!/usr/bin/env python3
"""
Step 4: Export TorchScript deployment bundles for SOTA v2 (M0 6f C48 & M1 6f C32),
verify numerical parity, and benchmark local RTX 4060 (BF16) & CPU latency/FPS.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ensemble_v3 import predict_het_ensemble_tta
from eval_v3_suite import load_any_model

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOTA_DIR = os.path.join(ROOT_DIR, "deliverables", "sota_v2")
OUT_JSON = os.path.join(ROOT_DIR, "results", "deploy_benchmark_v2.json")


class TSWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        out = self.core(x)
        return out["vec"], out["q_logit"], out["mask_logit"]


def export_ts(ckpt_path: str, out_path: str, in_frames: int) -> dict:
    core, meta = load_any_model(ckpt_path, torch.device("cpu"))
    wrap = TSWrapper(core).eval()
    dummy = torch.randn(1, in_frames, 192, 192)
    with torch.no_grad():
        ref_vec, ref_q, ref_m = wrap(dummy)
        traced = torch.jit.trace(wrap, dummy, check_trace=False)
        with open(out_path, "wb") as f:
            torch.jit.save(traced, f)
        with open(out_path, "rb") as f:
            loaded = torch.jit.load(f, map_location="cpu").eval()
        ts_vec, ts_q, ts_m = loaded(dummy)
        max_diff = float(max(
            (ref_vec - ts_vec).abs().max().item(),
            (ref_q - ts_q).abs().max().item(),
            (ref_m - ts_m).abs().max().item(),
        ))
        # CPU latency (batch=1)
        for _ in range(3):
            loaded(dummy)
        t0 = time.perf_counter()
        n_cpu = 15
        for _ in range(n_cpu):
            loaded(dummy)
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_cpu

    sz_mb = os.path.getsize(out_path) / (1024 ** 2)
    return {
        "ts_path": out_path,
        "size_mb": round(sz_mb, 2),
        "params_m": meta["params_m"],
        "max_abs_diff": round(max_diff, 7),
        "cpu_b1_ms": round(cpu_ms, 2),
        "cpu_b1_fps": round(1000.0 / cpu_ms, 1),
    }


@torch.no_grad()
def bench_gpu(members, device, tta_mode: str, n_rep: int = 40) -> dict:
    x6 = torch.randn(1, 6, 192, 192, device=device)
    for _ in range(8):
        predict_het_ensemble_tta(members, x6, tta_mode=tta_mode)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_rep):
        predict_het_ensemble_tta(members, x6, tta_mode=tta_mode)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    return {"ms": round(ms, 2), "fps": round(1000.0 / ms, 1)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_m0 = os.path.join(SOTA_DIR, "SOTA_M0_s2r_best_ema_light.pt")
    p_m1 = os.path.join(SOTA_DIR, "SOTA_M1_s2r_best_ema_light.pt")
    p_m2 = os.path.join(SOTA_DIR, "SOTA_M2_s2r_best_ema_light.pt")

    print("=== Exporting TorchScript ===")
    ts_m0 = export_ts(p_m0, os.path.join(SOTA_DIR, "fringe_flow_v3_m0_6f_c48.ts.pt"), 6)
    print("  M0:", ts_m0)
    ts_m1 = export_ts(p_m1, os.path.join(SOTA_DIR, "fringe_flow_v3_m1_6f_c32.ts.pt"), 6)
    print("  M1:", ts_m1)

    print("\n=== Benchmarking RTX 4060 GPU (BF16, B=1) ===")
    m0, _ = load_any_model(p_m0, device)
    m1, _ = load_any_model(p_m1, device)
    m2, _ = load_any_model(p_m2, device)
    gpu = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "M1_6f_C32_none": bench_gpu([(m1, 6)], device, "none"),
        "M1_6f_C32_rev": bench_gpu([(m1, 6)], device, "rev"),
        "M0_6f_C48_none": bench_gpu([(m0, 6)], device, "none"),
        "M0_6f_C48_d4_4": bench_gpu([(m0, 6)], device, "d4_4"),
        "ENS_3het_s2r_none": bench_gpu([(m0, 6), (m1, 6), (m2, 4)], device, "none"),
        "ENS_3het_s2r_rev": bench_gpu([(m0, 6), (m1, 6), (m2, 4)], device, "rev"),
        "ENS_3het_s2r_d4_4": bench_gpu([(m0, 6), (m1, 6), (m2, 4)], device, "d4_4"),
    }
    for k, v in gpu.items():
        if k != "device":
            print(f"  {k:20s}: {v['ms']:6.2f} ms  ({v['fps']:5.1f} FPS)")

    out = {"torchscript": {"M0_6f_C48": ts_m0, "M1_6f_C32": ts_m1}, "gpu_bf16_b1": gpu}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
