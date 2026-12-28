#!/usr/bin/env python3
"""
Export final FringeFlowNet checkpoint to ONNX, verify numerical parity,
and benchmark RTX 4060 FP16 PyTorch FPS (plus optional ONNX Runtime CPU FPS).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_fringe_flow import FringeFlowNet


class ONNXWrapper(nn.Module):
    def __init__(self, core: FringeFlowNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        out = self.core(x)
        return out["vec"], out["q_logit"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-onnx", required=True)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ck.get("args", {})
    in_f = int(ck_args.get("in_frames", 4))
    core = FringeFlowNet(
        in_frames=in_f,
        base_ch=int(ck_args.get("base_ch", 32)),
        head_mode=str(ck_args.get("head_mode", "direct")),
        use_aux_quad=(not bool(ck_args.get("no_aux_quad", False))),
    ).to(device)
    core.load_state_dict(ck.get("ema", ck["model"]))
    core.eval()

    # 1. Benchmark PyTorch RTX 4060 FP16 inference (batch=1 streaming)
    x_gpu = torch.randn(1, in_f, 192, 192, device=device)
    with torch.no_grad():
        for _ in range(20):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                _ = core(x_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                _ = core(x_gpu)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / iters
    gpu_fps = 1000.0 / gpu_ms

    # 2. Export ONNX on CPU FP32
    os.makedirs(os.path.dirname(os.path.abspath(args.out_onnx)), exist_ok=True)
    wrap_cpu = ONNXWrapper(core.cpu()).eval()
    dummy = torch.randn(1, in_f, 192, 192)
    with torch.no_grad():
        pt_vec, pt_q = wrap_cpu(dummy)

    torch.onnx.export(
        wrap_cpu, dummy, args.out_onnx,
        input_names=["frames"], output_names=["dphi_vec", "q_logit"],
        dynamic_axes={"frames": {0: "batch"}, "dphi_vec": {0: "batch"}, "q_logit": {0: "batch"}},
        opset_version=17,
    )
    onnx_mb = os.path.getsize(args.out_onnx) / (1024 * 1024)

    # 3. Optional ORT numerical parity & CPU latency
    ort_diff = None
    cpu_fps = None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.out_onnx, providers=["CPUExecutionProvider"])
        o_vec, o_q = sess.run(None, {"frames": dummy.numpy()})
        ort_diff = float(max(np.abs(o_vec - pt_vec.numpy()).max(), np.abs(o_q - pt_q.numpy()).max()))
        for _ in range(5):
            sess.run(None, {"frames": dummy.numpy()})
        t0 = time.perf_counter()
        for _ in range(30):
            sess.run(None, {"frames": dummy.numpy()})
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 30
        cpu_fps = 1000.0 / cpu_ms
    except Exception as e:
        print(f"  [WARN] onnxruntime check skipped: {e}")

    report = {
        "ckpt": args.ckpt,
        "onnx_path": args.out_onnx,
        "onnx_size_mb": round(onnx_mb, 2),
        "n_params": int(sum(p.numel() for p in core.parameters())),
        "rtx4060_fp16_b1_ms": round(gpu_ms, 2),
        "rtx4060_fp16_b1_fps": round(gpu_fps, 1),
        "onnx_cpu_b1_fps": round(cpu_fps, 1) if cpu_fps is not None else None,
        "onnx_max_abs_diff": round(ort_diff, 6) if ort_diff is not None else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
