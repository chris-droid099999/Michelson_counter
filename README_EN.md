# Michelson Interferometer Real-Time Counter

[简体中文](README.md) | **English**

Live Demo: https://chris-droid099999.github.io/Michelson_counter/

A **pure-frontend, real-time Michelson interferometer fringe counter** designed for college physics labs. Open the web page, enable your camera (or load a video), and count moving interference rings locally in the browser—**no backend server required, and video never leaves your device**.

## Key Features
- **100% Local In-Browser Inference**: Powered by self-hosted ONNX Runtime Web (WASM SIMD) with zero external CDN dependencies and PWA offline caching.
- **Dual-Tier Models**:
  - **Fast Real-Time (Default)**: `FringeFlow-Nano` (`1.59 MB`, 4-frame input, 29-clip real-phone benchmark `MAE = 1.763`, `r = 0.9908`, `100%` direction accuracy).
  - **High-Precision Mode**: `M1-Pro` (`18.04 MB`, 6-frame input, `192×192`, ideal for desktop verification).
- **Automatic 4-Route Scene Adaptation**: Detects laser color (green / red / yellow / mono) and lighting (dark room vs. bright-room grid screen) automatically without manual tuning.
- **Complete Lab Workflow**: Displacement ↔ wavelength modes, draggable targeting box with auto-snap, blur/overexposure auto-pause, optional 10-ring audio chime, multi-trial table, and CSV export.

## Quick Start
1. **Online**: Open https://chris-droid099999.github.io/Michelson_counter/ and click **打开摄像头** (Open Camera) to start counting live. You can also try the built-in real demos (**绿光实时演示** / **亮室网格演示**) or import a local `.mp4/.mov/.webm` video.
2. **Local Preview**: From the full `realtime_web/` directory, run `python local_server.py --port 8788 --open-browser` (or double-click `启动实时网页版.bat`) and visit `http://127.0.0.1:8788/`.

## Benchmark Summary
| Tier | Model Size | RTX 4060 GPU | CPU (4 threads) | 29-Clip Real MAE | Direction Acc. |
|---|---:|---:|---:|---:|---:|
| **Fast (`FringeFlow-Nano`)** | `1.59 MB` | `180.9 FPS` | `163.8 FPS` | `1.763` | `100.0%` |
| **Pro (`M1-Pro`)** | `18.04 MB` | `126.4 FPS` | `21.7 FPS` | `1.866` | `100.0%` |
