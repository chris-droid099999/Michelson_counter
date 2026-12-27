# 迈克尔逊干涉实时计数 | Michelson Interferometer Real-Time Counter

[中文](#中文说明) · [English](#english)

---

## 中文说明

面向大学物理实验现场的**纯前端实时迈克尔逊干涉环计数网页**。打开网页、开启摄像头或导入视频即可在浏览器本地实时数环，**无需后台服务器，画面不上传**。

### 核心特性
- **浏览器本地实时推理**：内置精简 ONNX 模型与 WebAssembly 运行时，零外链依赖，断网后可通过 PWA 缓存离线使用。
- **双档模型一键切换**：
  - **极速实时（默认）**：`FringeFlow-Nano`（`1.59 MB`，4 帧输入，29 段手机实录金标 `MAE = 1.763`、`r = 0.9908`、方向 `100%`）。
  - **高精度模式**：`M1-Pro`（`18.04 MB`，6 帧输入，`192×192`，适合桌面端复核高精度数据）。
- **四路自动光线识别**：自动区分绿光、红光、黄光及暗室 / 开灯亮室网格观察屏，无需手动调参。
- **完整实验闭环**：支持「已知波长算位移 ↔ 已知位移测波长」、拖动/缩放取景框与「自动套准」、模糊/过曝自动暂停、每满 10 环提示音、记入实验表并导出 CSV。

### 快速使用
1. **在线使用（GitHub Pages / HTTPS）**：打开部署后的网页链接，点击 **「打开摄像头」** 对准干涉圆环即可开始实时计数；没有摄像头时可点击 **「绿光实时演示」** 或 **「亮室网格演示」** 直接体验，也可点击 **「导入本地视频」** 分析本地 `.mp4/.mov/.webm` 文件。
2. **本地运行**：若使用完整本地目录 `realtime_web/`，双击 `启动实时网页版.bat` 或运行 `python local_server.py --port 8788 --open-browser`，然后访问 `http://127.0.0.1:8788/`。

### 性能参考
| 档位 | 模型体积 | RTX 4060 GPU | 纯 CPU (4 线程) | 29 段实录 MAE | 方向准确率 |
|---|---:|---:|---:|---:|---:|
| **极速实时 (`FringeFlow-Nano`)** | `1.59 MB` | `180.9 FPS` | `163.8 FPS` | `1.763` | `100.0%` |
| **高精度 (`M1-Pro`)** | `18.04 MB` | `126.4 FPS` | `21.7 FPS` | `1.866` | `100.0%` |

---

## English

A **pure-frontend, real-time Michelson interferometer fringe counter** designed for college physics labs. Open the web page, enable your camera (or load a video), and count moving interference rings locally in the browser—**no backend server required, and video never leaves your device**.

### Key Features
- **100% Local In-Browser Inference**: Powered by self-hosted ONNX Runtime Web (WASM SIMD) with zero external CDN dependencies and PWA offline caching.
- **Dual-Tier Models**:
  - **Fast Real-Time (Default)**: `FringeFlow-Nano` (`1.59 MB`, 4-frame input, 29-clip real-phone benchmark `MAE = 1.763`, `r = 0.9908`, `100%` direction accuracy).
  - **High-Precision Mode**: `M1-Pro` (`18.04 MB`, 6-frame input, `192×192`, ideal for desktop verification).
- **Automatic 4-Route Scene Adaptation**: Detects laser color (green / red / yellow / mono) and lighting (dark room vs. bright-room grid screen) automatically without manual tuning.
- **Complete Lab Workflow**: Displacement ↔ wavelength modes, draggable targeting box with auto-snap, blur/overexposure auto-pause, optional 10-ring audio chime, multi-trial table, and CSV export.

### Quick Start
1. **Online (GitHub Pages / HTTPS)**: Open the deployed HTTPS URL and click **打开摄像头** (Open Camera) to start counting live. You can also try the built-in real demos (**绿光实时演示** / **亮室网格演示**) or import a local `.mp4/.mov/.webm` video.
2. **Local Preview**: From the full `realtime_web/` directory, run `python local_server.py --port 8788 --open-browser` (or double-click `启动实时网页版.bat`) and visit `http://127.0.0.1:8788/`.

### Benchmark Summary
| Tier | Model Size | RTX 4060 GPU | CPU (4 threads) | 29-Clip Real MAE | Direction Acc. |
|---|---:|---:|---:|---:|---:|
| **Fast (`FringeFlow-Nano`)** | `1.59 MB` | `180.9 FPS` | `163.8 FPS` | `1.763` | `100.0%` |
| **Pro (`M1-Pro`)** | `18.04 MB` | `126.4 FPS` | `21.7 FPS` | `1.866` | `100.0%` |
