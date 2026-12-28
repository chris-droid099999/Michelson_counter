# Michelson Interferometer Fringe Counter (Deep Learning)

[简体中文](README.md) · [English](README_EN.md)

**Live Web App (GitHub Pages):** <https://chris-droid099999.github.io/Michelson_counter/>

An automated Michelson interferometer fringe-counting system for university physics labs, delivered as both a **browser-local real-time web app** and an **offline high-precision desktop workbench**. It handles tilted ellipses, static laser speckle, ghost reflections, auto-exposure jumps, red/yellow lamps, and bright-room millimeter-grid screens, while automatically freezing on blurred or overexposed frames instead of outputting false counts.

---

## Benchmark Summary

| Method / Tier | Size | 29-Clip Real MAE | Pearson `r` | Direction Acc. | Static Drift | Speed (GPU / CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Optical Flow | - | 16.85 rings | 0.796 | 91.7% | 0.06 rings | - |
| Center Intensity + Hilbert | - | 10.55 rings | 0.440 | 91.7% | 6.87 rings | - |
| **Desktop 3-Model (`SOTA v2`)** | ~78 MB | **1.48 rings** | **0.995** | **100%** | **0.09 rings** | 8.4 / ~2 FPS |
| **Web Pro (`M1-Pro`)** | 18.04 MB | 1.87 rings | 0.988 | 100% | 0.24 rings | 126.4 / 21.7 FPS |
| **Web Fast (`FringeFlow-Nano`)** | **1.59 MB** | **1.763 rings** | **0.991** | **100%** | 0.35 rings | **180.9 / 163.8 FPS** |

- **Zero-Retraining Adaptation**: Validated on 14 public red-laser (632.8 nm), yellow sodium-lamp (589.3 nm), and bright-room grid videos; bright coarse-grid 50-ring case recovered from `0%` valid frames to **`98.6%`** (`+51.26` rings).
- **Anomaly Rejection**: `0.00425` rings/frame MAE on `Sim-Val v4.3-Hard` with **`99.8%`** speckle-burial recall.

---

## Repository Structure

```text
Michelson_counter/
├── index.html, css/, js/, models/, vendor/   # Pure-frontend real-time web app (served at GitHub Pages root)
├── desktop/                                  # Offline high-precision desktop workbench
│   ├── 启动工作台.bat
│   ├── requirements.txt
│   ├── app/                                  # Self-contained inference & 4-route scene adaptation
│   ├── models/                               # Final M0 / M1 / M2 PyTorch checkpoints
│   └── web/                                  # Workbench UI + 6 built-in demo cases
├── src/                                      # Full Python source (physics simulator, training, distillation, eval)
└── results/                                  # Key benchmark summaries (CSV / JSON)
```

---

## Quick Start

### 1. Real-Time Web App (Recommended)
Open directly on mobile or desktop: <https://chris-droid099999.github.io/Michelson_counter/>

- Runs completely locally via `ONNX Runtime Web` — **no video frames are uploaded**.
- Supports live camera, local video import, draggable ROI with auto-snap, grid flat-field reset, 10-ring audio chime, and CSV export.

### 2. Offline High-Precision Desktop Workbench
```bash
cd desktop
pip install -r requirements.txt
# On Windows, double-click desktop/启动工作台.bat
```
- Without Python installed, you can open `desktop/web/index.html` directly to inspect the 6 built-in demo cases.

---

## Authors

Luzhe Ding, Ruihao Zhang, Wenzhao Liu (December 2026).
