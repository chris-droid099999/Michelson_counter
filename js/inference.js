/**
 * ONNX Runtime Web dual-tier inference manager (WebGPU preferred, WASM SIMD fallback).
 * Zero-allocation typed-array Ring Buffer for continuous streaming inference.
 */
(function (global) {
  "use strict";

  const MODEL_SPECS = {
    nano: {
      id: "nano",
      label: "极速模式",
      url: "models/fringe_flow_nano.onnx",
      inFrames: 4,
      imgSize: 128,
      approxMb: "1.6 MB",
    },
    pro: {
      id: "pro",
      label: "高精度模式",
      url: "models/fringe_flow_m1_pro.onnx",
      inFrames: 6,
      imgSize: 192,
      approxMb: "18.2 MB",
    },
  };

  class FringeEngine {
    constructor() {
      this.ort = global.ort;
      this.sessions = {};
      this.activeId = "nano";
      this.backend = "wasm";
      this.ringBuf = [];
      this.ringPtr = 0;
      this.ringFilled = 0;
      this.inputData = null;
      this.ready = false;
      this.loading = false;
    }

    get spec() {
      return MODEL_SPECS[this.activeId];
    }

    _configureOrt() {
      const ort = this.ort;
      if (!ort) throw new Error("未加载本地推理引擎（onnxruntime-web）");
      const base = new URL("vendor/ort/", global.location.href).href;
      ort.env.wasm.wasmPaths = {
        mjs: base + "ort-wasm-simd-threaded.mjs",
        wasm: base + "ort-wasm-simd-threaded.wasm",
      };
      // Single-threaded WASM SIMD avoids pthread/SharedArrayBuffer incompatibilities across hosts
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;
    }

    _allocateBuffers(spec) {
      const plane = spec.imgSize * spec.imgSize;
      this.ringBuf = [];
      for (let i = 0; i < spec.inFrames; i++) {
        this.ringBuf.push(new Float32Array(plane));
      }
      this.ringPtr = 0;
      this.ringFilled = 0;
      this.inputData = new Float32Array(spec.inFrames * plane);
    }

    resetBuffer() {
      this.ringPtr = 0;
      this.ringFilled = 0;
    }

    async load(tierId = "nano", onStatus = () => {}) {
      const spec = MODEL_SPECS[tierId];
      if (!spec) throw new Error(`未知模型档位：${tierId}`);
      this.loading = true;
      this.ready = false;
      try {
        this._configureOrt();
        if (!this.sessions[tierId]) {
          onStatus(`正在加载${spec.label}（${spec.approxMb}）...`);
          const sess = await this.ort.InferenceSession.create(spec.url, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all",
          });
          this.sessions[tierId] = { sess, backend: "wasm" };
        }

        const entry = this.sessions[tierId];
        this.activeId = tierId;
        this.backend = entry.backend;
        this._allocateBuffers(spec);

        // Warm-up 1 pass to compile WebGPU shaders / allocate WASM arenas
        onStatus("正在预热计算核心...");
        const t = new this.ort.Tensor("float32", this.inputData, [1, spec.inFrames, spec.imgSize, spec.imgSize]);
        await entry.sess.run({ frames: t });

        this.ready = true;
        return { tierId, backend: this.backend, spec };
      } finally {
        this.loading = false;
      }
    }

    /**
     * Push one normalized Float32Array frame [imgSize * imgSize] into ring buffer.
     * Returns { dphiRings, qProb, inferMs } once buffer is full, or null while warming up.
     */
    async pushAndInfer(normFrame) {
      if (!this.ready) return null;
      const spec = this.spec;
      const plane = spec.imgSize * spec.imgSize;

      this.ringBuf[this.ringPtr].set(normFrame);
      this.ringPtr = (this.ringPtr + 1) % spec.inFrames;
      if (this.ringFilled < spec.inFrames) {
        this.ringFilled++;
        if (this.ringFilled < spec.inFrames) return null;
      }

      // Copy ring buffer in chronological order into flat [1, T, H, W] input tensor
      for (let i = 0; i < spec.inFrames; i++) {
        const idx = (this.ringPtr + i) % spec.inFrames;
        this.inputData.set(this.ringBuf[idx], i * plane);
      }

      const t0 = performance.now();
      const inputTensor = new this.ort.Tensor("float32", this.inputData, [1, spec.inFrames, spec.imgSize, spec.imgSize]);
      const out = await this.sessions[this.activeId].sess.run({ frames: inputTensor });
      const inferMs = performance.now() - t0;

      const vec = out.dphi_vec.data; // [sin, cos]
      const qLogit = out.q_logit.data[0];
      const dphiRad = Math.atan2(vec[0], vec[1]);
      const dphiRings = dphiRad / (2.0 * Math.PI);
      const qProb = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, qLogit))));

      return { dphiRings, qProb, inferMs };
    }
  }

  global.MichelsonEngine = {
    MODEL_SPECS,
    FringeEngine,
  };
})(typeof window !== "undefined" ? window : globalThis);
