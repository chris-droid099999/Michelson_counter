/**
 * High-speed typed-array ROI extraction, 4-route automatic lighting/color/flatfield
 * router, and histogram-based [2%, 98%] normalization matching Python preprocess.py.
 *
 * Zero external dependencies. Reusable in both browser and Node.js parity tests.
 */
(function (global) {
  "use strict";

  const BINS = 256;

  /**
   * Fast O(N) histogram percentile for a float32 array in [lo, hi].
   */
  function histPercentile(arr, lo, hi, pLow, pHigh) {
    const n = arr.length;
    const hist = new Uint32Array(BINS);
    const invSpan = (BINS - 1) / Math.max(1e-6, hi - lo);
    for (let i = 0; i < n; i++) {
      let b = ((arr[i] - lo) * invSpan) | 0;
      if (b < 0) b = 0;
      else if (b >= BINS) b = BINS - 1;
      hist[b]++;
    }
    const tLow = n * pLow;
    const tHigh = n * pHigh;
    let cum = 0;
    let bLow = 0;
    let bHigh = BINS - 1;
    let foundLow = false;
    for (let b = 0; b < BINS; b++) {
      cum += hist[b];
      if (!foundLow && cum >= tLow) {
        bLow = b;
        foundLow = true;
      }
      if (cum >= tHigh) {
        bHigh = b;
        break;
      }
    }
    const scale = (hi - lo) / (BINS - 1);
    return [lo + bLow * scale, lo + bHigh * scale];
  }

  /**
   * Separable box-blur approximation (2 passes) at 4x downsampled grid for fast
   * low-frequency illumination estimation matching GaussianBlur(sigma=24 at 192px).
   */
  function estimateBgLowFreq(src, size, sigmaAt192 = 24.0) {
    const ds = Math.max(16, size >> 2); // 192->48, 128->32
    const small = new Float32Array(ds * ds);
    const tmp = new Float32Array(ds * ds);
    const step = size / ds;

    // Area downsample
    for (let y = 0; y < ds; y++) {
      const y0 = (y * step) | 0;
      const y1 = Math.min(size, ((y + 1) * step) | 0);
      for (let x = 0; x < ds; x++) {
        const x0 = (x * step) | 0;
        const x1 = Math.min(size, ((x + 1) * step) | 0);
        let sum = 0;
        let cnt = 0;
        for (let yy = y0; yy < y1; yy++) {
          const row = yy * size;
          for (let xx = x0; xx < x1; xx++) {
            sum += src[row + xx];
            cnt++;
          }
        }
        small[y * ds + x] = cnt > 0 ? sum / cnt : 0;
      }
    }

    // Separable radius matched to Gaussian sigma (2 box passes)
    const sigDs = Math.max(1.5, (sigmaAt192 * (size / 192.0)) / 4.0);
    const rad = Math.max(1, Math.round(sigDs * 0.9));

    for (let pass = 0; pass < 2; pass++) {
      // Horizontal
      for (let y = 0; y < ds; y++) {
        const row = y * ds;
        for (let x = 0; x < ds; x++) {
          let sum = 0;
          let cnt = 0;
          const x0 = Math.max(0, x - rad);
          const x1 = Math.min(ds - 1, x + rad);
          for (let xx = x0; xx <= x1; xx++) {
            sum += small[row + xx];
            cnt++;
          }
          tmp[row + x] = sum / cnt;
        }
      }
      // Vertical
      for (let y = 0; y < ds; y++) {
        const y0 = Math.max(0, y - rad);
        const y1 = Math.min(ds - 1, y + rad);
        for (let x = 0; x < ds; x++) {
          let sum = 0;
          let cnt = 0;
          for (let yy = y0; yy <= y1; yy++) {
            sum += tmp[yy * ds + x];
            cnt++;
          }
          small[y * ds + x] = sum / cnt;
        }
      }
    }

    // Bilinear upsample back to size x size
    const bg = new Float32Array(size * size);
    const ratio = (ds - 1) / Math.max(1, size - 1);
    for (let y = 0; y < size; y++) {
      const fy = y * ratio;
      const y0 = fy | 0;
      const y1 = Math.min(ds - 1, y0 + 1);
      const wy = fy - y0;
      const r0 = y0 * ds;
      const r1 = y1 * ds;
      const outRow = y * size;
      for (let x = 0; x < size; x++) {
        const fx = x * ratio;
        const x0 = fx | 0;
        const x1 = Math.min(ds - 1, x0 + 1);
        const wx = fx - x0;
        const v0 = small[r0 + x0] * (1 - wx) + small[r0 + x1] * wx;
        const v1 = small[r1 + x0] * (1 - wx) + small[r1 + x1] * wx;
        bg[outRow + x] = v0 * (1 - wy) + v1 * wy;
      }
    }
    return bg;
  }

  /**
   * Mathematically matched equivalent of Python normalize_roi_np.
   * Writes float32 [0, 1] into `out` buffer (length = size*size).
   */
  function normalizeRoi(src, size, out, opts) {
    const bgBlend = (opts && opts.bgBlend !== undefined) ? opts.bgBlend : 0.35;
    const minContrast = (opts && opts.minContrast !== undefined) ? opts.minContrast : 3.0;
    const n = size * size;

    const [p2, p98] = histPercentile(src, 0, 255, 0.02, 0.98);
    if (p98 - p2 < minContrast) {
      out.fill(0);
      return { rawSpan: p98 - p2, isFlat: true };
    }

    const bg = estimateBgLowFreq(src, size, 24.0);
    const hp = new Float32Array(n);
    let hpMin = Infinity;
    let hpMax = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = src[i] - bgBlend * bg[i];
      hp[i] = v;
      if (v < hpMin) hpMin = v;
      if (v > hpMax) hpMax = v;
    }

    const [q2, q98] = histPercentile(hp, hpMin, hpMax, 0.02, 0.98);
    const span = q98 - q2;
    if (span < 1e-4) {
      out.fill(0);
      return { rawSpan: p98 - p2, isFlat: true };
    }
    const invSpan = 1.0 / span;
    for (let i = 0; i < n; i++) {
      let v = (hp[i] - q2) * invSpan;
      if (v < 0) v = 0;
      else if (v > 1) v = 1;
      out[i] = v;
    }
    return { rawSpan: p98 - p2, isFlat: false };
  }

  /**
   * Extract single-channel intensity from RGBA ImageData into Float32Array [0, 255].
   * Also returns true white-out / max-channel saturation fraction.
   */
  function extractChannelFromRGBA(rgba, out, mode) {
    const n = out.length;
    let whiteClip = 0;
    let maxClip = 0;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
      const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
      if (mn >= 235) whiteClip++;
      if (mx >= 248) maxClip++;

      let v;
      if (mode === "green") {
        v = g - 0.5 * (r + b);
        if (v < 0) v = 0;
      } else if (mode === "red") {
        v = r - 0.5 * (g + b);
        if (v < 0) v = 0;
      } else if (mode === "yellow") {
        v = 0.5 * (r + g) - b;
        if (v < 0) v = 0;
      } else {
        v = 0.299 * r + 0.587 * g + 0.114 * b;
      }
      out[i] = v;
    }
    return {
      whiteClipFrac: whiteClip / n,
      maxClipFrac: maxClip / n,
    };
  }

  /**
   * Automatic 4-route scene classifier (mirrors dist/app/preprocess.py detect_scene_route).
   */
  class SceneRouter {
    constructor(size) {
      this.size = size;
      this.samplesGray = [];
      this.samplesCh = [];
      this.gPeaks = [];
      this.rPeaks = [];
      this.yPeaks = [];
      this.brtNeuList = [];
      this.wSatList = [];
      this.routeInfo = {
        route: "green_excess",
        label: "自动识别中",
        laser: "green",
        inferCh: "green",
        isGrayGate: false,
        useFlatfield: false,
        gMed: null,
        env: null,
        bgMed: 0,
        brtNeu: 0,
      };
      this.locked = false;
      this.override = "auto"; // "auto" | "green" | "red" | "gray"
    }

    reset(size, override) {
      this.size = size || this.size;
      this.override = override || this.override || "auto";
      this.samplesGray = [];
      this.samplesCh = [];
      this.gPeaks = [];
      this.rPeaks = [];
      this.yPeaks = [];
      this.brtNeuList = [];
      this.wSatList = [];
      this.locked = false;
      this.routeInfo.label = "自动识别中";
    }

    feedSample(rgba, maxSamples = 18) {
      if (this.samplesGray.length >= maxSamples) return;
      const n = this.size * this.size;
      const gray = new Float32Array(n);
      const rEx = new Float32Array(n);
      const gEx = new Float32Array(n);
      const yEx = new Float32Array(n);
      let brtNeu = 0;
      let wSat = 0;
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const gr = 0.299 * r + 0.587 * g + 0.114 * b;
        gray[i] = gr;
        const ge = g - 0.5 * (r + b);
        const re = r - 0.5 * (g + b);
        const ye = 0.5 * (r + g) - b;
        gEx[i] = ge > 0 ? ge : 0;
        rEx[i] = re > 0 ? re : 0;
        yEx[i] = ye > 0 ? ye : 0;
        const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
        const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        if (gr >= 110 && mx - mn <= 45) brtNeu++;
        if (mn >= 235) wSat++;
      }
      this.samplesGray.push(gray);
      this.samplesCh.push({ rEx, yEx });
      this.gPeaks.push(histPercentile(gEx, 0, 255, 0.5, 0.995)[1]);
      this.rPeaks.push(histPercentile(rEx, 0, 255, 0.5, 0.995)[1]);
      this.yPeaks.push(histPercentile(yEx, 0, 255, 0.5, 0.995)[1]);
      this.brtNeuList.push(brtNeu / n);
      this.wSatList.push(wSat / n);
    }

    finalize() {
      const k = this.samplesGray.length;
      if (k === 0) return this.routeInfo;
      const med = (a) => {
        const s = Array.from(a).sort((x, y) => x - y);
        return s[s.length >> 1];
      };
      const gMed = med(this.gPeaks);
      const rMed = med(this.rPeaks);
      const yMed = med(this.yPeaks);
      const brtNeu = med(this.brtNeuList);
      const wSat = med(this.wSatList);

      let laser = "mono";
      if (this.override === "green" || (this.override === "auto" && gMed > Math.max(12, rMed * 1.15))) {
        laser = "green";
      } else if (this.override === "gray") {
        laser = "mono";
      } else if (this.override === "auto" && yMed > Math.max(20, rMed * 1.05) && gMed > 20) {
        laser = "yellow";
      } else if (this.override === "red" || (this.override === "auto" && rMed >= 15)) {
        laser = "red";
      }

      const n = this.size * this.size;
      const gImg = new Float32Array(n);
      const cImg = new Float32Array(n);
      const colG = new Float32Array(k);
      const colC = new Float32Array(k);
      let bgSum = 0;

      for (let i = 0; i < n; i++) {
        for (let t = 0; t < k; t++) {
          colG[t] = this.samplesGray[t][i];
          if (laser === "red") colC[t] = this.samplesCh[t].rEx[i];
          else if (laser === "yellow") colC[t] = this.samplesCh[t].yEx[i];
          else colC[t] = colG[t];
        }
        colG.sort();
        colC.sort();
        gImg[i] = colG[k >> 1];
        cImg[i] = colC[k >> 1];
        bgSum += gImg[i];
      }
      const bgMed = bgSum / n;
      const isBright = bgMed >= 125 && brtNeu >= 0.25 && wSat < 0.08;

      // Soft spot envelope
      let env = null;
      let spotOsc = 0;
      if (laser === "red" || laser === "yellow") {
        const blurred = estimateBgLowFreq(cImg, this.size, 36.0);
        const p95 = Math.max(10, histPercentile(blurred, 0, 255, 0.5, 0.95)[1]);
        env = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          let v = blurred[i] / p95;
          if (v < 0) v = 0;
          else if (v > 1) v = 1;
          env[i] = v;
        }
        // Compute temporal oscillation inside spot
        const oscs = [];
        const loIdx = Math.max(0, Math.floor(k * 0.1));
        const hiIdx = Math.min(k - 1, Math.floor(k * 0.9));
        for (let i = 0; i < n; i += 4) {
          if (env[i] <= 0.3) continue;
          for (let t = 0; t < k; t++) {
            colC[t] = laser === "red" ? this.samplesCh[t].rEx[i] : this.samplesCh[t].yEx[i];
          }
          colC.sort();
          oscs.push(colC[hiIdx] - colC[loIdx]);
        }
        if (oscs.length > 0) {
          oscs.sort((a, b) => a - b);
          spotOsc = oscs[oscs.length >> 1];
        }
      }

      if (laser === "green") {
        this.routeInfo = {
          route: "green_excess",
          label: "绿光标准通道",
          laser,
          inferCh: "green",
          isGrayGate: false,
          useFlatfield: false,
          gMed: null,
          env: null,
          bgMed,
          brtNeu,
          spotOsc,
        };
      } else if (this.override !== "gray" && isBright && spotOsc >= 14 && env !== null) {
        this.routeInfo = {
          route: "bright_room_flatfield",
          label: "开灯去网格校平",
          laser,
          inferCh: "gray",
          isGrayGate: true,
          useFlatfield: true,
          gMed: gImg,
          env,
          bgMed,
          brtNeu,
          spotOsc,
        };
      } else if ((laser === "red" || laser === "yellow") && this.override !== "gray" && isBright) {
        this.routeInfo = {
          route: "bright_room_chroma",
          label: "开灯滤网格模式",
          laser,
          inferCh: laser === "red" ? "red" : "yellow",
          isGrayGate: true,
          useFlatfield: false,
          gMed: null,
          env: null,
          bgMed,
          brtNeu,
          spotOsc,
        };
      } else {
        this.routeInfo = {
          route: "dark_room_gray",
          label: laser === "yellow" ? "黄光防过曝模式" : "红光防过曝模式",
          laser,
          inferCh: "gray",
          isGrayGate: true,
          useFlatfield: false,
          gMed: null,
          env: null,
          bgMed,
          brtNeu,
          spotOsc,
        };
      }
      this.locked = true;
      // Release raw sample buffers immediately
      this.samplesGray = [];
      this.samplesCh = [];
      return this.routeInfo;
    }

    /**
     * Preprocess one cropped RGBA frame into normalized float32 [0,1] ROI buffer.
     */
    processFrame(rgba, workBuf, outNorm) {
      const sat = extractChannelFromRGBA(rgba, workBuf, this.routeInfo.inferCh);
      const n = this.size * this.size;
      let normInfo;
      if (this.routeInfo.useFlatfield && this.routeInfo.gMed && this.routeInfo.env) {
        const gm = this.routeInfo.gMed;
        const ev = this.routeInfo.env;
        for (let i = 0; i < n; i++) {
          const denom = gm[i] > 20 ? gm[i] : 20;
          let gff = (workBuf[i] / denom - 0.75) * 2.0; // maps [0.75, 1.25] -> [0, 1]
          if (gff < 0) gff = 0;
          else if (gff > 1) gff = 1;
          workBuf[i] = gff * ev[i] * 255.0;
        }
        normInfo = normalizeRoi(workBuf, this.size, outNorm, { minContrast: 1.5 });
      } else {
        normInfo = normalizeRoi(workBuf, this.size, outNorm, { minContrast: 3.0 });
      }
      const clipFrac = this.routeInfo.isGrayGate ? sat.whiteClipFrac : sat.maxClipFrac;
      return {
        clipFrac,
        rawSpan: normInfo.rawSpan,
        isFlat: normInfo.isFlat,
      };
    }
  }

  /**
   * Auto-locate active moving interference ring center inside a sequence of downsampled RGBA frames.
   * Returns normalized box { cx, cy, half } in [0, 1].
   */
  function autoLocateRingBox(framesRgba, w, h) {
    const k = framesRgba.length;
    if (k < 2) return { cx: 0.5, cy: 0.5, half: 0.28 };
    const n = w * h;
    const tdiff = new Float32Array(n);
    const lsum = new Float32Array(n);
    let prev = null;
    for (let t = 0; t < k; t++) {
      const rgba = framesRgba[t];
      const gr = new Float32Array(n);
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        gr[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        const rEx = r - 0.5 * (g + b);
        const gEx = g - 0.5 * (r + b);
        const yEx = 0.5 * (r + g) - b;
        lsum[i] += Math.max(0, rEx, gEx, yEx);
      }
      if (prev) {
        for (let i = 0; i < n; i++) tdiff[i] += Math.abs(gr[i] - prev[i]);
      }
      prev = gr;
    }

    const lMax = Math.max(10, histPercentile(lsum, 0, k * 255, 0.5, 0.995)[1]);
    const score = new Float32Array(n);
    let sMax = 0;
    for (let i = 0; i < n; i++) {
      const lw = Math.min(1, Math.max(0, (lsum[i] - k * 8) / (lMax * 0.6)));
      const sc = lw * (tdiff[i] / (k - 1));
      score[i] = sc;
      if (sc > sMax) sMax = sc;
    }
    if (sMax < 0.5) return { cx: 0.5, cy: 0.5, half: 0.28 };

    const thr = sMax * 0.35;
    let wx = 0, wy = 0, wsum = 0;
    let xMin = w, xMax = 0, yMin = h, yMax = 0;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const v = score[row + x];
        if (v >= thr) {
          wx += x * v;
          wy += y * v;
          wsum += v;
          if (x < xMin) xMin = x;
          if (x > xMax) xMax = x;
          if (y < yMin) yMin = y;
          if (y > yMax) yMax = y;
        }
      }
    }
    if (wsum <= 0) return { cx: 0.5, cy: 0.5, half: 0.28 };
    const cx = (wx / wsum) / w;
    const cy = (wy / wsum) / h;
    const span = Math.max((xMax - xMin + 1) / Math.min(w, h), (yMax - yMin + 1) / Math.min(w, h));
    const half = Math.min(0.45, Math.max(0.14, span * 0.65));
    return { cx, cy, half };
  }

  global.MichelsonPreprocess = {
    histPercentile,
    estimateBgLowFreq,
    normalizeRoi,
    extractChannelFromRGBA,
    SceneRouter,
    autoLocateRingBox,
  };
})(typeof window !== "undefined" ? window : globalThis);
