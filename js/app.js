/**
 * Main controller for the real-time Michelson interferometer web counter.
 * Connects camera / local video / built-in demos -> ROI crop -> SceneRouter ->
 * ONNX Runtime Web engine -> FringeCounter -> UI + waveform + trial table.
 */
(function () {
  "use strict";

  const { SceneRouter, autoLocateRingBox } = window.MichelsonPreprocess;
  const { FringeEngine } = window.MichelsonEngine;
  const { FringeCounter, exportTrialsCsv } = window.MichelsonCounter;
  const audio = new window.LabAudio();

  const $ = (id) => document.getElementById(id);

  // DOM references
  const videoEl = $("videoEl");
  const mainCanvas = $("mainCanvas");
  const mainCtx = mainCanvas.getContext("2d", { willReadFrequently: false });
  const colorCropCanvas = $("colorCropCanvas");
  const colorCropCtx = colorCropCanvas.getContext("2d");
  const grayCropCanvas = $("grayCropCanvas");
  const grayCropCtx = grayCropCanvas.getContext("2d");
  const waveCanvas = $("waveCanvas");
  const waveCtx = waveCanvas.getContext("2d");

  // Offscreen inference extraction canvas (reused every frame)
  const workCanvas = document.createElement("canvas");
  const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });
  const snapCanvas = document.createElement("canvas");
  const snapCtx = snapCanvas.getContext("2d", { willReadFrequently: true });

  // Core instances
  const engine = new FringeEngine();
  const router = new SceneRouter(128);
  const counter = new FringeCounter(260);

  // State
  let sourceKind = "none"; // "none" | "camera" | "file" | "demo_green" | "demo_grid"
  let stream = null;
  let facingMode = "environment";
  let fileObjectUrl = null;
  let isCounting = false;
  let loopRunning = false;
  let inferBusy = false;
  let calcMode = "disp"; // "disp" | "wave"
  let trials = [];
  let box = { cx: 0.5, cy: 0.5, half: 0.28 }; // normalized against min(vw, vh)
  let dragging = false;
  let dragOffset = { dx: 0, dy: 0 };
  let sampleCooldown = 0;
  let workBuf = new Float32Array(128 * 128);
  let normBuf = new Float32Array(128 * 128);
  let grayImgData = null;

  function allocateWorkBuffers(sz) {
    workCanvas.width = sz;
    workCanvas.height = sz;
    workBuf = new Float32Array(sz * sz);
    normBuf = new Float32Array(sz * sz);
    grayImgData = grayCropCtx.createImageData(sz, sz);
    router.reset(sz, "auto");
    sampleCooldown = 0;
  }

  function setStatus(state, text) {
    $("statusStrip").dataset.state = state;
    $("previewColorWrap").dataset.state = state;
    $("previewGrayWrap").dataset.state = state;
    $("statusText").textContent = text;
  }

  function stopCurrentSource() {
    isCounting = false;
    loopRunning = false;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    videoEl.pause();
    videoEl.removeAttribute("src");
    videoEl.srcObject = null;
    if (fileObjectUrl) {
      URL.revokeObjectURL(fileObjectUrl);
      fileObjectUrl = null;
    }
  }

  function enableLiveControls(enabled) {
    $("btnToggleRun").disabled = !enabled;
    $("btnReset").disabled = !enabled;
    $("btnAutoSnap").disabled = !enabled;
    $("btnRecalib").disabled = !enabled;
    $("canvasEmpty").hidden = enabled;
  }

  function syncRunButton() {
    const btn = $("btnToggleRun");
    btn.textContent = isCounting ? "暂停计数" : "开始计数";
    btn.classList.toggle("is-accent", !isCounting);
  }

  function getCropRect(vw, vh) {
    const side = Math.round(box.half * 2 * Math.min(vw, vh));
    const clampedSide = Math.max(48, Math.min(Math.min(vw, vh), side));
    const x = Math.round(Math.max(0, Math.min(vw - clampedSide, box.cx * vw - clampedSide / 2)));
    const y = Math.round(Math.max(0, Math.min(vh - clampedSide, box.cy * vh - clampedSide / 2)));
    return { x, y, size: clampedSide };
  }

  function drawMainFrame(vw, vh, rect) {
    const cw = mainCanvas.width;
    const ch = mainCanvas.height;
    mainCtx.fillStyle = "#0a0b0a";
    mainCtx.fillRect(0, 0, cw, ch);

    const sc = Math.min(cw / vw, ch / vh);
    const dw = vw * sc;
    const dh = vh * sc;
    const ox = (cw - dw) / 2;
    const oy = (ch - dh) / 2;
    mainCtx.drawImage(videoEl, ox, oy, dw, dh);

    // Targeting square overlay
    const bx = ox + rect.x * sc;
    const by = oy + rect.y * sc;
    const bs = rect.size * sc;
    const strokeCol = counter.status === "paused" ? "#ef4444" : (counter.status === "fast_warn" || counter.status === "low_snr" ? "#f59e0b" : "#22c55e");

    mainCtx.save();
    mainCtx.strokeStyle = strokeCol;
    mainCtx.lineWidth = 2.5;
    mainCtx.strokeRect(bx, by, bs, bs);

    // Subtle center crosshair inside targeting box
    const cx = bx + bs / 2;
    const cy = by + bs / 2;
    mainCtx.strokeStyle = "rgba(255,255,255,0.65)";
    mainCtx.lineWidth = 1.2;
    mainCtx.beginPath();
    mainCtx.moveTo(cx - 10, cy);
    mainCtx.lineTo(cx + 10, cy);
    mainCtx.moveTo(cx, cy - 10);
    mainCtx.lineTo(cx, cy + 10);
    mainCtx.stroke();
    mainCtx.restore();

    mainCanvas._drawRect = { ox, oy, dw, dh, vw, vh };
  }

  function drawGrayPreview(norm, sz) {
    const d = grayImgData.data;
    const n = sz * sz;
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const v = Math.max(0, Math.min(255, (norm[i] * 255) | 0));
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
    workCtx.putImageData(grayImgData, 0, 0);
    grayCropCtx.imageSmoothingEnabled = true;
    grayCropCtx.drawImage(workCanvas, 0, 0, sz, sz, 0, 0, grayCropCanvas.width, grayCropCanvas.height);
  }

  function drawWaveform() {
    const w = waveCanvas.width;
    const h = waveCanvas.height;
    waveCtx.clearRect(0, 0, w, h);
    waveCtx.fillStyle = "#faf9f5";
    waveCtx.fillRect(0, 0, w, h);

    // Baseline zero line
    const hist = counter.history;
    if (hist.length < 2) {
      waveCtx.strokeStyle = "#e4e1d8";
      waveCtx.beginPath();
      waveCtx.moveTo(0, h / 2);
      waveCtx.lineTo(w, h / 2);
      waveCtx.stroke();
      return;
    }

    let mn = 0;
    let mx = 0;
    for (let i = 0; i < hist.length; i++) {
      if (hist[i].cum < mn) mn = hist[i].cum;
      if (hist[i].cum > mx) mx = hist[i].cum;
    }
    const pad = Math.max(1.0, (mx - mn) * 0.14);
    mn -= pad;
    mx += pad;
    const span = Math.max(2.0, mx - mn);

    const toY = (v) => h - 10 - ((v - mn) / span) * (h - 20);
    const y0 = toY(0);
    waveCtx.strokeStyle = "#d6d3c9";
    waveCtx.setLineDash([4, 4]);
    waveCtx.beginPath();
    waveCtx.moveTo(0, y0);
    waveCtx.lineTo(w, y0);
    waveCtx.stroke();
    waveCtx.setLineDash([]);

    waveCtx.lineWidth = 2.4;
    for (let i = 1; i < hist.length; i++) {
      const x0 = ((i - 1) / (hist.length - 1)) * w;
      const x1 = (i / (hist.length - 1)) * w;
      waveCtx.strokeStyle = hist[i].ok ? "#15803d" : "#dc2626";
      waveCtx.beginPath();
      waveCtx.moveTo(x0, toY(hist[i - 1].cum));
      waveCtx.lineTo(x1, toY(hist[i].cum));
      waveCtx.stroke();
    }
  }

  function refreshReadouts() {
    const wl = parseFloat($("inputWave").value) || 532.0;
    const disp = parseFloat($("inputDisp").value) || 10.0;
    const s = counter.getSummary(calcMode, wl, disp);

    $("valRings").textContent = (s.rings >= 0 ? "+" : "") + s.rings.toFixed(2);
    if (calcMode === "disp") {
      $("outSecondName").textContent = "动镜移动距离";
      $("outSecondUnit").textContent = "μm";
      $("valSecond").textContent = (s.computedUm >= 0 ? "+" : "") + s.computedUm.toFixed(2);
    } else {
      $("outSecondName").textContent = "测得激光波长";
      $("outSecondUnit").textContent = "nm";
      $("valSecond").textContent = s.computedNm !== null ? s.computedNm.toFixed(1) : "--";
    }

    $("statDir").textContent = s.dir === "out" ? "向外冒出 ↑" : (s.dir === "in" ? "向内陷入 ↓" : "静止");
    $("statRate").textContent = Math.abs(s.ratePerSec).toFixed(1);
    $("statValid").textContent = `${Math.round(s.validRatio * 100)}%`;
    $("statFps").textContent = s.fps > 0.5 ? Math.round(s.fps) : "--";
  }

  async function processLoopTick() {
    if (!loopRunning) return;
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0 && !videoEl.paused && !videoEl.ended) {
      const vw = videoEl.videoWidth;
      const vh = videoEl.videoHeight;
      const rect = getCropRect(vw, vh);
      drawMainFrame(vw, vh, rect);

      const sz = engine.spec.imgSize;
      // Draw crisp color preview crop
      colorCropCtx.drawImage(videoEl, rect.x, rect.y, rect.size, rect.size, 0, 0, colorCropCanvas.width, colorCropCanvas.height);

      // Extract small square crop into workCanvas
      workCtx.drawImage(videoEl, rect.x, rect.y, rect.size, rect.size, 0, 0, sz, sz);
      const rgba = workCtx.getImageData(0, 0, sz, sz).data;

      if (!router.locked) {
        sampleCooldown++;
        if (sampleCooldown % 2 === 1) {
          router.feedSample(rgba, isCounting ? 14 : 18);
          $("routeLabel").textContent = `检测中 ${router.samplesGray.length}/14`;
        }
        if (router.samplesGray.length >= 14) {
          const ri = router.finalize();
          $("routeLabel").textContent = ri.label;
        }
      }

      const meta = router.processFrame(rgba, workBuf, normBuf);
      drawGrayPreview(normBuf, sz);

      if (isCounting && engine.ready && !inferBusy) {
        inferBusy = true;
        try {
          const res = await engine.pushAndInfer(normBuf);
          if (res) {
            const upd = counter.update(res, meta, performance.now(), {
              qThr: 0.50,
              clipThr: 0.085,
              milestone: audio.enabled ? 10 : 0,
            });
            setStatus(counter.status, counter.statusText);
            if (upd.crossed > 0) {
              audio.milestone();
            }
            refreshReadouts();
            drawWaveform();
          }
        } catch (err) {
          console.error("[Infer]", err);
          setStatus("paused", "推理异常，请重试");
        } finally {
          inferBusy = false;
        }
      }
    } else if (videoEl.ended && isCounting) {
      isCounting = false;
      syncRunButton();
      setStatus("idle", "视频播放完毕");
      refreshReadouts();
    }

    if (loopRunning) {
      requestAnimationFrame(processLoopTick);
    }
  }

  function startLoop() {
    if (!loopRunning) {
      loopRunning = true;
      requestAnimationFrame(processLoopTick);
    }
  }

  function resetCounterAndRouter(relearnRoute = false) {
    counter.reset();
    engine.resetBuffer();
    if (relearnRoute) {
      router.reset(engine.spec.imgSize, "auto");
      sampleCooldown = 0;
      $("routeLabel").textContent = "自动检测";
    }
    refreshReadouts();
    drawWaveform();
  }

  async function initEngine(tierId = "nano") {
    try {
      setStatus("idle", "正在加载计算核心");
      const info = await engine.load(tierId, (msg) => {
        $("statusText").textContent = msg;
      });
      allocateWorkBuffers(info.spec.imgSize);
      const bkName = info.backend === "webgpu" ? "GPU加速" : "本地运行";
      $("engineTag").textContent = `${info.spec.label} · ${bkName}`;
      $("btnTierNano").classList.toggle("is-active", tierId === "nano");
      $("btnTierPro").classList.toggle("is-active", tierId === "pro");
      setStatus("idle", sourceKind === "none" ? "就绪，请选择画面来源" : "已切换档位，准备就绪");
    } catch (err) {
      console.error(err);
      setStatus("paused", "启动失败：" + (err.message || err));
    }
  }

  // --- Source Launchers ---
  async function openCamera() {
    stopCurrentSource();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("paused", "当前环境不支持摄像头（请使用 HTTPS 或 localhost）");
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, min: 20 },
        },
        audio: false,
      });
      videoEl.srcObject = stream;
      await videoEl.play();
      sourceKind = "camera";
      box = { cx: 0.5, cy: 0.5, half: 0.28 };
      $("boxSizeSlider").value = 28;
      $("btnSwitchCam").hidden = false;
      enableLiveControls(true);
      resetCounterAndRouter(true);
      setStatus("idle", "对准圆环后点击「开始计数」");
      syncRunButton();
      startLoop();
    } catch (err) {
      console.error(err);
      setStatus("paused", "无法打开摄像头，请检查权限或先试用左侧演示");
    }
  }

  async function openVideoUrl(url, kind, presetBox, autoWl, autoStart) {
    stopCurrentSource();
    $("btnSwitchCam").hidden = true;
    videoEl.src = url;
    videoEl.loop = false;
    try {
      await videoEl.play();
      sourceKind = kind;
      if (presetBox) {
        box = { ...presetBox };
        $("boxSizeSlider").value = Math.round(box.half * 100);
      } else {
        box = { cx: 0.5, cy: 0.5, half: 0.30 };
        $("boxSizeSlider").value = 30;
      }
      if (autoWl) {
        $("inputWave").value = autoWl.toFixed(1);
        document.querySelectorAll("[data-wl]").forEach((b) => {
          b.classList.toggle("is-active", Math.abs(parseFloat(b.dataset.wl) - autoWl) < 0.2);
        });
      }
      enableLiveControls(true);
      resetCounterAndRouter(true);
      isCounting = Boolean(autoStart);
      syncRunButton();
      setStatus(isCounting ? "counting" : "idle", isCounting ? "正在连续计数" : "准备就绪");
      startLoop();
    } catch (err) {
      console.error(err);
      setStatus("paused", "视频无法播放：" + (err.message || err));
    }
  }

  async function runAutoSnap() {
    if (videoEl.readyState < 2) return;
    const sw = 120;
    const sh = Math.round(sw * (videoEl.videoHeight / Math.max(1, videoEl.videoWidth)));
    snapCanvas.width = sw;
    snapCanvas.height = sh;
    const frames = [];
    setStatus("idle", "正在自动套准圆环...");
    for (let i = 0; i < 10; i++) {
      snapCtx.drawImage(videoEl, 0, 0, sw, sh);
      frames.push(new Uint8ClampedArray(snapCtx.getImageData(0, 0, sw, sh).data));
      await new Promise((r) => setTimeout(r, 45));
    }
    const found = autoLocateRingBox(frames, sw, sh);
    box = found;
    $("boxSizeSlider").value = Math.round(found.half * 100);
    router.reset(engine.spec.imgSize, "auto");
    sampleCooldown = 0;
    setStatus(isCounting ? "counting" : "idle", "已套准移动圆环");
  }

  function renderTrials() {
    const tbody = $("trialBody");
    $("btnExport").disabled = trials.length === 0;
    $("btnClearTrials").disabled = trials.length === 0;
    if (trials.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-row">暂无记录，计数后点击「记入实验表」保存一组读数</td></tr>';
      return;
    }
    tbody.innerHTML = trials
      .map((t, i) => {
        const res = t.mode === "disp"
          ? `${t.computedUm >= 0 ? "+" : ""}${t.computedUm.toFixed(2)} μm`
          : (t.computedNm !== null ? `${t.computedNm.toFixed(1)} nm` : "--");
        return `<tr>
          <td class="tabular">${i + 1}</td>
          <td class="tabular">${t.time}</td>
          <td>${t.mode === "disp" ? "测位移" : "测波长"}</td>
          <td class="tabular"><b>${t.rings >= 0 ? "+" : ""}${t.rings.toFixed(2)}</b> 环</td>
          <td class="tabular">${res}</td>
          <td class="tabular">${(t.validRatio * 100).toFixed(0)}%</td>
        </tr>`;
      })
      .join("");
  }

  // --- Wire UI Events ---
  $("btnCamera").addEventListener("click", openCamera);
  $("btnSwitchCam").addEventListener("click", () => {
    facingMode = facingMode === "environment" ? "user" : "environment";
    openCamera();
  });

  $("btnUpload").addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    fileObjectUrl = URL.createObjectURL(f);
    openVideoUrl(fileObjectUrl, "file", null, null, true);
    e.target.value = "";
  });

  $("btnDemoGreen").addEventListener("click", () => {
    openVideoUrl("demo/demo_green.mp4", "demo_green", { cx: 0.49, cy: 0.42, half: 0.34 }, 532.0, true);
  });
  $("btnDemoGrid").addEventListener("click", () => {
    openVideoUrl("demo/demo_bright_grid.mp4", "demo_grid", { cx: 0.625, cy: 0.68, half: 0.28 }, 632.8, true);
  });

  $("btnToggleRun").addEventListener("click", () => {
    if (sourceKind === "none") return;
    isCounting = !isCounting;
    if (isCounting && videoEl.ended) {
      videoEl.currentTime = 0;
      videoEl.play().catch(() => {});
      resetCounterAndRouter(false);
    }
    syncRunButton();
    setStatus(isCounting ? "counting" : "idle", isCounting ? "正在连续计数" : "已暂停");
  });

  $("btnReset").addEventListener("click", () => {
    resetCounterAndRouter(false);
    setStatus(isCounting ? "counting" : "idle", "已归零");
  });
  $("btnAutoSnap").addEventListener("click", runAutoSnap);
  $("btnRecalib").addEventListener("click", () => {
    router.reset(engine.spec.imgSize, "auto");
    sampleCooldown = 0;
    $("routeLabel").textContent = "重新校平中";
  });

  $("boxSizeSlider").addEventListener("input", (e) => {
    box.half = parseFloat(e.target.value) / 100;
  });

  $("tabDisp").addEventListener("click", () => {
    calcMode = "disp";
    $("tabDisp").classList.add("is-active");
    $("tabDisp").setAttribute("aria-selected", "true");
    $("tabWave").classList.remove("is-active");
    $("tabWave").setAttribute("aria-selected", "false");
    $("paramDisp").hidden = false;
    $("paramWave").hidden = true;
    refreshReadouts();
  });
  $("tabWave").addEventListener("click", () => {
    calcMode = "wave";
    $("tabWave").classList.add("is-active");
    $("tabWave").setAttribute("aria-selected", "true");
    $("tabDisp").classList.remove("is-active");
    $("tabDisp").setAttribute("aria-selected", "false");
    $("paramWave").hidden = false;
    $("paramDisp").hidden = true;
    refreshReadouts();
  });

  document.querySelectorAll("[data-wl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("inputWave").value = btn.dataset.wl;
      document.querySelectorAll("[data-wl]").forEach((b) => b.classList.toggle("is-active", b === btn));
      refreshReadouts();
    });
  });
  $("inputWave").addEventListener("input", refreshReadouts);
  $("inputDisp").addEventListener("input", refreshReadouts);

  $("btnTierNano").addEventListener("click", () => initEngine("nano"));
  $("btnTierPro").addEventListener("click", () => initEngine("pro"));

  $("btnAudio").addEventListener("click", () => {
    audio.enabled = !audio.enabled;
    $("btnAudio").classList.toggle("is-on", audio.enabled);
    $("btnAudio").textContent = audio.enabled ? "已开启" : "已关闭";
  });

  $("btnRecord").addEventListener("click", () => {
    const wl = parseFloat($("inputWave").value) || 532.0;
    const disp = parseFloat($("inputDisp").value) || 10.0;
    const s = counter.getSummary(calcMode, wl, disp);
    trials.push({
      time: new Date().toTimeString().slice(0, 8),
      mode: calcMode,
      rings: s.rings,
      wavelengthNm: calcMode === "disp" ? wl : null,
      inputDispUm: calcMode === "wave" ? disp : null,
      computedUm: s.computedUm,
      computedNm: s.computedNm,
      validRatio: s.validRatio,
    });
    renderTrials();
  });
  $("btnExport").addEventListener("click", () => exportTrialsCsv(trials));
  $("btnClearTrials").addEventListener("click", () => {
    trials = [];
    renderTrials();
  });

  // Drag targeting box on main canvas (pointer events work on mouse + touch!)
  function canvasPointerNorm(ev) {
    const d = mainCanvas._drawRect;
    if (!d) return null;
    const br = mainCanvas.getBoundingClientRect();
    const px = ((ev.clientX - br.left) / br.width) * mainCanvas.width;
    const py = ((ev.clientY - br.top) / br.height) * mainCanvas.height;
    return {
      nx: (px - d.ox) / d.dw,
      ny: (py - d.oy) / d.dh,
    };
  }
  mainCanvas.addEventListener("pointerdown", (ev) => {
    const p = canvasPointerNorm(ev);
    if (!p) return;
    dragging = true;
    dragOffset.dx = box.cx - p.nx;
    dragOffset.dy = box.cy - p.ny;
    mainCanvas.setPointerCapture(ev.pointerId);
  });
  mainCanvas.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    const p = canvasPointerNorm(ev);
    if (!p) return;
    box.cx = Math.max(0.08, Math.min(0.92, p.nx + dragOffset.dx));
    box.cy = Math.max(0.08, Math.min(0.92, p.ny + dragOffset.dy));
  });
  mainCanvas.addEventListener("pointerup", () => {
    dragging = false;
  });
  mainCanvas.addEventListener("pointercancel", () => {
    dragging = false;
  });

  // Register Service Worker for offline caching
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }

  // Boot work buffers immediately so preview canvases never hit null ImageData, then load Nano engine
  allocateWorkBuffers(128);
  initEngine("nano");
})();
