/**
 * Real-time phase integrator, quality/clipping/Nyquist guards,
 * lab measurement converter, and scrolling waveform state.
 */
(function (global) {
  "use strict";

  class FringeCounter {
    constructor(maxHistory = 240) {
      this.maxHistory = maxHistory;
      this.reset();
    }

    reset() {
      this.cumRings = 0.0;
      this.rawRings = 0.0;
      this.totalFrames = 0;
      this.validFrames = 0;
      this.pausedFrames = 0;
      this.lastDphi = 0.0;
      this.smoothRate = 0.0; // rings per second
      this.smoothFps = 0.0;
      this.lastTs = 0;
      this.status = "idle"; // "idle" | "counting" | "low_snr" | "paused" | "fast_warn"
      this.statusText = "等待开始";
      this.history = []; // [{ t, cum, ok }]
      this.lastMilestone = 0;
      this.prevPhysBad = false;
    }

    /**
     * Ingest one inference result and update state.
     * Returns { milestoneStep } if a chime threshold was crossed.
     */
    update(res, meta, nowMs, opts) {
      const qThr = (opts && opts.qThr !== undefined) ? opts.qThr : 0.50;
      const clipThr = (opts && opts.clipThr !== undefined) ? opts.clipThr : 0.085;
      const milestone = (opts && opts.milestone) ? opts.milestone : 10;

      const dtSec = this.lastTs > 0 ? Math.max(0.004, Math.min(0.5, (nowMs - this.lastTs) / 1000)) : 1 / 30;
      this.lastTs = nowMs;
      const instFps = 1.0 / dtSec;
      this.smoothFps = this.smoothFps === 0 ? instFps : (0.88 * this.smoothFps + 0.12 * instFps);

      this.totalFrames++;
      this.rawRings += res.dphiRings;

      const clipBad = meta.clipFrac > clipThr;
      const flatBad = meta.isFlat || meta.rawSpan < 10.0;
      const physBad = clipBad || flatBad;
      const qBad = res.qProb < qThr;
      const nyquistWarn = Math.abs(res.dphiRings) > 0.36;

      let inc = 0.0;
      let ok = true;
      if (physBad || this.prevPhysBad || qBad) {
        ok = false;
        this.pausedFrames++;
        this.status = "paused";
        if (clipBad) this.statusText = "过曝发白，已暂停";
        else if (flatBad) this.statusText = "画面过暗，已暂停";
        else this.statusText = "模糊不清，已暂停";
      } else if (nyquistWarn) {
        inc = res.dphiRings;
        this.validFrames++;
        this.status = "fast_warn";
        this.statusText = "转动偏快，请放慢";
      } else if (res.qProb < 0.72) {
        inc = res.dphiRings;
        this.validFrames++;
        this.status = "low_snr";
        this.statusText = "对比度偏弱";
      } else {
        inc = res.dphiRings;
        this.validFrames++;
        this.status = "counting";
        this.statusText = "正在连续计数";
      }
      this.prevPhysBad = physBad;

      this.cumRings += inc;
      this.lastDphi = inc;
      const instRate = inc / dtSec;
      this.smoothRate = 0.80 * this.smoothRate + 0.20 * instRate;

      this.history.push({ t: nowMs, cum: this.cumRings, ok });
      if (this.history.length > this.maxHistory) this.history.shift();

      let crossed = 0;
      if (milestone > 0) {
        const curStep = Math.floor(Math.abs(this.cumRings) / milestone);
        if (curStep > this.lastMilestone) {
          crossed = curStep * milestone;
          this.lastMilestone = curStep;
        }
      }
      return { ok, crossed, validRatio: this.validFrames / Math.max(1, this.totalFrames) };
    }

    getSummary(mode, wavelengthNm, dispUm) {
      const rings = this.cumRings;
      const absRings = Math.abs(rings);
      let computedUm = null;
      let computedNm = null;
      if (mode === "disp") {
        computedUm = rings * (wavelengthNm * 1e-3) * 0.5;
      } else if (absRings >= 0.5 && dispUm > 0) {
        computedNm = (2.0 * dispUm * 1000.0) / absRings;
      }
      const dir = rings > 0.25 ? "out" : (rings < -0.25 ? "in" : "still");
      return {
        rings,
        absRings,
        rawRings: this.rawRings,
        ratePerSec: this.smoothRate,
        fps: this.smoothFps,
        validRatio: this.totalFrames > 0 ? this.validFrames / this.totalFrames : 1.0,
        computedUm,
        computedNm,
        dir,
        status: this.status,
        statusText: this.statusText,
      };
    }
  }

  function exportTrialsCsv(trials) {
    const header = ["序号", "时间", "测量模式", "净移动环数", "输入波长(nm)", "输入位移(um)", "动镜位移(um)", "测得波长(nm)", "有效画面比例(%)", "备注"];
    const lines = [header.join(",")];
    trials.forEach((tr, i) => {
      lines.push([
        i + 1,
        tr.time,
        tr.mode === "disp" ? "已知波长算位移" : "已知位移测波长",
        tr.rings.toFixed(2),
        tr.wavelengthNm ? tr.wavelengthNm.toFixed(1) : "",
        tr.inputDispUm ? tr.inputDispUm.toFixed(2) : "",
        tr.computedUm !== null ? tr.computedUm.toFixed(3) : "",
        tr.computedNm !== null ? tr.computedNm.toFixed(1) : "",
        (tr.validRatio * 100).toFixed(1),
        (tr.note || "").replace(/,/g, "，"),
      ].join(","));
    });
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `迈克尔逊实时计数_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  global.MichelsonCounter = {
    FringeCounter,
    exportTrialsCsv,
  };
})(typeof window !== "undefined" ? window : globalThis);
