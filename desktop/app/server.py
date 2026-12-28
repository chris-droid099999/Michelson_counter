#!/usr/bin/env python3
"""
Local HTTP + Range + Inference server for the Michelson Interferometer Release Pack.

Usage:
  python app/server.py --port 8765 --open-browser
  Open http://127.0.0.1:8765/
"""

import argparse
import http.server
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ROOT / "uploads"
OUTPUTS_DIR = ROOT / "outputs"

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/csv", ".csv")

JOBS = {}
JOBS_LOCK = threading.Lock()


def probe_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
    except Exception:
        pass
    return False, "CPU"


CUDA_OK, DEVICE_NAME = probe_gpu()


def list_uploaded_videos():
    if not UPLOADS_DIR.is_dir():
        return []
    return sorted(
        f.name for f in UPLOADS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")
    )


def extract_error_msg(logs: list, rc: int) -> str:
    for line in reversed(logs):
        s = line.strip()
        if not s or s.startswith("[SERVER]"):
            continue
        if any(k in s for k in ("Error:", "Exception:", "Failed", "Cannot open", "too short", "Invalid")):
            return s
    for line in reversed(logs):
        s = line.strip()
        if s and not s.startswith("[SERVER]"):
            return s
    return f"分析进程异常退出（代码 {rc}）"


def run_job_thread(job_id: str, cmd: list, out_mp4: Path, out_csv: Path):
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            if not line:
                continue
            with JOBS_LOCK:
                job = JOBS[job_id]
                job["logs"].append(line)
                if len(job["logs"]) > 200:
                    job["logs"] = job["logs"][-200:]
                job["elapsed_sec"] = time.time() - t0
                if line.startswith("[INFO] Channel="):
                    job["stage"] = "decoding"
                    job["progress"] = 5.0
                elif line.startswith("[PROGRESS]"):
                    m = re.search(r"(\d+)\s*/\s*(\d+)", line)
                    if m:
                        cur_f, tot_f = int(m.group(1)), int(m.group(2))
                        job["stage"] = "infer"
                        job["cur_frame"] = cur_f
                        job["total_frames"] = tot_f
                        job["progress"] = round(5.0 + 85.0 * cur_f / max(1, tot_f), 1)
                elif line.startswith("[STAGE] encoding"):
                    job["stage"] = "encoding"
                    job["progress"] = 92.0
        rc = proc.wait()
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["elapsed_sec"] = time.time() - t0
            if rc == 0 and out_mp4.is_file() and out_csv.is_file():
                job["status"] = "done"
                job["stage"] = "done"
                job["progress"] = 100.0
                job["video_url"] = f"/outputs/{out_mp4.name}"
                job["csv_url"] = f"/outputs/{out_csv.name}"
            else:
                job["status"] = "error"
                job["stage"] = "error"
                job["error_msg"] = extract_error_msg(job["logs"], rc)
                job["logs"].append(f"[SERVER] Process exited with code {rc}")
    except Exception as exc:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "error"
            job["stage"] = "error"
            job["elapsed_sec"] = time.time() - t0
            job["error_msg"] = str(exc)
            job["logs"].append(f"[SERVER ERROR] {exc}")


class WorkbenchHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/web/index.html")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/api/health":
            return self.send_json({
                "ok": True,
                "cuda": CUDA_OK,
                "device": DEVICE_NAME,
                "raw_videos": list_uploaded_videos(),
            })

        if path.startswith("/api/jobs/"):
            jid = path.split("/api/jobs/", 1)[1].strip("/")
            with JOBS_LOCK:
                job = JOBS.get(jid)
                if not job:
                    return self.send_json({"ok": False, "error": "job not found"}, 404)
                return self.send_json(dict(job))

        rel = path.lstrip("/").replace("/", os.sep)
        full = (ROOT / rel).resolve()
        try:
            full.relative_to(ROOT.resolve())
        except ValueError:
            self.send_error(403, "Forbidden")
            return
        if not full.is_file():
            self.send_error(404, "Not found")
            return

        ctype, _ = mimetypes.guess_type(str(full))
        if not ctype:
            ctype = "application/octet-stream"
        size = full.stat().st_size
        rng = self.headers.get("Range")

        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                start_s, end_s = m.groups()
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
                end = min(end, size - 1)
                if start <= end < size:
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with open(full, "rb") as fp:
                        fp.seek(start)
                        left = length
                        while left > 0:
                            chunk = fp.read(min(65536, left))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            left -= len(chunk)
                    return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(full, "rb") as fp:
            while True:
                chunk = fp.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path == "/api/upload":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = os.path.basename(qs.get("filename", ["upload.mp4"])[0])
            fname = re.sub(r"[^\w.\-\u4e00-\u9fff]", "_", fname)
            if not fname.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                return self.send_json({"ok": False, "error": "不支持的视频格式，请使用 .mp4 / .mov / .avi / .mkv"}, 400)
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 512 * 1024 * 1024:
                return self.send_json({"ok": False, "error": "视频文件大小超出限制（最大 512 MB）"}, 400)
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            dst = UPLOADS_DIR / fname
            left = length
            with open(dst, "wb") as fp:
                while left > 0:
                    chunk = self.rfile.read(min(65536, left))
                    if not chunk:
                        break
                    fp.write(chunk)
                    left -= len(chunk)
            return self.send_json({"ok": True, "filename": fname})

        if path == "/api/run":
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                return self.send_json({"ok": False, "error": str(exc)}, 400)

            video_name = os.path.basename(str(body.get("video_rel", "")))
            in_video = (UPLOADS_DIR / video_name).resolve()
            if not in_video.is_file():
                return self.send_json({"ok": False, "error": f"未找到视频：{video_name}，请先拖入或选择上传"}, 404)

            tta = str(body.get("tta_mode", "d4_4"))
            ch = str(body.get("channel", "auto"))
            roi_mode = str(body.get("roi_mode", "auto"))
            if roi_mode not in ("auto", "motion", "spot"):
                roi_mode = "auto"
            roi_box = str(body.get("roi_box", "")).strip()
            if roi_box:
                try:
                    pts = [float(x) for x in roi_box.split(",")]
                    if len(pts) != 4 or not all(0.0 <= v <= 1.0 for v in pts):
                        raise ValueError()
                    roi_box = ",".join(f"{v:.4f}" for v in pts)
                except Exception:
                    return self.send_json({"ok": False, "error": "roi_box 格式错误，需为 0~1 之间的 x0,y0,x1,y1"}, 400)

            wl = float(body.get("wavelength_nm", 532.0))
            st = float(body.get("start_sec", 0.0))
            dur = float(body.get("duration_sec", 0.0))

            with JOBS_LOCK:
                if any(j["status"] == "running" for j in JOBS.values()):
                    return self.send_json(
                        {"ok": False, "error": "当前已有视频正在分析中，请等待完成后再开始新任务。"},
                        409,
                    )

                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                jid = uuid.uuid4().hex[:12]
                out_mp4 = OUTPUTS_DIR / f"job_{jid}.mp4"
                out_csv = OUTPUTS_DIR / f"job_{jid}.csv"
                cmd = [
                    sys.executable,
                    str(ROOT / "app" / "count_video.py"),
                    "--video", str(in_video),
                    "--out-video", str(out_mp4),
                    "--out-csv", str(out_csv),
                    "--tta-mode", tta,
                    "--channel", ch,
                    "--roi-mode", roi_mode,
                    "--wavelength-nm", f"{wl:.2f}",
                    "--start-sec", f"{st:.2f}",
                    "--duration-sec", f"{dur:.2f}",
                ]
                if roi_box:
                    cmd.extend(["--roi-box", roi_box])

                JOBS[jid] = {
                    "ok": True,
                    "job_id": jid,
                    "status": "running",
                    "stage": "init",
                    "progress": 0.0,
                    "cur_frame": 0,
                    "total_frames": 0,
                    "error_msg": "",
                    "logs": [],
                    "elapsed_sec": 0.0,
                    "video_url": "",
                    "csv_url": "",
                }
            th = threading.Thread(target=run_job_thread, args=(jid, cmd, out_mp4, out_csv), daemon=True)
            th.start()
            return self.send_json({"ok": True, "job_id": jid})

        self.send_error(404, "Unknown endpoint")


def check_existing_server(host: str, port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/api/health", timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("ok"))
    except Exception:
        return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}/"
    if check_existing_server(args.host, args.port):
        print(f"[WORKBENCH] 工作台已在运行：{url}", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        return

    try:
        server = http.server.ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    except OSError as exc:
        print(f"[错误] 端口 {args.port} 已被其他程序占用：{exc}", flush=True)
        print(f"可尝试更换端口：python app\\server.py --port {args.port + 1} --open-browser", flush=True)
        sys.exit(1)

    print(f"[WORKBENCH] {url}  (device={DEVICE_NAME}, cuda={CUDA_OK})", flush=True)
    if args.open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WORKBENCH] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
