# -*- coding: utf-8 -*-
"""CinemaCore H3 Unified — Standalone Local Film Studio Web Server (127.0.0.1:8197).

Strict Isolation & Security Architecture:
  - Binds exclusively to 127.0.0.1:8197 (NEVER collides with V2 8198 or v1.3 8199).
  - Pure Python stdlib ThreadingHTTPServer (~30 MB RAM, 0 MB VRAM idle).
  - Bridges local Director v8-H3 on port 8087 and ALWAYS terminates port 8087 before
    launching any Stage 1/2/3 GPU render so MiniMax-H3 gets 100% dedicated VRAM.
  - Strict `ALLOWED_MEDIA_ROOTS` path-traversal protection + HTTP Range MP4 streaming.
  - Zero hardcoded personal paths (100% relative to Path(__file__).resolve().parents[1]).
"""
from __future__ import annotations

import atexit
import base64
import ctypes
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.engine_h3 import PYTHON_EXE
from web_h3.director_h3 import director_h3_status, expand_idea_h3, stop_director_h3

H3_STUDIO_HOST = os.environ.get("CINEMACORE_H3_STUDIO_HOST", "127.0.0.1")
H3_STUDIO_PORT = int(os.environ.get("CINEMACORE_H3_STUDIO_PORT", "8197"))
STUDIO_H3_VERSION = "CinemaCore H3 Unified"
STUDIO_H3_BUILD = "1.0.0-phaseK"

UI_HTML_PATH = H3_ROOT / "web_h3" / "studio_h3_ui.html"
STUDIO_OUT_DIR = H3_ROOT / "outputs" / "studio_h3"
UPLOAD_DIR = H3_ROOT / "tmp" / "uploads"
DOMAIN_LORA_DIR = H3_ROOT / "models" / "domain_loras"
ENGINE_SCRIPT = H3_ROOT / "runtime_h3" / "engine_h3.py"
CONTINUUM_SCRIPT = H3_ROOT / "runtime_h3" / "continuum_engine.py"

STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DOMAIN_LORA_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_MEDIA_ROOTS = [
    STUDIO_OUT_DIR.resolve(),
    UPLOAD_DIR.resolve(),
    (H3_ROOT / "outputs").resolve(),
]


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


_LOCK = threading.RLock()
_CURRENT_PROC: Optional[subprocess.Popen] = None
_SERVER_REF: Optional[ReusableThreadingHTTPServer] = None
atexit.register(stop_director_h3)

_JOB: Dict[str, Any] = {
    "status": "idle",       # idle | running | done | error | cancelled
    "kind": "",             # single | continuum
    "stage": "idle",
    "preset": "flagship_768p_2pass_fast",
    "run_id": "",
    "started_at": 0.0,
    "finished_at": 0.0,
    "out_mp4": "",
    "work_dir": "",
    "error": "",
    "log_seq": 0,
    "logs": [],
}


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _LOCK:
        _JOB["logs"].append(line)
        _JOB["log_seq"] = int(_JOB.get("log_seq") or 0) + 1
        if len(_JOB["logs"]) > 400:
            _JOB["logs"] = _JOB["logs"][-400:]


def _query_hw() -> Dict[str, Any]:
    gpu: Dict[str, Any] = {
        "name": "Unknown GPU",
        "util_pct": 0,
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "temp_c": 0.0,
        "power_w": 0.0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 5:
            pwr = 0.0
            if len(parts) >= 6:
                try:
                    pwr = round(float(parts[5]), 1)
                except ValueError:
                    pwr = 0.0
            gpu = {
                "name": parts[0],
                "util_pct": int(float(parts[1])),
                "vram_used_mb": int(float(parts[2])),
                "vram_total_mb": int(float(parts[3])),
                "temp_c": round(float(parts[4]), 1),
                "power_w": pwr,
            }
    except Exception:
        pass

    ram: Dict[str, Any] = {"used_gb": 0.0, "total_gb": 0.0, "used_pct": 0, "swap_used_gb": 0.0}
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        ram = {
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "used_pct": int(round(vm.percent)),
            "swap_used_gb": round(sw.used / (1024 ** 3), 2),
        }
    except Exception:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                tot = st.ullTotalPhys / (1024 ** 3)
                used = (st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3)
                ram = {
                    "used_gb": round(used, 2),
                    "total_gb": round(tot, 2),
                    "used_pct": int(st.dwMemoryLoad),
                    "swap_used_gb": 0.0,
                }
    return {"gpu": gpu, "ram": ram}


def _has_nvme_cache() -> bool:
    cdir = H3_ROOT / "models" / ".cache"
    return cdir.is_dir() and any(cdir.glob("*_cold_packed.bin"))


def _is_allowed_media(path: Path) -> bool:
    try:
        rp = path.resolve()
    except Exception:
        return False
    return any(rp == root or rp.is_relative_to(root) for root in ALLOWED_MEDIA_ROOTS)


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _infer_stage_from_line(line: str) -> Optional[str]:
    low = line.lower()
    if "stage1-qwen3vl" in low or "stage 1" in low:
        return "Stage 1 · Qwen3-VL + ClipProj"
    if "pass2" in low or "pass 1 -> pass 2" in low:
        return "Stage 2 · Pass 2 768p 精修"
    if "stage2-h3" in low or "step " in low:
        return "Stage 2 · DiT 0-LoRA 去噪"
    if "stage3-" in low or "videovae" in low or "audiovae" in low:
        return "Stage 3 · 36L 无损 SDPA 解码 + 32kHz 立体声"
    if "continuum" in low and "chunk" in low:
        return "Continuum · 多段滑窗续写"
    return None


def _run_render_worker(payload: Dict[str, Any]) -> None:
    global _CURRENT_PROC
    run_id = time.strftime("h3_%Y%m%d_%H%M%S")
    work_dir = STUDIO_OUT_DIR / run_id
    work_dir.mkdir(parents=True, exist_ok=True)

    preset = str(payload.get("preset") or "flagship_768p_2pass_fast")
    if preset not in ("flagship_768p_2pass_fast", "flagship_768p_native"):
        preset = "flagship_768p_2pass_fast"
    vram_profile = str(payload.get("vram_profile") or "auto")
    if vram_profile not in ("auto", "8gb", "12gb", "16gb", "24gb"):
        vram_profile = "auto"
    duration_s = float(payload.get("duration_s") or 5.0)
    duration_s = max(4.0, min(15.0, duration_s))
    seed = int(payload.get("seed") or 2026)
    prompt = str(payload.get("prompt") or "").strip()
    idea = str(payload.get("idea") or "").strip()
    audio_cue = str(payload.get("audio_cue") or "").strip()
    director_note = str(payload.get("director_note") or "").strip()
    continuum_enabled = bool(payload.get("continuum_enabled", False))
    continuum_chunks = max(2, min(8, int(payload.get("continuum_chunks") or 2)))
    continuum_shots = [str(s).strip() for s in (payload.get("continuum_shots") or []) if str(s).strip()]
    first_frame = str(payload.get("first_frame") or "").strip()
    last_frame = str(payload.get("last_frame") or "").strip()
    ref_images = [str(p).strip() for p in (payload.get("ref_images") or []) if str(p).strip()]
    domain_lora = str(payload.get("domain_lora") or "").strip()
    try:
        domain_lora_scale = max(0.0, min(1.5, float(payload.get("domain_lora_scale") or 0.75)))
    except (TypeError, ValueError):
        domain_lora_scale = 0.75
    if domain_lora:
        lp = Path(domain_lora)
        try:
            if not (lp.is_file() and lp.resolve().is_relative_to(DOMAIN_LORA_DIR.resolve())):
                domain_lora = ""
        except Exception:
            domain_lora = ""

    # Persist complete prompt & parameter metadata so any clip can be reused in 1 click
    try:
        (work_dir / "studio_meta.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "idea": idea,
                    "prompt": prompt,
                    "audio_cue": audio_cue,
                    "director_note": director_note,
                    "preset": preset,
                    "vram_profile": vram_profile,
                    "duration_s": duration_s,
                    "seed": seed,
                    "continuum_enabled": continuum_enabled,
                    "continuum_chunks": continuum_chunks,
                    "continuum_shots": continuum_shots,
                    "last_frame": last_frame,
                    "domain_lora": domain_lora,
                    "domain_lora_scale": domain_lora_scale,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass

    with _LOCK:
        _JOB.update({
            "status": "running",
            "kind": "continuum" if continuum_enabled else "single",
            "stage": "释放 Director 显存并启动渲染",
            "preset": preset,
            "run_id": run_id,
            "started_at": time.time(),
            "finished_at": 0.0,
            "out_mp4": "",
            "work_dir": str(work_dir),
            "error": "",
            "log_seq": int(_JOB.get("log_seq") or 0) + 1,
            "logs": [],
        })

    # Hard Rule 1: ALWAYS terminate Director port 8087 before GPU render!
    stop_res = stop_director_h3()
    _log(f"已确认释放 Director 8087 显存 (stopped={stop_res.get('stopped_pids')}, port_open={stop_res.get('port_open')})")

    py = str(PYTHON_EXE if PYTHON_EXE.is_file() else Path(sys.executable))
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"

    if continuum_enabled:
        actions = continuum_shots if len(continuum_shots) >= 2 else [prompt] * continuum_chunks
        cmd = [
            py, "-B", "-u", str(CONTINUUM_SCRIPT),
            "--out-dir", str(work_dir),
            "--preset", preset,
            "--vram-profile", vram_profile,
            "--duration", str(duration_s),
            "--seed", str(seed),
            "--num-chunks", str(len(actions)),
            "--video-vae-mode", "native_w8a8",
            "--actions",
            *actions,
        ]
        if ref_images:
            cmd.append("--tier1-ref-images")
            cmd.extend(ref_images)
        expected_mp4 = work_dir / "continuum_final_32k.mp4"
    else:
        cmd = [
            py, "-B", "-u", str(ENGINE_SCRIPT),
            "--idea", prompt,
            "--out-dir", str(work_dir),
            "--shot-name", run_id,
            "--preset", preset,
            "--vram-profile", vram_profile,
            "--duration", str(duration_s),
            "--seed", str(seed),
            "--skip-expand",
            "--video-vae-mode", "native_w8a8",
        ]
        if first_frame and Path(first_frame).is_file():
            cmd.extend(["--first-frame", first_frame])
        if last_frame and Path(last_frame).is_file():
            cmd.extend(["--last-frame", last_frame])
        valid_refs = [r for r in ref_images if Path(r).is_file()]
        if valid_refs:
            cmd.append("--ref-images")
            cmd.extend(valid_refs)
        if domain_lora:
            cmd.extend(["--domain-lora", domain_lora, "--domain-lora-scale", f"{domain_lora_scale:.2f}"])
        expected_mp4 = work_dir / f"{run_id}.mp4"

    _log(f"启动命令: {' '.join(cmd[:8])} ... (preset={preset}, vram={vram_profile}, dur={duration_s}s)")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with _LOCK:
            _CURRENT_PROC = proc
        assert proc.stdout is not None
        for raw_ln in proc.stdout:
            ln = raw_ln.rstrip()
            if not ln:
                continue
            _log(ln)
            st = _infer_stage_from_line(ln)
            if st:
                with _LOCK:
                    _JOB["stage"] = st
        rc = proc.wait()
        done_msg = ""
        with _LOCK:
            _CURRENT_PROC = None
            if _JOB["status"] == "cancelled":
                _JOB["finished_at"] = time.time()
                return
            if rc == 0 and expected_mp4.is_file():
                _JOB["status"] = "done"
                _JOB["stage"] = "渲染完成"
                _JOB["out_mp4"] = str(expected_mp4.resolve())
                _JOB["finished_at"] = time.time()
                done_msg = f"成片已输出: {expected_mp4}"
            else:
                _JOB["status"] = "error"
                _JOB["stage"] = "渲染失败"
                _JOB["error"] = f"Engine exited with code {rc}"
                _JOB["finished_at"] = time.time()
        if done_msg:
            _log(done_msg)
    except Exception as exc:
        with _LOCK:
            _CURRENT_PROC = None
            _JOB["status"] = "error"
            _JOB["stage"] = "异常中止"
            _JOB["error"] = f"{type(exc).__name__}: {exc}"
            _JOB["finished_at"] = time.time()
        _log(f"渲染异常: {exc}")


def _load_clip_metadata(mp4_path: Path) -> Dict[str, Any]:
    """Recover prompt & render parameters for a clip from studio_meta.json or legacy stage1/stage2 JSONs."""
    meta: Dict[str, Any] = {
        "idea": "",
        "prompt": "",
        "audio_cue": "",
        "director_note": "",
        "preset": "",
        "duration_s": 5.0,
        "seed": 2026,
        "continuum_enabled": False,
        "continuum_chunks": 2,
        "continuum_shots": [],
    }
    clip_dir = mp4_path.parent
    meta_file = clip_dir / "studio_meta.json"
    if meta_file.is_file():
        try:
            doc = json.loads(meta_file.read_text(encoding="utf-8"))
            for k in meta:
                if k in doc and doc[k] is not None:
                    meta[k] = doc[k]
            return meta
        except Exception:
            pass

    stem = mp4_path.stem
    for s1p in (clip_dir / f"{stem}_stage1.json", *sorted(clip_dir.glob("*_stage1.json"))):
        if s1p.is_file():
            try:
                s1 = json.loads(s1p.read_text(encoding="utf-8"))
                meta["prompt"] = str(
                    s1.get("h3_prompt")
                    or (s1.get("tactical_plan") or {}).get("integrated_multimodal_description")
                    or ""
                ).strip()
                meta["audio_cue"] = str((s1.get("tactical_plan") or {}).get("overall_soundscape") or "").strip()
                break
            except Exception:
                pass
    for s2p in (clip_dir / f"{stem}_stage2.json", *sorted(clip_dir.glob("*_stage2.json"))):
        if s2p.is_file():
            try:
                s2 = json.loads(s2p.read_text(encoding="utf-8"))
                if s2.get("preset"):
                    meta["preset"] = str(s2["preset"])
                if s2.get("duration_s"):
                    meta["duration_s"] = float(s2["duration_s"])
                if s2.get("seed") is not None:
                    meta["seed"] = int(s2["seed"])
                break
            except Exception:
                pass
    return meta


def _list_domain_loras() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not DOMAIN_LORA_DIR.is_dir():
        return items
    for p in sorted(DOMAIN_LORA_DIR.glob("*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True):
        items.append({
            "name": p.name,
            "path": str(p.resolve()),
            "size_mb": round(p.stat().st_size / (1024 ** 2), 1),
        })
    return items


def _list_history(limit: int = 24) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not STUDIO_OUT_DIR.is_dir():
        return items
    mp4s = sorted(STUDIO_OUT_DIR.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in mp4s[:limit]:
        m = _load_clip_metadata(p)
        items.append({
            "name": p.name,
            "path": str(p.resolve()),
            "size_mb": round(p.stat().st_size / (1024 ** 2), 2),
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
            **m,
        })
    return items


class StudioH3Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 20

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 64 * 1024 * 1024:
            return {}
        data = self.rfile.read(length)
        return json.loads(data.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            if not UI_HTML_PATH.is_file():
                self._send_json({"ok": False, "error": "studio_h3_ui.html missing"}, 500)
                return
            html = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/status":
            with _LOCK:
                job_snap = dict(_JOB)
                job_snap["logs"] = list(_JOB["logs"][-200:])
            self._send_json({
                "ok": True,
                "version": STUDIO_H3_VERSION,
                "build": STUDIO_H3_BUILD,
                "port": H3_STUDIO_PORT,
                "hw": _query_hw(),
                "director": director_h3_status(),
                "nvme_cache_ready": _has_nvme_cache(),
                "job": job_snap,
            })
            return

        if path == "/api/history":
            self._send_json({"ok": True, "items": _list_history()})
            return

        if path == "/api/loras":
            self._send_json({"ok": True, "dir": str(DOMAIN_LORA_DIR.resolve()), "items": _list_domain_loras()})
            return

        if path == "/api/media":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            fp = Path(raw_p)
            if not raw_p or not _is_allowed_media(fp) or not fp.is_file():
                self._send_json({"ok": False, "error": "Forbidden or missing media path"}, 403)
                return
            self._serve_file_range(fp)
            return

        self._send_json({"ok": False, "error": "Not found"}, 404)

    def _serve_file_range(self, fp: Path) -> None:
        size = fp.stat().st_size
        ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        rng_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        code = 200
        if rng_hdr and rng_hdr.startswith("bytes="):
            m = re.match(r"bytes=(\d*)-(\d*)", rng_hdr)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(size - 1, int(m.group(2)))
                if start <= end < size:
                    code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(start)
            rem = length
            while rem > 0:
                chunk = f.read(min(262144, rem))
                if not chunk:
                    break
                self.wfile.write(chunk)
                rem -= len(chunk)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/director/expand":
            try:
                body = self._read_json_body()
                res = expand_idea_h3(
                    str(body.get("idea") or ""),
                    continuum_chunks=int(body.get("continuum_chunks") or 0),
                    preferred_duration=float(body.get("duration_s") or 5.0),
                    auto_release_vram=bool(body.get("auto_release_vram", False)),
                )
                self._send_json(res, 200)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/director/stop":
            self._send_json(stop_director_h3(), 200)
            return

        if path == "/api/upload":
            try:
                body = self._read_json_body()
                fname = re.sub(r"[^A-Za-z0-9._-]", "_", str(body.get("filename") or "ref.png"))
                b64 = str(body.get("data_base64") or "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw = base64.b64decode(b64)
                role = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("role") or "ref"))
                out_p = UPLOAD_DIR / f"{role}_{int(time.time() * 1000)}_{fname}"
                out_p.write_bytes(raw)
                self._send_json({"ok": True, "path": str(out_p.resolve()), "filename": out_p.name, "role": role})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/render":
            with _LOCK:
                if _JOB["status"] == "running":
                    self._send_json({"ok": False, "error": "已有渲染任务正在运行，请先取消或等待完成"}, 409)
                    return
            body = self._read_json_body()
            if not str(body.get("prompt") or "").strip():
                self._send_json({"ok": False, "error": "Prompt 不能为空"}, 400)
                return
            th = threading.Thread(target=_run_render_worker, args=(body,), daemon=True)
            th.start()
            self._send_json({"ok": True, "message": "Render started"})
            return

        if path == "/api/cancel":
            global _CURRENT_PROC
            with _LOCK:
                proc = _CURRENT_PROC
                if _JOB["status"] == "running":
                    _JOB["status"] = "cancelled"
                    _JOB["stage"] = "已取消"
                    _JOB["finished_at"] = time.time()
            if proc is not None:
                _kill_proc_tree(proc)
            self._send_json({"ok": True, "cancelled": True})
            return

        if path == "/api/shutdown":
            stop_director_h3()
            with _LOCK:
                proc = _CURRENT_PROC
            if proc is not None:
                _kill_proc_tree(proc)
            self._send_json({"ok": True, "shutting_down": True})
            if _SERVER_REF is not None:
                threading.Thread(target=_SERVER_REF.shutdown, daemon=True).start()
            return

        self._send_json({"ok": False, "error": "Not found"}, 404)


def main() -> int:
    global _SERVER_REF
    srv = ReusableThreadingHTTPServer((H3_STUDIO_HOST, H3_STUDIO_PORT), StudioH3Handler)
    _SERVER_REF = srv
    print(f"[StudioH3] {STUDIO_H3_VERSION} ({STUDIO_H3_BUILD}) listening on http://{H3_STUDIO_HOST}:{H3_STUDIO_PORT}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_director_h3()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
