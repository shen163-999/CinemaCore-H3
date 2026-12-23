# -*- coding: utf-8 -*-
"""CinemaCore H3 Unified — Isolated Local Director v8-H3 LLM Bridge (Port 8087).

Strict Isolation & Zero-Dependency Degradation Guarantees:
  - Dedicated port: 8087 (NEVER touches V2 port 8088 or v1.3 port 8089).
  - Scoped PID file: <H3_ROOT>/tmp/director_h3_8087.pid.
  - Zero hardcoded personal paths: resolves GGUF and llama-server strictly from
    environment overrides, relative <H3_ROOT> locations, or PATH.
  - Hard Rule 1: `stop_director_h3()` is ALWAYS called before any Stage 1/2/3 GPU render
    to guarantee 100% VRAM release.
  - Hard Rule 2 (Graceful Degradation): if `llama-server` or GGUF is absent, returns
    `available=False` cleanly without crashing; UI grays out AI expansion while normal
    direct-prompt rendering continues uninterrupted.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_H3_ROOT = Path(__file__).resolve().parents[1]
H3_DIRECTOR_PORT = int(os.environ.get("CINEMACORE_H3_DIRECTOR_PORT", "8087"))
H3_DIRECTOR_PID_FILE = _H3_ROOT / "tmp" / f"director_h3_{H3_DIRECTOR_PORT}.pid"

DIRECTOR_H3_SYSTEM_PROMPT = (
    "你是 CinemaCore H3 Unified（MiniMax-H3 0-LoRA 768p 原生 32kHz 立体声音画引擎）的专属总导演「Cinema-Director-v8-H3」。\n"
    "请严格按照 MiniMax-H3 官方多模态时间轴规范，将用户的中文或英文创作想法精准扩写为严格合法的 JSON 对象，必须包含以下字段：\n"
    "1. `prompt`：自然克制的 35mm 实拍英文音画时间轴描述（推荐以 `[00:00.000]` 开头，按时长拆分 2–3 个自然连贯动作阶段）。严禁夸张舞台剧词，所有对白必须使用 `<d>[Chinese] ...</d>` 或 `<d>[English] ...</d>` 包裹并标明自然声线。\n"
    "2. `audio_cue`：与画面时间点同步的原生 32kHz 立体声声场设计（环境底噪、动作 Foley 拟音、人声空间定位与质感）。\n"
    "3. `non_diegetic_music`：非画内配乐；纯写实纪实一律填 `None.`，仅用户明确要求配乐时简要描述。\n"
    "4. `duration_s`：单镜时长（4.0 至 15.0 秒，常用 5.0 / 8.0 / 10.0）。\n"
    "5. `preset`：推荐渲染档位，`flagship_768p_2pass_fast`（默认主力 ~6.4m）或 `flagship_768p_native`（极致面部/高速细节 ~10.4m）。\n"
    "6. `continuum_shots`：若用户要求多段连续长镜头，输出 2-4 条严格衔接的英文分镜数组；单镜头输出空数组 `[]`。\n"
    "7. `ref_anchor_note`：Ref2VA 人物/服装/光影外观锚点锁定说明（保证多帧与跨镜不换脸不穿帮）。\n"
    "8. `director_note`：简洁中文导演调度说明。\n"
    "【绝对忠实主体铁律】：必须 100% 忠实还原用户输入中的人物性别、年龄、职业、乐器、动作与核心物体（例如用户写钢琴家必须写 pianist/piano，写小提琴手必须写 violinist/violin），严禁擅自替换成其他角色或乐器！\n"
    "【绝对反油光/反蜡像铁律】：仅当画面包含真实人物时，除非用户明确要求出汗、淋湿或油光，描写面部皮肤一律使用 "
    "\"dry matte natural unretouched skin with fine pores\"，严禁出现 glossy、glistening、waxy、sweaty、oily、greasy、dewy、plastic 等词；"
    "若为纯静物、微距、纯风景或用户明确要求无人物，严禁出现任何人物或皮肤描写！\n"
    "仅输出合法 JSON，不要输出任何额外解释或 Markdown 代码块。"
)

DIRECTOR_H3_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string", "minLength": 20},
        "audio_cue": {"type": "string", "minLength": 8},
        "non_diegetic_music": {"type": "string"},
        "duration_s": {"type": "number", "minimum": 4.0, "maximum": 15.0},
        "preset": {"type": "string", "enum": ["flagship_768p_2pass_fast", "flagship_768p_native"]},
        "continuum_shots": {"type": "array", "items": {"type": "string"}},
        "ref_anchor_note": {"type": "string"},
        "director_note": {"type": "string"},
    },
    "required": [
        "prompt",
        "audio_cue",
        "non_diegetic_music",
        "duration_s",
        "preset",
        "continuum_shots",
        "ref_anchor_note",
        "director_note",
    ],
    "additionalProperties": False,
}

_WANT_SWEAT_OR_OIL_RE = re.compile(
    r"(出汗|大汗|汗珠|汗水|流汗|满头大汗|油光|油腻|淋湿|湿漉|湿透|暴雨|雨淋)"
    r"|\b(sweat|sweaty|perspir|oily|greasy|dewy|wet\s+skin|rain-drenched|glistening)\b",
    re.IGNORECASE,
)

_NO_HUMAN_IDEA_RE = re.compile(
    r"(无人物|无人像|无人|没有人|纯静物|纯微距|纯风景|空镜|不含人物|没有人物)"
    r"|\b(no\s+people|no\s+human|no\s+person|no\s+characters?|still\s+life|uninhabited)\b",
    re.IGNORECASE,
)

_LEAKED_SKIN_BOILERPLATE_RE = re.compile(
    r"(?:^|(?<=[.!?;,\s]))[^.!?]*\bdry\s+matte\s+natural\s+unretouched\s+skin(?:\s+with\s+fine\s+pores)?[^.!?]*[.!?]?\s*",
    re.IGNORECASE,
)

_DUP_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)

_OIL_SCRUB_RULES: List[Tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(glossy|glistening|waxy|sweaty|oily|greasy|dewy|plastic|airbrushed)\s+"
            r"(skin|face|forehead|cheeks?|complexion|temples?|brow)\b",
            re.IGNORECASE,
        ),
        r"dry matte natural unretouched \2",
    ),
    (
        re.compile(r"\b(glossy|glistening|waxy|sweaty|oily|greasy|dewy|plastic|airbrushed)\b", re.IGNORECASE),
        "dry matte natural",
    ),
]

_LOCK = threading.Lock()
_PROC: Optional[subprocess.Popen] = None
_ACTIVE_MODEL: str = ""


def find_llama_server() -> Optional[Path]:
    env_exe = os.environ.get("CINEMACORE_LLAMA_SERVER", "").strip()
    if env_exe:
        p = Path(env_exe)
        return p if p.is_file() else None
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates = [
        _H3_ROOT / "llama.cpp" / exe_name,
        _H3_ROOT / "bin" / exe_name,
        _H3_ROOT.parent / "llama.cpp" / exe_name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("llama-server")
    return Path(found) if found else None


def find_director_h3_gguf() -> Optional[Path]:
    env_gguf = os.environ.get("CINEMACORE_H3_DIRECTOR_GGUF", "").strip()
    if env_gguf:
        p = Path(env_gguf)
        return p if p.is_file() else None
    dir_root = _H3_ROOT / "models" / "director"
    preferred = dir_root / "Cinema-Director-v8-H3-Q4_K_M.gguf"
    if preferred.is_file():
        return preferred
    if dir_root.is_dir():
        ggufs = sorted(dir_root.glob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True)
        if ggufs:
            return ggufs[0]
    return None


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _write_pid(pid: int, model_name: str) -> None:
    try:
        H3_DIRECTOR_PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        H3_DIRECTOR_PID_FILE.write_text(
            json.dumps({"pid": int(pid), "port": H3_DIRECTOR_PORT, "model": model_name}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass


def _kill_recorded_orphan() -> Optional[int]:
    if not H3_DIRECTOR_PID_FILE.is_file():
        return None
    try:
        meta = json.loads(H3_DIRECTOR_PID_FILE.read_text(encoding="utf-8"))
        pid = int(meta.get("pid") or 0)
        port = int(meta.get("port") or 0)
    except Exception:
        H3_DIRECTOR_PID_FILE.unlink(missing_ok=True)
        return None
    if pid <= 4 or port != H3_DIRECTOR_PORT:
        H3_DIRECTOR_PID_FILE.unlink(missing_ok=True)
        return None
    killed: Optional[int] = None
    try:
        if os.name == "nt":
            ps_cmd = (
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' -ErrorAction SilentlyContinue; "
                f"if ($p -and $p.Name -match 'llama-server' -and $p.CommandLine -match '--port\\s+{H3_DIRECTOR_PORT}') "
                "{ Stop-Process -Id $p.ProcessId -Force; Write-Output 'KILLED' }"
            )
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.strip()
            if "KILLED" in out:
                killed = pid
        else:
            os.kill(pid, 15)
            killed = pid
    except Exception:
        pass
    H3_DIRECTOR_PID_FILE.unlink(missing_ok=True)
    return killed


def stop_director_h3() -> Dict[str, Any]:
    """Terminate isolated port-8087 llama-server cleanly to guarantee 100% VRAM release before rendering."""
    global _PROC, _ACTIVE_MODEL
    with _LOCK:
        stopped_pids: List[int] = []
        if _PROC is not None:
            pid = _PROC.pid
            try:
                _PROC.terminate()
                _PROC.wait(timeout=6)
            except Exception:
                try:
                    _PROC.kill()
                    _PROC.wait(timeout=4)
                except Exception:
                    pass
            stopped_pids.append(pid)
            _PROC = None
        orphan = _kill_recorded_orphan()
        if orphan and orphan not in stopped_pids:
            stopped_pids.append(orphan)
        _ACTIVE_MODEL = ""
        # Wait up to 4s for socket to fully close
        t0 = time.perf_counter()
        while _port_open(H3_DIRECTOR_PORT) and (time.perf_counter() - t0) < 4.0:
            time.sleep(0.15)
        return {
            "ok": True,
            "port": H3_DIRECTOR_PORT,
            "stopped_pids": stopped_pids,
            "port_open": _port_open(H3_DIRECTOR_PORT),
        }


def director_h3_status() -> Dict[str, Any]:
    srv = find_llama_server()
    gguf = find_director_h3_gguf()
    available = bool(srv is not None and gguf is not None)
    reason = ""
    if srv is None and gguf is None:
        reason = "未检测到 llama-server 与本地 Director GGUF（不影响直接输入 Prompt 渲染）"
    elif srv is None:
        reason = "未检测到 llama-server 可执行文件（可设置 CINEMACORE_LLAMA_SERVER 环境变量）"
    elif gguf is None:
        reason = "未检测到 models/director/Cinema-Director-v8-H3-Q4_K_M.gguf（可设置 CINEMACORE_H3_DIRECTOR_GGUF 或直接输入 Prompt 渲染）"
    running = _port_open(H3_DIRECTOR_PORT)
    return {
        "available": available,
        "running": running,
        "port": H3_DIRECTOR_PORT,
        "model": gguf.name if gguf else None,
        "gguf_path": str(gguf) if gguf else None,
        "llama_server": str(srv) if srv else None,
        "reason": reason,
    }


def _ensure_director_started() -> Tuple[bool, str]:
    global _PROC, _ACTIVE_MODEL
    srv = find_llama_server()
    gguf = find_director_h3_gguf()
    if srv is None or gguf is None:
        st = director_h3_status()
        return False, st["reason"] or "Director unavailable"

    with _LOCK:
        if _PROC is not None and _PROC.poll() is None and _port_open(H3_DIRECTOR_PORT):
            return True, _ACTIVE_MODEL
        _kill_recorded_orphan()
        cmd = [
            str(srv),
            "-m", str(gguf),
            "--host", "127.0.0.1",
            "--port", str(H3_DIRECTOR_PORT),
            "-ngl", "99",
            "-c", "6144",
            "--chat-template-kwargs", '{"enable_thinking":false}',
        ]
        _PROC = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _ACTIVE_MODEL = gguf.name
        _write_pid(_PROC.pid, gguf.name)

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 50.0:
        if _PROC is not None and _PROC.poll() is not None:
            return False, f"llama-server exited prematurely with code {_PROC.returncode}"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{H3_DIRECTOR_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True, gguf.name
        except Exception:
            time.sleep(0.35)
    return False, f"llama-server timed out waiting for health on port {H3_DIRECTOR_PORT}"


def sanitize_anti_oil_h3(spec: Dict[str, Any], raw_idea: str) -> Dict[str, Any]:
    """Enforce dry matte natural skin rule, strip leaked skin boilerplate on non-human shots, and fix word stutter."""
    out = dict(spec)
    allow_oil = bool(_WANT_SWEAT_OR_OIL_RE.search(raw_idea or ""))
    no_human = bool(_NO_HUMAN_IDEA_RE.search(raw_idea or ""))

    def _clean(txt: str) -> str:
        s = txt
        if not allow_oil:
            for pat, repl in _OIL_SCRUB_RULES:
                s = pat.sub(repl, s)
        if no_human:
            s = _LEAKED_SKIN_BOILERPLATE_RE.sub("", s)
        # Collapse adjacent repeated English words (e.g. "handheld handheld" -> "handheld")
        for _ in range(2):
            s = _DUP_WORD_RE.sub(r"\1", s)
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
        return re.sub(r"\s{2,}", " ", s).strip()

    if isinstance(out.get("prompt"), str):
        out["prompt"] = _clean(out["prompt"])
    if isinstance(out.get("continuum_shots"), list):
        out["continuum_shots"] = [_clean(str(x)) for x in out["continuum_shots"] if str(x).strip()]
    if isinstance(out.get("audio_cue"), str):
        out["audio_cue"] = _DUP_WORD_RE.sub(r"\1", out["audio_cue"]).strip()
    if no_human and isinstance(out.get("ref_anchor_note"), str):
        out["ref_anchor_note"] = _LEAKED_SKIN_BOILERPLATE_RE.sub("", out["ref_anchor_note"]).strip()
    if not str(out.get("non_diegetic_music") or "").strip():
        out["non_diegetic_music"] = "None."
    return out


def compile_h3_native_prompt(spec: Dict[str, Any]) -> str:
    """Assemble official MiniMax-H3 3-section prompt so Stage 1 receives both timed visuals AND 32kHz audio."""
    desc = str(spec.get("prompt") or "").strip()
    if not desc:
        return ""
    if "integrated_multimodal_description:" in desc and "overall_soundscape:" in desc:
        return desc
    audio_cue = str(spec.get("audio_cue") or "").strip() or "Native 32kHz stereo natural room tone and ambient audio."
    music = str(spec.get("non_diegetic_music") or "None.").strip() or "None."
    return (
        f"integrated_multimodal_description:\n{desc}\n\n"
        f"overall_soundscape:\n{audio_cue}\n\n"
        f"non_diegetic_music:\n{music}"
    )


def _snap_h3_duration(val: Any) -> float:
    try:
        d = float(val)
    except (TypeError, ValueError):
        return 5.0
    return round(max(4.0, min(15.0, d)), 1)


def expand_idea_h3(
    idea: str,
    *,
    continuum_chunks: int = 0,
    preferred_duration: float = 5.0,
    auto_release_vram: bool = False,
) -> Dict[str, Any]:
    """Expand a Chinese/English idea into a strictly validated MiniMax-H3 audio-video JSON spec."""
    idea_clean = (idea or "").strip()
    if not idea_clean:
        return {"ok": False, "available": director_h3_status()["available"], "error": "请输入创作想法"}

    ok, info = _ensure_director_started()
    if not ok:
        return {"ok": False, "available": False, "error": info}

    user_msg = idea_clean
    if continuum_chunks >= 2:
        user_msg += f"\n（要求：请启用 Continuum 连续长镜头模式，输出 {int(continuum_chunks)} 段严格衔接的英文分镜到 continuum_shots，单段时长 {preferred_duration:.1f}s。）"

    payload = {
        "model": _ACTIVE_MODEL or "director-v8-h3",
        "messages": [
            {"role": "system", "content": DIRECTOR_H3_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.25,
        "top_p": 0.9,
        "repeat_penalty": 1.08,
        "cache_prompt": True,
        "max_tokens": 1152,
        "response_format": {"type": "json_object", "schema": DIRECTOR_H3_JSON_SCHEMA},
    }
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{H3_DIRECTOR_PORT}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw = body["choices"][0]["message"]["content"]
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        spec = json.loads(raw)
        spec["duration_s"] = _snap_h3_duration(spec.get("duration_s", preferred_duration))
        if spec.get("preset") not in ("flagship_768p_2pass_fast", "flagship_768p_native"):
            spec["preset"] = "flagship_768p_2pass_fast"
        spec = sanitize_anti_oil_h3(spec, idea_clean)
        spec["compiled_h3_prompt"] = compile_h3_native_prompt(spec)
        if isinstance(spec.get("continuum_shots"), list) and spec["continuum_shots"]:
            spec["compiled_continuum_shots"] = [
                compile_h3_native_prompt({
                    "prompt": shot,
                    "audio_cue": spec.get("audio_cue", ""),
                    "non_diegetic_music": spec.get("non_diegetic_music", "None."),
                })
                for shot in spec["continuum_shots"]
            ]
        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "ok": True,
            "available": True,
            "model": info,
            "port": H3_DIRECTOR_PORT,
            "elapsed_s": elapsed_s,
            "spec": spec,
        }
    except Exception as exc:
        return {"ok": False, "available": True, "error": f"Director expand failed: {type(exc).__name__}: {exc}"}
    finally:
        if auto_release_vram:
            stop_director_h3()
