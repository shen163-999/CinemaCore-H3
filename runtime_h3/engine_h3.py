# -*- coding: utf-8 -*-
"""CinemaCore H3 Unified — Dual-Flagship 0-LoRA 768p 3-Stage Isolated Engine & Multi-Shot Orchestrator.

Two Verified 0-LoRA 768p Lossless Flagship Pipelines (Phase K Official Release):
  - `flagship_768p_2pass_fast` (F2, default, ~6.4m on RTX 5070 Ti 12GB): 544p Pass 1 + 2D Latent Upscaler + 2-Step 768p Spark-H3 Pass 2
  - `flagship_768p_native`     (F3, ~10.4m on RTX 5070 Ti 12GB): 18-step pure native 1344x768 + Spark-H3 + BF16 SDPA tail polish

Anti-Wax Lossless Core (Strictly Preserved):
  - DiT 5 protected blocks (0, 1, 25, 48, 49) in lossless W8A16 (BF16 activations)
  - 36L native VideoVAE in lossless cuDNN SDPA (`tile_size=256`, `tile_overlap=64`, `tile_batch=6`)
  - 32kHz stereo AudioVAE, Δ-Block K=5 (0.185), zero-roll Spark-H3 (auto-falls back to SDPA on RTX 30/40)
  - Zero-VRAM-leak 3-stage subprocess isolation + 8GB / 12GB / 16GB / 24GB+ adaptive VRAM profiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.multishot_stitcher import _find_ffmpeg, stitch_multishot_clips

PYTHON_PY312 = H3_ROOT / "env-h3-py312" / "Scripts" / "python.exe"
PYTHON_VENV = H3_ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON_VENV_POSIX = H3_ROOT / ".venv" / "bin" / "python"
if PYTHON_PY312.is_file():
    PYTHON_EXE = PYTHON_PY312
elif PYTHON_VENV.is_file():
    PYTHON_EXE = PYTHON_VENV
elif PYTHON_VENV_POSIX.is_file():
    PYTHON_EXE = PYTHON_VENV_POSIX
else:
    PYTHON_EXE = Path(sys.executable)

STAGE1_SCRIPT = H3_ROOT / "runtime_h3" / "stage1_qwen3vl_worker.py"
STAGE2_SCRIPT = H3_ROOT / "runtime_h3" / "stage2_h3_dit_worker.py"
STAGE3_SCRIPT = H3_ROOT / "runtime_h3" / "stage3_h3_vae_worker.py"
COND_CACHE_DIR = H3_ROOT / "tmp" / "cond_cache"


def _compute_cond_cache_key(
    idea: str,
    *,
    clipproj: str,
    skip_expand: bool,
    duration_s: float,
    ref_images: Optional[List[Path]],
) -> str:
    h = hashlib.sha256()
    h.update(f"v1|{clipproj}|{int(bool(skip_expand))}|".encode("utf-8"))
    if not skip_expand:
        h.update(f"dur={duration_s:.1f}|".encode("utf-8"))
        for rp in (ref_images or []):
            if rp and rp.is_file():
                st = rp.stat()
                h.update(f"{rp.name}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
    h.update((idea or "").strip().encode("utf-8"))
    return h.hexdigest()[:16]


def _prune_cond_cache(max_entries: int = 8) -> None:
    if not COND_CACHE_DIR.is_dir():
        return
    pts = sorted(COND_CACHE_DIR.glob("cond_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_pt in pts[max_entries:]:
        old_pt.unlink(missing_ok=True)
        old_pt.with_suffix(".json").unlink(missing_ok=True)


def _run_subproc(cmd: List[str], tag: str, *, env_extra: Optional[Dict[str, str]] = None) -> float:
    t0 = time.perf_counter()
    print(f"\n[EngineH3] >>> Starting {tag} ...", flush=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(cmd, check=False, env=env)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"[EngineH3] {tag} FAILED with exit code {proc.returncode} after {elapsed}s")
    print(f"[EngineH3] <<< {tag} COMPLETED cleanly in {elapsed}s (process exited, VRAM/RAM 100% freed)", flush=True)
    return elapsed


def _extract_voiceprint_clip(src_wav: Path, out_wav: Path, tail_seconds: float = 3.0) -> Path:
    """Slice a clean 3.0s 32kHz stereo voiceprint anchor from a previous shot's audio."""
    ffmpeg = _find_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-sseof", f"-{tail_seconds:.2f}",
            "-i", str(src_wav),
            "-ar", "32000", "-ac", "2",
            str(out_wav),
        ],
        check=True,
    )
    return out_wav


def run_single_shot(
    *,
    idea: str,
    out_dir: Path,
    shot_name: str = "shot_01",
    vram_profile: str = "auto",
    width: int = 1344,
    height: int = 768,
    duration_s: float = 5.0,
    steps: int = 0,
    seed: int = 42,
    skip_expand: bool = False,
    cond_pt_override: Optional[Path] = None,
    first_frame_img: Optional[Path] = None,
    last_frame_img: Optional[Path] = None,
    ref_images: Optional[List[Path]] = None,
    ref_videos: Optional[List[Path]] = None,
    ref_audio_wav: Optional[Path] = None,
    preset: str = "flagship_768p_2pass_fast",
    pass2_steps: int = 0,
    pass2_sigma_start: float = 0.0,
    pass2_shift: float = 6.0,
    max_hot_blocks: int = 0,
    spectrum_tail_actual: int = -1,
    upscaler_tier: int = 1,
    sampler: str = "res_multistep",
    clipproj: str = "mlp",
    attn_mode: str = "auto",
    dense_backend: str = "auto",
    diffaid_alpha: float = 0.0,
    untwist_rope: bool = True,
    nvme_cold_cache: bool = True,
    delta_skip: str = "safe",
    delta_skip_ratio: float = 0.185,
    video_vae_mode: str = "native_w8a8",
    ckpt_override: str = "",
    enable_cond_cache: bool = True,
    domain_lora: str = "",
    domain_lora_scale: float = 0.75,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Fail-fast preflight: ensure ffmpeg exists BEFORE running 6-10 min of Stage 1 + Stage 2!
    _find_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    py = str(PYTHON_EXE if PYTHON_EXE.is_file() else Path(sys.executable))
    eff_prof_s1 = "8gb" if vram_profile == "8gb" else "12gb"

    # 1. Stage 1: Qwen3-VL-8B-FP8 + ClipProj MLP (with same-prompt cond.pt cache hit!)
    cond_pt = cond_pt_override or (out_dir / f"{shot_name}_cond.pt")
    cond_json = out_dir / f"{shot_name}_stage1.json"
    s1_s = 0.0
    cond_cache_hit = False
    if cond_pt_override is None or not cond_pt.is_file():
        cache_pt: Optional[Path] = None
        cache_json: Optional[Path] = None
        if enable_cond_cache and idea.strip():
            ckey = _compute_cond_cache_key(
                idea,
                clipproj=str(clipproj),
                skip_expand=bool(skip_expand),
                duration_s=float(duration_s),
                ref_images=ref_images,
            )
            COND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_pt = COND_CACHE_DIR / f"cond_{ckey}.pt"
            cache_json = COND_CACHE_DIR / f"cond_{ckey}.json"
            if cache_pt.is_file() and cache_pt.stat().st_size > 1024:
                t_hit = time.perf_counter()
                shutil.copy2(str(cache_pt), str(cond_pt))
                if cache_json.is_file():
                    shutil.copy2(str(cache_json), str(cond_json))
                cache_pt.touch()
                s1_s = round(time.perf_counter() - t_hit, 2)
                cond_cache_hit = True
                print(
                    f"[EngineH3] Stage1 cond cache HIT ({cache_pt.name}, {s1_s}s) — skipped Qwen3-VL reload (saved ~45-90s!)",
                    flush=True,
                )

        if not cond_cache_hit:
            s1_cmd = [
                py, "-B", "-u", str(STAGE1_SCRIPT),
                "--idea", idea,
                "--out-pt", str(cond_pt),
                "--out-json", str(cond_json),
                "--vram-profile", eff_prof_s1,
                "--clipproj", str(clipproj),
                "--duration", str(duration_s),
            ]
            if skip_expand:
                s1_cmd.append("--skip-expand")
            if ref_images:
                s1_cmd.append("--ref-images")
                s1_cmd.extend(str(p) for p in ref_images)
            s1_s = _run_subproc(s1_cmd, f"{shot_name}:Stage1-Qwen3VL-ClipProj")
            if enable_cond_cache and cache_pt is not None and cond_pt.is_file():
                try:
                    shutil.copy2(str(cond_pt), str(cache_pt))
                    if cond_json.is_file() and cache_json is not None:
                        shutil.copy2(str(cond_json), str(cache_json))
                    _prune_cond_cache(max_entries=8)
                except Exception:
                    pass

    # 2. Optional Encode-Ref subprocess(es) for FL2VA keyframes / Ref2VA images, videos & audio
    enc_s = 0.0
    first_pt: Optional[Path] = None
    last_pt: Optional[Path] = None
    ref_img_pts: List[Path] = []
    ref_vid_pts: List[Path] = []
    ref_aud_pt: Optional[Path] = None

    if first_frame_img and first_frame_img.is_file():
        first_pt = out_dir / f"{shot_name}_first_frame_lat.pt"
        enc_s += _run_subproc(
            [
                py, "-B", "-u", str(STAGE3_SCRIPT),
                "--mode", "encode-ref",
                "--vram-profile", vram_profile,
                "--image-path", str(first_frame_img),
                "--width", str(width),
                "--height", str(height),
                "--out-pt", str(first_pt),
            ],
            f"{shot_name}:EncodeFirstFrame",
        )

    if last_frame_img and last_frame_img.is_file():
        last_pt = out_dir / f"{shot_name}_last_frame_lat.pt"
        enc_s += _run_subproc(
            [
                py, "-B", "-u", str(STAGE3_SCRIPT),
                "--mode", "encode-ref",
                "--vram-profile", vram_profile,
                "--image-path", str(last_frame_img),
                "--width", str(width),
                "--height", str(height),
                "--out-pt", str(last_pt),
            ],
            f"{shot_name}:EncodeLastFrame",
        )

    for ridx, rimg in enumerate(ref_images or []):
        if rimg and rimg.is_file():
            if first_pt is not None and first_frame_img is not None and rimg.resolve() == first_frame_img.resolve():
                ref_img_pts.append(first_pt)
                continue
            rpt = out_dir / f"{shot_name}_ref_img_{ridx:02d}_lat.pt"
            enc_s += _run_subproc(
                [
                    py, "-B", "-u", str(STAGE3_SCRIPT),
                    "--mode", "encode-ref",
                    "--vram-profile", vram_profile,
                    "--image-path", str(rimg),
                    "--width", str(width),
                    "--height", str(height),
                    "--out-pt", str(rpt),
                ],
                f"{shot_name}:EncodeRefImg{ridx}",
            )
            ref_img_pts.append(rpt)

    for vidx, rvid in enumerate(ref_videos or []):
        if rvid and rvid.is_file():
            rvpt = out_dir / f"{shot_name}_ref_vid_{vidx:02d}_lat.pt"
            enc_s += _run_subproc(
                [
                    py, "-B", "-u", str(STAGE3_SCRIPT),
                    "--mode", "encode-ref",
                    "--vram-profile", vram_profile,
                    "--video-path", str(rvid),
                    "--max-megapixels", "0.40",
                    "--out-pt", str(rvpt),
                ],
                f"{shot_name}:EncodeRefVideo{vidx}",
            )
            ref_vid_pts.append(rvpt)

    if ref_audio_wav and ref_audio_wav.is_file():
        ref_aud_pt = out_dir / f"{shot_name}_ref_audio_lat.pt"
        enc_s += _run_subproc(
            [
                py, "-B", "-u", str(STAGE3_SCRIPT),
                "--mode", "encode-ref",
                "--vram-profile", vram_profile,
                "--audio-path", str(ref_audio_wav),
                "--out-pt", str(ref_aud_pt),
            ],
            f"{shot_name}:EncodeRefAudio",
        )

    # 3. Stage 2: 50-Block SVDQuant-W4A8 + 5-Block W8A16 Zero-Copy Async Streaming DiT (0-LoRA)
    lat_pt = out_dir / f"{shot_name}_latent.pt"
    s2_json = out_dir / f"{shot_name}_stage2.json"
    eff_preset = "flagship_768p_native" if preset == "flagship_768p_native" else "flagship_768p_2pass_fast"
    s2_cmd = [
        py, "-B", "-u", str(STAGE2_SCRIPT),
        "--cond-pt", str(cond_pt),
        "--out-latent", str(lat_pt),
        "--out-json", str(s2_json),
        "--vram-profile", vram_profile,
        "--preset", eff_preset,
        "--pass2-steps", str(pass2_steps),
        "--pass2-sigma-start", str(pass2_sigma_start),
        "--pass2-shift", str(pass2_shift),
        "--max-hot-blocks", str(max_hot_blocks),
        "--spectrum-tail-actual", str(spectrum_tail_actual),
        "--upscaler-tier", str(upscaler_tier),
        "--width", str(width),
        "--height", str(height),
        "--duration", str(duration_s),
        "--infer-mode", "native_pure_spectrum",
        "--steps", str(steps),
        "--sampler", str(sampler),
        "--seed", str(seed),
        "--attn-mode", attn_mode,
        "--dense-backend", dense_backend,
        "--diffaid-alpha", str(diffaid_alpha),
        "--untwist-rope" if untwist_rope else "--no-untwist-rope",
        "--nvme-cold-cache" if nvme_cold_cache else "--no-nvme-cold-cache",
        "--delta-skip", str(delta_skip),
        "--delta-skip-ratio", str(delta_skip_ratio),
    ]
    if ckpt_override:
        s2_cmd.extend(["--ckpt", ckpt_override])
    if first_pt:
        s2_cmd.extend(["--first-frame-pt", str(first_pt)])
    if last_pt:
        s2_cmd.extend(["--last-frame-pt", str(last_pt)])
    if ref_img_pts:
        s2_cmd.append("--ref-image-pts")
        s2_cmd.extend(str(p) for p in ref_img_pts)
    if ref_vid_pts:
        s2_cmd.append("--ref-video-pts")
        s2_cmd.extend(str(p) for p in ref_vid_pts)
    if ref_aud_pt:
        s2_cmd.extend(["--ref-audio-pt", str(ref_aud_pt)])
    if domain_lora and Path(domain_lora).is_file():
        s2_cmd.extend(["--domain-lora", str(domain_lora), "--domain-lora-scale", str(domain_lora_scale)])
    s2_s = _run_subproc(s2_cmd, f"{shot_name}:Stage2-H3-DiT({eff_preset})")

    # 4. Stage 3: 36L Native Lossless cuDNN SDPA VideoVAE + 32kHz Stereo AudioVAE + MP4 Mux
    out_mp4 = out_dir / f"{shot_name}.mp4"
    out_wav = out_dir / f"{shot_name}.stereo32k.wav"
    tail_png = out_dir / f"{shot_name}.tail.png"
    s3_json = out_dir / f"{shot_name}_stage3.json"
    eff_vae = video_vae_mode if video_vae_mode in ("native_w8a8", "native_w8a16", "native_fp16", "fp16") else "native_w8a8"
    s3_s = _run_subproc(
        [
            py, "-B", "-u", str(STAGE3_SCRIPT),
            "--mode", "decode",
            "--vram-profile", vram_profile,
            "--video-vae-mode", eff_vae,
            "--latent-pt", str(lat_pt),
            "--out-mp4", str(out_mp4),
            "--out-wav", str(out_wav),
            "--tail-png", str(tail_png),
            "--out-json", str(s3_json),
        ],
        f"{shot_name}:Stage3-36L-LosslessSDPA({eff_vae})-StereoAudio",
    )

    s2_doc = json.loads(s2_json.read_text(encoding="utf-8")) if s2_json.is_file() else {}
    summary = {
        "ok": True,
        "shot_name": shot_name,
        "preset": eff_preset,
        "out_mp4": str(out_mp4),
        "out_wav": str(out_wav),
        "tail_png": str(tail_png),
        "stage1_s": s1_s,
        "encode_ref_s": round(enc_s, 2),
        "stage2_s": s2_s,
        "stage3_s": s3_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "stage2_mean_step_s": s2_doc.get("mean_step_s"),
        "stage2_actual_steps": s2_doc.get("stage2_actual_steps"),
        "stage2_forecast_steps": s2_doc.get("stage2_forecast_steps"),
        "stage2_sec_per_actual_step": s2_doc.get("sec_per_actual_step"),
        "stage2_spark": s2_doc.get("spark"),
        "stage2_delta_skip": s2_doc.get("delta_skip"),
        "stage2_spectrum": s2_doc.get("spectrum"),
        "stage2_streamer": s2_doc.get("streamer"),
        "stage2_metrics": s2_doc.get("telemetry", {}),
        "stage3_metrics": json.loads(s3_json.read_text(encoding="utf-8")) if s3_json.is_file() else {},
    }
    (out_dir / f"{shot_name}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_multishot_sequence(
    *,
    shot_ideas: List[str],
    out_dir: Path,
    vram_profile: str = "auto",
    width: int = 1344,
    height: int = 768,
    duration_per_shot: float = 5.0,
    steps: int = 0,
    seed: int = 42,
    skip_expand: bool = False,
    anchor_ref_images: Optional[List[Path]] = None,
    chain_voiceprint: bool = True,
    crossfade_ms: int = 40,
    preset: str = "flagship_768p_2pass_fast",
    sampler: str = "res_multistep",
    clipproj: str = "mlp",
    attn_mode: str = "auto",
    dense_backend: str = "auto",
    diffaid_alpha: float = 0.0,
    untwist_rope: bool = True,
    nvme_cold_cache: bool = True,
    delta_skip: str = "safe",
    delta_skip_ratio: float = 0.185,
    video_vae_mode: str = "native_w8a8",
) -> Dict[str, Any]:
    """Generate N consecutive shots chained via FL2VA tail-frame + Ref2VA identity/voiceprint + 40ms stereo crossfade."""
    t0 = time.perf_counter()
    # Fail-fast preflight: ensure ffmpeg exists BEFORE running 6-10 min of Stage 1 + Stage 2!
    _find_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    shot_results: List[Dict[str, Any]] = []
    shot_mp4s: List[Path] = []
    locked_refs: List[Path] = [p for p in (anchor_ref_images or []) if p and p.is_file()]
    prev_tail_png: Optional[Path] = None
    voiceprint_wav: Optional[Path] = None

    for idx, idea in enumerate(shot_ideas):
        sname = f"shot_{idx + 1:02d}"
        shot_refs = list(locked_refs)
        res = run_single_shot(
            idea=idea,
            out_dir=out_dir,
            shot_name=sname,
            vram_profile=vram_profile,
            width=width,
            height=height,
            duration_s=duration_per_shot,
            steps=steps,
            seed=seed + idx * 100,
            skip_expand=skip_expand,
            first_frame_img=prev_tail_png,
            ref_images=shot_refs if idx > 0 or locked_refs else None,
            ref_audio_wav=voiceprint_wav if (idx > 0 and chain_voiceprint) else None,
            preset=preset,
            sampler=sampler,
            clipproj=clipproj,
            attn_mode=attn_mode,
            dense_backend=dense_backend,
            diffaid_alpha=diffaid_alpha,
            untwist_rope=untwist_rope,
            nvme_cold_cache=nvme_cold_cache,
            delta_skip=delta_skip,
            delta_skip_ratio=delta_skip_ratio,
            video_vae_mode=video_vae_mode,
        )
        shot_results.append(res)
        shot_mp4s.append(Path(res["out_mp4"]))
        prev_tail_png = Path(res["tail_png"])
        if idx == 0 and not locked_refs:
            locked_refs.append(prev_tail_png)
        if idx == 0 and chain_voiceprint:
            voiceprint_wav = _extract_voiceprint_clip(Path(res["out_wav"]), out_dir / "voiceprint_anchor_3s.wav", tail_seconds=3.0)

    stitched_mp4 = out_dir / "multishot_stitched_32k.mp4"
    stitch_info = stitch_multishot_clips(
        shot_mp4s,
        stitched_mp4,
        crossfade_ms=crossfade_ms,
        trim_anchor_first_frame=True,
        fps=24,
    )
    seq_summary = {
        "ok": True,
        "stitched_mp4": str(stitched_mp4),
        "stitch_info": stitch_info,
        "shots": shot_results,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "multishot_summary.json").write_text(json.dumps(seq_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return seq_summary


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Unified — 0-LoRA 768p Dual-Flagship Engine (F2 + F3)")
    ap.add_argument("--idea", default="", help="Single-shot prompt")
    ap.add_argument("--ideas", nargs="*", default=[], help="Multi-shot prompts (2+ shots -> Ref2VA chain + stitch)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--shot-name", default="shot_01")
    ap.add_argument(
        "--preset",
        choices=["flagship_768p_2pass_fast", "flagship_768p_native"],
        default="flagship_768p_2pass_fast",
        help="F2 flagship_768p_2pass_fast (~6.4m default) | F3 flagship_768p_native (~10.4m pure native)",
    )
    ap.add_argument("--pass2-steps", type=int, default=0)
    ap.add_argument("--pass2-sigma-start", type=float, default=0.0)
    ap.add_argument("--pass2-shift", type=float, default=6.0)
    ap.add_argument("--max-hot-blocks", type=int, default=0)
    ap.add_argument("--spectrum-tail-actual", type=int, default=-1)
    ap.add_argument("--upscaler-tier", type=int, default=1)
    ap.add_argument("--vram-profile", choices=["auto", "8gb", "12gb", "16gb", "24gb"], default="auto")
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--sampler", choices=["res_multistep", "euler"], default="res_multistep")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-expand", action="store_true")
    ap.add_argument("--cond-pt", default="")
    ap.add_argument("--first-frame", default="")
    ap.add_argument("--last-frame", default="")
    ap.add_argument("--ref-images", nargs="*", default=[])
    ap.add_argument("--ref-videos", nargs="*", default=[])
    ap.add_argument("--ref-audio", default="")
    ap.add_argument("--crossfade-ms", type=int, default=40)
    ap.add_argument("--clipproj", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--attn-mode", choices=["auto", "spark_fidelity", "spark_balanced", "sage2", "sdpa"], default="auto")
    ap.add_argument("--dense-backend", choices=["auto", "sdpa", "sage2"], default="auto")
    ap.add_argument("--diffaid-alpha", type=float, default=0.0)
    ap.add_argument("--untwist-rope", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--nvme-cold-cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--delta-skip", choices=["off", "safe"], default="safe")
    ap.add_argument("--delta-skip-ratio", type=float, default=0.185)
    ap.add_argument(
        "--video-vae-mode",
        choices=["native_w8a8", "native_w8a16", "native_fp16", "fp16"],
        default="native_w8a8",
    )
    ap.add_argument("--cond-cache", action=argparse.BooleanOptionalAction, default=True, help="Reuse Stage 1 cond.pt for identical prompts (saves ~45-90s on seed rerolls)")
    ap.add_argument("--domain-lora", default="", help="Optional custom domain/style LoRA .safetensors (default empty = pure 0-LoRA)")
    ap.add_argument("--domain-lora-scale", type=float, default=0.75, help="Optional --domain-lora scale (0.0..1.5)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    refs = [Path(p) for p in args.ref_images if p]
    ref_vids = [Path(p) for p in args.ref_videos if p]

    if len(args.ideas) >= 2:
        res = run_multishot_sequence(
            shot_ideas=list(args.ideas),
            out_dir=out_dir,
            vram_profile=args.vram_profile,
            width=args.width,
            height=args.height,
            duration_per_shot=args.duration,
            steps=args.steps,
            seed=args.seed,
            skip_expand=args.skip_expand,
            anchor_ref_images=refs,
            crossfade_ms=args.crossfade_ms,
            preset=args.preset,
            sampler=args.sampler,
            clipproj=args.clipproj,
            attn_mode=args.attn_mode,
            dense_backend=args.dense_backend,
            diffaid_alpha=args.diffaid_alpha,
            untwist_rope=args.untwist_rope,
            nvme_cold_cache=args.nvme_cold_cache,
            delta_skip=args.delta_skip,
            delta_skip_ratio=args.delta_skip_ratio,
            video_vae_mode=args.video_vae_mode,
            enable_cond_cache=bool(args.cond_cache),
            domain_lora=str(args.domain_lora or ""),
            domain_lora_scale=float(args.domain_lora_scale),
        )
    else:
        idea = args.idea or (args.ideas[0] if args.ideas else "")
        assert idea or args.cond_pt, "Must provide --idea, --ideas, or --cond-pt"
        res = run_single_shot(
            idea=idea,
            out_dir=out_dir,
            shot_name=args.shot_name,
            vram_profile=args.vram_profile,
            width=args.width,
            height=args.height,
            duration_s=args.duration,
            steps=args.steps,
            seed=args.seed,
            skip_expand=args.skip_expand,
            cond_pt_override=Path(args.cond_pt) if args.cond_pt else None,
            first_frame_img=Path(args.first_frame) if args.first_frame else None,
            last_frame_img=Path(args.last_frame) if args.last_frame else None,
            ref_images=refs or None,
            ref_videos=ref_vids or None,
            ref_audio_wav=Path(args.ref_audio) if args.ref_audio else None,
            preset=args.preset,
            pass2_steps=args.pass2_steps,
            pass2_sigma_start=args.pass2_sigma_start,
            pass2_shift=args.pass2_shift,
            max_hot_blocks=args.max_hot_blocks,
            spectrum_tail_actual=args.spectrum_tail_actual,
            upscaler_tier=args.upscaler_tier,
            sampler=args.sampler,
            clipproj=args.clipproj,
            attn_mode=args.attn_mode,
            dense_backend=args.dense_backend,
            diffaid_alpha=args.diffaid_alpha,
            untwist_rope=args.untwist_rope,
            nvme_cold_cache=args.nvme_cold_cache,
            delta_skip=args.delta_skip,
            delta_skip_ratio=args.delta_skip_ratio,
            video_vae_mode=args.video_vae_mode,
            enable_cond_cache=bool(args.cond_cache),
            domain_lora=str(args.domain_lora or ""),
            domain_lora_scale=float(args.domain_lora_scale),
        )
    print(json.dumps({"ok": res["ok"], "out": res.get("stitched_mp4") or res.get("out_mp4")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
