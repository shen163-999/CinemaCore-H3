# -*- coding: utf-8 -*-
"""Stage 2 Isolated Subprocess: 50-Block Zero-Copy Dual-Stream Async MiniMax-H3 DiT Worker.

Strictly obeys every CinemaCore_H3_Unified Phase 3 & Phase 4 engineering invariant:
  1. Zero ComfyUI, zero LoRA, zero persistent mmap, zero full-cold pin_memory().
  2. Empirical H3 (W, H, T) activation curve -> dynamic Hot/Cold VRAM partition with
     tail_blocks=[46, 47, 48, 49], long_clip_frame_threshold=240, and 8GB strict CUDA cap
     (`torch.cuda.set_per_process_memory_fraction`).
  3. 50-layer single-stream inference via `DualStreamAsyncStreamer(..., block_attr="blocks",
     install_hook=False).run_blocks_streaming(...)` with static 512 MiB-class CPU pinned ring
     buffer + GPU dual Ping-Pong staging arenas and 4-step CUDA Event sync.
  4. Exact MiniMax-H3 Dual Shifted Flow-Matching Euler ODE (`sigma_shift_video=12.0`,
     `sigma_shift_audio=3.0`), precomputed TokenRefiner conditioning, FL2VA keyframes, and
     DopeRef multi-shot multimodal reference blocks (`ref_img` / `ref_audio`).
  5. Phase 4 optional micro-commander (`--skip-mode off|conservative`): STRICTLY DEFAULT `off`!
  6. Built-in 1Hz NVML + psutil watchdog recording VRAM, RSS, and Windows commit/pagefile delta.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.async_streamer import DualStreamAsyncStreamer
from runtime_h3.delta_block_skipper import DeltaBlockSkipper
from runtime_h3.dynamic_loader import (
    adjust_block_bytes_for_lora,
    attach_h3_lora_dynamic,
    inspect_ltx_v2_header,
    load_h3_dynamic,
    set_h3_lora_scale,
)
from runtime_h3.h3_model import (
    AUDIO_COND_TIMESTEP,
    FRAME_PER_TOKEN,
    FRAME_RESCALE,
    SAGE2_MAX_SAFE_TOKENS,
    VISUAL_COND_TIMESTEP,
    MiniMaxH3DiT,
    PackedLayout,
    pack_audio,
    pad_to_patch_size,
    patchify_video,
    time_shift_sigma,
)
from runtime_h3.latent_upscaler_h3 import DEFAULT_UPSCALER_2D, upscale_h3_latent_2d_oneshot
from runtime_h3.sol3_sparse_h3 import Sol3SparseController
from runtime_h3.spark_h3_attn import SparkH3SparseController, is_spark_h3_available
from runtime_h3.spectrum_forecaster import SpectrumTargetForecaster
from runtime_h3.veda_sparse_h3 import VedaSparseController, resolve_predictor_path
from runtime_h3.vram_budget import apply_vram_profile_and_partition, probe_hybrid_clean_dgpu

DEFAULT_FLAGSHIP_CKPT = H3_ROOT / "models" / "minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors"
DEFAULT_FAST_CKPT = H3_ROOT / "models" / "minimax_h3_doperef_fast_w4a8_b25w8.safetensors"
DEFAULT_HYBRID_CKPT = H3_ROOT / "models" / "minimax_h3_doperef_hybrid_w4a8_w8a16.safetensors"
DEFAULT_W4A8_CKPT = H3_ROOT / "models" / "minimax_h3_doperef_svd_w4a8.safetensors"
DEFAULT_CKPT = (
    DEFAULT_FLAGSHIP_CKPT
    if DEFAULT_FLAGSHIP_CKPT.is_file()
    else (
        DEFAULT_FAST_CKPT
        if DEFAULT_FAST_CKPT.is_file()
        else (DEFAULT_HYBRID_CKPT if DEFAULT_HYBRID_CKPT.is_file() else DEFAULT_W4A8_CKPT)
    )
)


def duration_to_latent_grid(duration_s: float, fps: int = 24) -> Tuple[int, int, int]:
    """Compute exact official MiniMax-H3 `17k + 5` frame grid (latent_t = 5k + 2).

    Why `17k + 5`?
      - 5.2s -> 124 frames (latent_t=37) -> zero VideoVAE padding AND Veda `16x9_t37` exact=True!
      - 10.1s -> 243 frames (latent_t=72) -> zero VideoVAE padding AND Veda `16x9_t72` exact=True!
      - 14.4s -> 345 frames (latent_t=102) -> zero VideoVAE padding AND Veda `16x9_t102` exact=True!
    """
    target_frames = max(22, int(round(float(duration_s) * fps)))
    k = max(1, int(math.ceil((target_frames - 5) / 17.0)))
    actual_frames = 17 * k + 5
    latent_t = 5 * k + 2
    audio_t = max(40, int(round(actual_frames * 40.0 / float(fps))))
    return int(latent_t), int(actual_frames), int(audio_t)


def resolve_adaptive_attn_mode(
    requested_mode: str,
    seq_len: int,
    requested_dense: str = "auto",
) -> Tuple[str, str]:
    """Blackwell SM120 adaptive attention routing + 145k FP8 PV snow-noise hard guardrail.

    Returns `(effective_attn_mode, effective_dense_backend)`:
      - `requested_dense="auto"` (Phase H default): uses fast NHD `SageAttention2++` for
        dense calls (Steps 0, 1, penultimate step, and Block 0) whenever `seq_len < 145000`,
        while the final denoising step ALWAYS forces lossless `BF16 SDPA`.
      - `requested_dense="sdpa"`: forces lossless `BF16 SDPA` on ALL dense calls.
      - `seq_len >= 145000`: ALWAYS forces `sdpa` (strict Blackwell FP8 PV guardrail).
    """
    mode = str(requested_mode or "auto").lower()
    req_d = str(requested_dense or "auto").lower()
    spark_ok = is_spark_h3_available()
    sage_ok = False
    try:
        import importlib.util as _iu

        sage_ok = _iu.find_spec("sageattention") is not None
    except Exception:
        sage_ok = False
    if seq_len >= SAGE2_MAX_SAFE_TOKENS:
        if mode in ("auto", "sage2"):
            return ("spark_fidelity" if spark_ok else "sdpa"), "sdpa"
        if mode in ("spark_fidelity", "spark_balanced") and not spark_ok:
            return "sdpa", "sdpa"
        return mode, "sdpa"

    safe_dense = "sdpa" if (req_d == "sdpa" or not sage_ok) else "sage2"
    if mode in ("spark_fidelity", "spark_balanced"):
        if spark_ok:
            return mode, safe_dense
        return safe_dense, safe_dense
    if mode == "auto":
        if seq_len <= 24000:
            return safe_dense, safe_dense
        if spark_ok:
            return "spark_fidelity", safe_dense
        return safe_dense, safe_dense
    if mode == "sage2":
        return ("sage2", "sage2") if sage_ok else ("sdpa", "sdpa")
    if mode == "sdpa":
        return "sdpa", "sdpa"
    return mode, safe_dense


def build_pass2_low_sigma_schedule(
    pass2_steps: int = 4,
    sigma_start: float = 0.58,
    shift: float = 6.0,
) -> List[float]:
    """Build dedicated low-noise shift=6.0 refinement sigma table starting directly at `sigma_start` (supports 2..6 steps)."""
    n = max(2, min(6, int(pass2_steps)))
    s0 = max(0.25, min(0.75, float(sigma_start)))
    if n == 2 and abs(s0 - 0.45) < 1e-4 and abs(float(shift) - 6.0) < 1e-4:
        return [0.45, 0.22, 0.0]
    if n == 4 and abs(s0 - 0.58) < 1e-4 and abs(float(shift) - 6.0) < 1e-4:
        return [0.58, 0.44, 0.27, 0.11, 0.0]
    if n == 4 and abs(s0 - 0.60) < 1e-4 and abs(float(shift) - 6.0) < 1e-4:
        return [0.60, 0.48, 0.30, 0.12, 0.0]
    # General smooth low-noise refinement grid anchored at sigma_start with shift-weighted deceleration toward 0.0
    sh = max(1.0, float(shift))
    u0 = s0 / max(sh - (sh - 1.0) * s0, 1e-6)
    sigmas = []
    for i in range(n):
        frac = 1.0 - i / float(n)
        u = u0 * (frac ** 1.22)
        sig = float(time_shift_sigma(u, 1.0, sh))
        sigmas.append(round(sig, 4))
    sigmas[0] = round(s0, 4)
    sigmas.append(0.0)
    return sigmas


def estimate_h3_activation_peak_gib(
    total_tokens: int,
    *,
    profile: str = "12gb",
    q_chunk_tokens: int = 8192,
    attn_mode: str = "sage2",
    use_veda: bool = False,
) -> float:
    """Empirically calibrated SM120 reserved activation peak across total_tokens (including refs & continuum frames)."""
    am = str(attn_mode or "sage2").lower()
    if use_veda or am == "veda":
        base = 2.05 + 0.068 * (float(total_tokens) / 1000.0)
    elif am == "sol3":
        # Sol3 caches ~1.04 GiB persistent workspace + active head_chunk scratch
        base = 2.35 + 0.072 * (float(total_tokens) / 1000.0)
    else:
        # Sage2++ NHD zero-transpose + single pre-allocated QKV workspace
        base = 1.55 + 0.056 * (float(total_tokens) / 1000.0)
    if q_chunk_tokens <= 2048:
        base *= 0.88
    elif q_chunk_tokens <= 4096:
        base *= 0.93
    return round(max(2.00, base), 3)


def _res_multistep_update(
    x: torch.Tensor,
    vel: torch.Tensor,
    sigma: float,
    sigma_next: float,
    sigma_prev: Optional[float],
    old_x0: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 2nd-order exponential integrator (`res_multistep`) for Flow-Matching CONST.

    Model returns `vel = eps - x0`, so clean estimate `x0 = x - sigma * vel`.
    In log-sigma coordinates `t = -log(sigma)`, `dx/dt = -x + x0(t)` integrates analytically:
      - Step 0 or final step (`sigma_next == 0`): exact 1st-order `exp(-h)*x + (1 - exp(-h))*x0`
      - Interior steps: 2nd-order Adams-Bashforth exponential extrapolation using `(x0 - old_x0) / h_prev`
    """
    x_f = x.float()
    x0 = x_f - float(sigma) * vel.float()
    if sigma_next <= 1e-7:
        return x0, x0
    if old_x0 is None or sigma_prev is None or sigma_prev <= sigma + 1e-7:
        ratio = float(sigma_next) / max(float(sigma), 1e-7)
        x_next = ratio * x_f + (1.0 - ratio) * x0
        return x_next, x0
    h = -math.log(max(float(sigma_next), 1e-7)) - (-math.log(max(float(sigma), 1e-7)))
    h_prev = -math.log(max(float(sigma), 1e-7)) - (-math.log(max(float(sigma_prev), 1e-7)))
    exp_neg_h = math.exp(-h)
    phi1_h = -math.expm1(-h)  # = 1 - exp(-h)
    # Exact 2nd-order coefficient (clamped softly if extreme step jump near shift=12 tail)
    b2 = (h - phi1_h) / max(h_prev, 1e-6)
    b2 = min(b2, 1.5 * phi1_h)
    x_next = exp_neg_h * x_f + phi1_h * x0 + b2 * (x0 - old_x0)
    return x_next, x0


def _build_infer_schedule(infer_mode: str, steps_override: int) -> Tuple[int, bool, List[Dict[str, Any]]]:
    """Return `(steps, need_lora=False, per_step_plan)` for 0-LoRA pure flagship inference."""
    steps = int(steps_override) if int(steps_override) > 0 else 18
    plan = []
    for i in range(steps):
        # Phase K anti-wax tiered dense protection (100% 0-LoRA):
        # - First 2 steps (0, 1) & final 2 steps (steps-2, steps-1): 100% DENSE
        # - Final step (steps-1): ALWAYS lossless BF16 SDPA tail polish!
        # - Middle steps 2..steps-3: Spark-H3 sparse on SM120 (or lossless SDPA/Sage2++ on RTX 30/40)
        plan.append({
            "lora_scale": 0.0,
            "force_dense": bool(i < 2 or i >= steps - 2),
            "force_sdpa_tail": bool(i == steps - 1),
            "veda_sparsity": None,
            "use_base_ctx": True,
        })
    return steps, False, plan


class TelemetryWatchdog:
    """1Hz NVML + psutil watchdog recording VRAM, RSS, and Windows commit bytes."""

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, float]] = []
        self._proc = psutil.Process(os.getpid())
        self._t0 = time.perf_counter()
        self._init_commit_gib = 0.0
        self._nvml_handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None
            self._nvml_handle = None

    def _snapshot(self) -> Dict[str, float]:
        mi = self._proc.memory_info()
        rss_gib = mi.rss / (1024 ** 3)
        commit_gib = getattr(mi, "private", getattr(mi, "vms", mi.rss)) / (1024 ** 3)
        swap_used_gib = psutil.swap_memory().used / (1024 ** 3)
        torch_alloc = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        torch_res = torch.cuda.memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        nvml_used = 0.0
        gpu_temp_c = 0.0
        gpu_power_w = 0.0
        gpu_clock_mhz = 0.0
        if self._nvml_handle is not None:
            try:
                nvml_used = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).used / (1024 ** 3)
            except Exception:
                pass
            try:
                gpu_temp_c = float(self._nvml.nvmlDeviceGetTemperature(self._nvml_handle, self._nvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                gpu_power_w = float(self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle)) / 1000.0
            except Exception:
                pass
            try:
                gpu_clock_mhz = float(self._nvml.nvmlDeviceGetClockInfo(self._nvml_handle, self._nvml.NVML_CLOCK_GRAPHICS))
            except Exception:
                pass
        return {
            "t_s": round(time.perf_counter() - self._t0, 2),
            "torch_alloc_gib": round(torch_alloc, 3),
            "torch_reserved_gib": round(torch_res, 3),
            "nvml_used_gib": round(nvml_used, 3),
            "gpu_temp_c": round(gpu_temp_c, 1),
            "gpu_power_w": round(gpu_power_w, 1),
            "gpu_clock_mhz": round(gpu_clock_mhz, 1),
            "rss_gib": round(rss_gib, 3),
            "commit_gib": round(commit_gib, 3),
            "swap_used_gib": round(swap_used_gib, 3),
        }

    def start(self) -> None:
        self._t0 = time.perf_counter()
        s0 = self._snapshot()
        self._init_commit_gib = s0["commit_gib"]
        self._init_swap_gib = s0["swap_used_gib"]
        self.samples.append(s0)

        def _loop() -> None:
            while not self._stop.wait(self.interval_s):
                self.samples.append(self._snapshot())

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.samples.append(self._snapshot())
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        peak_alloc = max(s["torch_alloc_gib"] for s in self.samples)
        peak_res = max(s["torch_reserved_gib"] for s in self.samples)
        peak_nvml = max(s["nvml_used_gib"] for s in self.samples)
        peak_rss = max(s["rss_gib"] for s in self.samples)
        peak_commit = max(s["commit_gib"] for s in self.samples)
        peak_swap_delta = max(s["swap_used_gib"] - self._init_swap_gib for s in self.samples)
        return {
            "sample_count": len(self.samples),
            "peak_torch_alloc_gib": round(peak_alloc, 3),
            "peak_torch_reserved_gib": round(peak_res, 3),
            "peak_nvml_used_gib": round(peak_nvml, 3),
            "peak_rss_gib": round(peak_rss, 3),
            "peak_commit_gib": round(peak_commit, 3),
            "peak_swap_delta_gib": round(peak_swap_delta, 3),
            "gpu_temp_peak_c": round(max((s.get("gpu_temp_c", 0.0) for s in self.samples), default=0.0), 1),
            "gpu_power_mean_w": round(sum(s.get("gpu_power_w", 0.0) for s in self.samples) / max(1, len(self.samples)), 1),
            "gpu_clock_mean_mhz": round(sum(s.get("gpu_clock_mhz", 0.0) for s in self.samples) / max(1, len(self.samples)), 1),
            "samples_1hz": self.samples,
        }


def _resize_keyframe_latent_spatial(z: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Proportionally resize 5D keyframe latent `[1, 24, T, H, W]` when Stage 2A runs at 544p vs 768p target."""
    if int(z.shape[3]) == int(target_h) and int(z.shape[4]) == int(target_w):
        return z
    b, c, t, h, w = z.shape
    z2d = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    z2d = torch.nn.functional.interpolate(z2d, size=(int(target_h), int(target_w)), mode="bilinear", align_corners=False)
    return z2d.reshape(b, t, c, int(target_h), int(target_w)).permute(0, 2, 1, 3, 4).contiguous()


def _build_payload_from_files(
    *,
    first_frame_pt: Optional[Path],
    last_frame_pt: Optional[Path],
    ref_image_pts: List[Path],
    ref_video_pts: Optional[List[Path]] = None,
    ref_audio_pt: Optional[Path],
    continuum_tail_pt: Optional[Path] = None,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    text_token_tags: Optional[torch.Tensor],
    seed: int,
) -> Dict[str, Any]:
    """Assemble official FL2VA keyframes + DopeRef multimodal refs (images/videos/audio) + Continuum tail latents."""
    keyframes: List[Dict[str, Any]] = []
    refs: List[Dict[str, Any]] = []
    cond_v_rows: List[torch.Tensor] = []
    cond_a_rows: List[torch.Tensor] = []

    vis_aug = VISUAL_COND_TIMESTEP
    aud_aug = AUDIO_COND_TIMESTEP

    def _apply_noise_aug(t: torch.Tensor, aug: float, s_off: int) -> torch.Tensor:
        if aug >= 1.0:
            return t
        g = torch.Generator("cpu").manual_seed(seed + s_off)
        noise = torch.randn(t.shape, generator=g, dtype=torch.float32)
        return aug * t.float() + (1.0 - aug) * noise

    # 1. FL2VA Keyframes (resolved_frame_index in video frames: 0 for first, last frame for last)
    if first_frame_pt and first_frame_pt.is_file():
        d = torch.load(str(first_frame_pt), map_location="cpu", weights_only=False)
        z0 = _resize_keyframe_latent_spatial(d["latent"].float(), lat_h, lat_w)
        z0 = pad_to_patch_size(z0, (1, 2, 2))
        keyframes.append({"resolved_frame_index": 0, "latent": z0})
        cond_v_rows.append(patchify_video(_apply_noise_aug(z0, vis_aug, 101), (1, 2, 2)))

    if last_frame_pt and last_frame_pt.is_file():
        d = torch.load(str(last_frame_pt), map_location="cpu", weights_only=False)
        z1 = _resize_keyframe_latent_spatial(d["latent"].float(), lat_h, lat_w)
        z1 = pad_to_patch_size(z1, (1, 2, 2))
        last_f_idx = max(0, int(sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t - 1))))
        keyframes.append({"resolved_frame_index": last_f_idx, "latent": z1})
        cond_v_rows.append(patchify_video(_apply_noise_aug(z1, vis_aug, 102), (1, 2, 2)))

    # 1b. Continuum Tier-2 Native Masked AV Latent Overlap Anchor (ZERO PNG re-encoding loss, preserve_rope=True!)
    if continuum_tail_pt and continuum_tail_pt.is_file():
        cd = torch.load(str(continuum_tail_pt), map_location="cpu", weights_only=False)
        if cd.get("boundary_kf_latent") is not None and not first_frame_pt:
            zkf = _resize_keyframe_latent_spatial(cd["boundary_kf_latent"].float(), lat_h, lat_w)
            zkf = pad_to_patch_size(zkf, (1, 2, 2))
            kf_entry: Dict[str, Any] = {"resolved_frame_index": 0, "latent": zkf}
            cond_v_rows.append(patchify_video(_apply_noise_aug(zkf, vis_aug, 111), (1, 2, 2)))
            if cd.get("boundary_kf_audio_latent") is not None:
                za_kf = cd["boundary_kf_audio_latent"].float()
                kf_entry["audio_latent"] = za_kf
                cond_a_rows.append(pack_audio(_apply_noise_aug(za_kf, aud_aug, 112)))
            keyframes.append(kf_entry)
        if cd.get("overlap_video_latent") is not None:
            zov = _resize_keyframe_latent_spatial(cd["overlap_video_latent"].float(), lat_h, lat_w)
            zov = pad_to_patch_size(zov, (1, 2, 2))
            zov_a = cd.get("overlap_audio_latent")
            has_a = zov_a is not None
            rt = int(zov_a.shape[-1]) if has_a else 0
            refs.append({
                "kind": "video_audio" if has_a else "video",
                "latent_t": int(zov.shape[2]),
                "latent_h": int(zov.shape[3]),
                "latent_w": int(zov.shape[4]),
                "ref_audio_t": rt,
                "preserve_rope": True,  # Strictly exempt from Untwisting-RoPE!
            })
            if has_a:
                cond_a_rows.append(pack_audio(_apply_noise_aug(zov_a.float(), aud_aug, 113)))
            cond_v_rows.append(patchify_video(_apply_noise_aug(zov, vis_aug, 114), (1, 2, 2)))

    # 2. DopeRef Multimodal Reference Images (Tier 1 immutable anchors; static images get Untwisting-RoPE unless preserve_rope=True)
    for idx, rp in enumerate(ref_image_pts):
        if rp and rp.is_file():
            d = torch.load(str(rp), map_location="cpu", weights_only=False)
            zr = pad_to_patch_size(d["latent"].float(), (1, 2, 2))
            refs.append({
                "kind": "image",
                "latent_h": int(zr.shape[3]),
                "latent_w": int(zr.shape[4]),
                "latent": zr,
                "preserve_rope": bool(d.get("preserve_rope", False)),
            })
            cond_v_rows.append(patchify_video(_apply_noise_aug(zr, vis_aug, 200 + idx), (1, 2, 2)))

    # 2b. Bug #5: External --ref-video action/camera reference blocks (100% exempt from Untwisting-RoPE!)
    for idx, rvp in enumerate(ref_video_pts or ()):
        if rvp and rvp.is_file():
            d = torch.load(str(rvp), map_location="cpu", weights_only=False)
            zv = pad_to_patch_size(d["latent"].float(), (1, 2, 2))
            za = d.get("audio_latent")
            rt = int(za.shape[-1]) if za is not None else 0
            refs.append({
                "kind": "video_audio" if rt > 0 else "video",
                "latent_t": int(zv.shape[2]),
                "latent_h": int(zv.shape[3]),
                "latent_w": int(zv.shape[4]),
                "ref_audio_t": rt,
                "preserve_rope": True,
            })
            if rt > 0 and za is not None:
                cond_a_rows.append(pack_audio(_apply_noise_aug(za.float(), aud_aug, 250 + idx)))
            cond_v_rows.append(patchify_video(_apply_noise_aug(zv, vis_aug, 260 + idx), (1, 2, 2)))

    # 3. Optional DopeRef Reference Audio (voiceprint anchoring across shots!)
    if ref_audio_pt and ref_audio_pt.is_file():
        d = torch.load(str(ref_audio_pt), map_location="cpu", weights_only=False)
        za = d["audio_latent"].float()  # [1, 32, 2, T_ref]
        refs.append({"kind": "audio", "ref_audio_t": int(za.shape[-1]), "audio_latent": za, "preserve_rope": True})
        cond_a_rows.append(pack_audio(_apply_noise_aug(za, aud_aug, 301)))

    payload: Dict[str, Any] = {
        "keyframes": keyframes or None,
        "refs": refs or None,
        "cond_video_rows": torch.cat(cond_v_rows, dim=0) if cond_v_rows else None,
        "cond_audio_rows": torch.cat(cond_a_rows, dim=0) if cond_a_rows else None,
        "text_token_tags": text_token_tags,
        "visual_cond_noise_aug": vis_aug,
        "audio_cond_noise_aug": aud_aug,
    }
    return payload


def run_stage2_dit(args: argparse.Namespace) -> Dict[str, Any]:
    t_total = time.perf_counter()
    wd = TelemetryWatchdog(interval_s=1.0)
    wd.start()

    ckpt_path = Path(args.ckpt)
    cond_pt = Path(args.cond_pt)
    if not cond_pt.is_file():
        raise FileNotFoundError(f"Stage 1 conditioning cache not found: {cond_pt}")
    cond_doc = torch.load(str(cond_pt), map_location="cpu", weights_only=False)
    context_cpu = cond_doc["cond"].to(torch.bfloat16)  # [1, S_txt, 5120]
    text_tags = cond_doc.get("token_tags")

    preset = str(getattr(args, "preset", "flagship_768p_2pass_fast") or "flagship_768p_2pass_fast").lower()
    if preset in ("flagship_768p_full", "native_768p"):
        preset = "flagship_768p_native"
    elif preset not in ("flagship_768p_2pass_fast", "flagship_768p_native"):
        preset = "flagship_768p_2pass_fast"

    width, height = int(args.width), int(args.height)
    is_two_pass = (preset == "flagship_768p_2pass_fast") and width >= 1280 and height >= 704
    is_progressive = False

    assert width % 32 == 0 and height % 32 == 0, f"Width/Height must be multiples of 32, got {width}x{height}"
    lat_w_hi = width // 16
    lat_h_hi = height // 16
    low_w, low_h = 960, 544
    lat_w_lo, lat_h_lo = low_w // 16, low_h // 16
    latent_t, num_frames, audio_t = duration_to_latent_grid(args.duration, fps=24)

    first_fp = Path(args.first_frame_pt) if args.first_frame_pt else None
    last_fp = Path(args.last_frame_pt) if args.last_frame_pt else None
    ref_img_ps = [Path(p) for p in args.ref_image_pts if p]
    ref_vid_ps = [Path(p) for p in getattr(args, "ref_video_pts", []) if p]
    ref_aud_p = Path(args.ref_audio_pt) if args.ref_audio_pt else None
    cont_tail_p = Path(args.continuum_tail_pt) if getattr(args, "continuum_tail_pt", "") else None

    payload_hi = _build_payload_from_files(
        first_frame_pt=first_fp,
        last_frame_pt=last_fp,
        ref_image_pts=ref_img_ps,
        ref_video_pts=ref_vid_ps,
        ref_audio_pt=ref_aud_p,
        continuum_tail_pt=cont_tail_p,
        latent_t=latent_t,
        lat_h=lat_h_hi,
        lat_w=lat_w_hi,
        text_token_tags=text_tags,
        seed=int(args.seed),
    )
    layout_hi = PackedLayout(
        int(context_cpu.shape[1]),
        latent_t,
        lat_h_hi,
        lat_w_hi,
        audio_t,
        keyframes=payload_hi.get("keyframes"),
        refs=payload_hi.get("refs"),
    )
    payload_hi["layout"] = layout_hi

    if is_progressive or is_two_pass:
        payload_lo = _build_payload_from_files(
            first_frame_pt=first_fp,
            last_frame_pt=last_fp,
            ref_image_pts=ref_img_ps,
            ref_video_pts=ref_vid_ps,
            ref_audio_pt=ref_aud_p,
            continuum_tail_pt=cont_tail_p,
            latent_t=latent_t,
            lat_h=lat_h_lo,
            lat_w=lat_w_lo,
            text_token_tags=text_tags,
            seed=int(args.seed),
        )
        layout_lo = PackedLayout(
            int(context_cpu.shape[1]),
            latent_t,
            lat_h_lo,
            lat_w_lo,
            audio_t,
            keyframes=payload_lo.get("keyframes"),
            refs=payload_lo.get("refs"),
        )
        payload_lo["layout"] = layout_lo
        cur_payload, cur_layout = payload_lo, layout_lo
        cur_lat_h, cur_lat_w = lat_h_lo, lat_w_lo
    else:
        payload_lo, layout_lo = None, None
        cur_payload, cur_layout = payload_hi, layout_hi
        cur_lat_h, cur_lat_w = lat_h_hi, lat_w_hi

    # Resolve adaptive SM120 attention mode:
    # - 2-pass presets run Pass 1 at 544p (Sage2++) and Pass 2 at 768p (`spark_fidelity` when active, else Sage2++/BF16 SDPA).
    # - `flagship_768p_native` prefers `spark_fidelity` (when active) else `sol3` SM120 sparse mid-steps!
    if is_two_pass and args.attn_mode == "auto":
        if is_spark_h3_available():
            eff_attn_hi, eff_dense_hi = resolve_adaptive_attn_mode("spark_fidelity", layout_hi.seq_len, args.dense_backend)
        else:
            eff_attn_hi, eff_dense_hi = ("sage2", "sage2") if layout_hi.seq_len < SAGE2_MAX_SAFE_TOKENS else ("sdpa", "sdpa")
    else:
        eff_attn_hi, eff_dense_hi = resolve_adaptive_attn_mode(args.attn_mode, layout_hi.seq_len, args.dense_backend)
        if args.attn_mode in ("sol3", "veda", "sdpa"):
            req_d = str(args.dense_backend or "auto").lower()
            eff_dense_hi = "sdpa" if (req_d == "sdpa" or layout_hi.seq_len >= SAGE2_MAX_SAFE_TOKENS) else "sage2"

    def _chunk_policy(seq_l: int) -> Tuple[int, int]:
        if args.vram_profile == "8gb":
            return (2048 if num_frames >= 300 else 4096), 4096
        if seq_l <= 22000:
            return 8192, 8192
        if seq_l <= 80000:
            return 8192, 4096
        return 4096, 4096

    q_chunk_hi, mlp_chunk_hi = _chunk_policy(layout_hi.seq_len)
    q_chunk, mlp_chunk = _chunk_policy(cur_layout.seq_len)

    # 0. Resolve inference mode & per-step LoRA / attention schedule BEFORE partitioning!
    # Phase F presets (when --steps 0 under native_pure_spectrum):
    #   - draft_544p / flagship_768p_2pass_ultra / flagship_768p_2pass_fast: 16 steps (Pass 1)
    #   - flagship_768p_native: 18 steps (13 actual / 5 forecast)
    eff_steps_override = int(args.steps)
    if eff_steps_override <= 0:
        eff_steps_override = 16 if preset == "flagship_768p_2pass_fast" else 18
    steps, need_lora, step_plan = _build_infer_schedule("native_pure_spectrum", eff_steps_override)
    handoff_step = -1
    lora_path: Optional[Path] = None
    domain_lora_arg = str(getattr(args, "domain_lora", "") or "").strip()
    domain_lora_scale = max(0.0, min(1.5, float(getattr(args, "domain_lora_scale", 0.75) or 0.75)))
    if domain_lora_arg:
        cand_lora = Path(domain_lora_arg)
        if cand_lora.is_file() and domain_lora_scale > 0.0:
            lora_path = cand_lora
            need_lora = True
            for sp_item in step_plan:
                sp_item["lora_scale"] = domain_lora_scale
        else:
            print(f"[Stage2-H3] WARNING: --domain-lora ignored (missing file or zero scale): {domain_lora_arg}", flush=True)

    # 1. Zero-RAM header scan -> dynamic Hot/Cold partition BEFORE reading weights!
    # Bug #4 fix: strictly cap hot_blocks <= 4 under NVMe Direct I/O -> peak_nvml_used_gib <= 10.5 GiB!
    hdr = inspect_ltx_v2_header(ckpt_path, block_prefix="blocks", allow_unprefixed=True)
    eff_block_bytes = hdr["block_bytes"]
    eff_non_block_mib = hdr["non_block_mib"]
    if lora_path is not None:
        eff_block_bytes, eff_non_block_mib = adjust_block_bytes_for_lora(
            eff_block_bytes, eff_non_block_mib, lora_path, fp8_compact=True
        )
    est_act_gib = estimate_h3_activation_peak_gib(
        layout_hi.seq_len,
        profile=args.vram_profile,
        q_chunk_tokens=q_chunk_hi,
        attn_mode=eff_attn_hi,
        use_veda=(eff_attn_hi == "veda"),
    )
    use_nvme_cache = bool(args.nvme_cold_cache) and (args.vram_profile != "8gb")
    eff_safety = 1.05 if args.vram_profile != "8gb" else 1.20
    user_hot_override = int(getattr(args, "max_hot_blocks", 0) or 0)
    num_probe = 2
    # Detect Hybrid / whitelist clean dGPU mode & total VRAM BEFORE CUDA ctx init
    hybrid_clean_dgpu = False
    idle_nvml_used_gib = -1.0
    nvml_tot_gib = 0.0
    if args.vram_profile != "8gb":
        hybrid_clean_dgpu, idle_nvml_used_gib, _, nvml_tot_gib = probe_hybrid_clean_dgpu(desktop_thresh_gib=0.80)
    eff_tier = args.vram_profile
    if eff_tier == "auto":
        if nvml_tot_gib >= 22.0:
            eff_tier = "24gb"
        elif nvml_tot_gib >= 15.0:
            eff_tier = "16gb"
        elif nvml_tot_gib >= 10.5 or nvml_tot_gib <= 0.0:
            eff_tier = "12gb"
        else:
            eff_tier = "8gb"

    if use_nvme_cache:
        if eff_tier == "24gb":
            # 24GB+ GPUs: keep all 50 blocks 100% resident in VRAM (0 cold streaming!)
            max_hot_blk = user_hot_override if user_hot_override > 0 else 50
            max_hot_gib = 16.0
            num_probe = 3
            tail_prio = [25, 49, 48, 47, 46]
        elif eff_tier == "16gb":
            # 16GB GPUs: hold ~24-26 hot blocks in VRAM (~7.8G), halving NVMe streaming!
            max_hot_blk = user_hot_override if user_hot_override > 0 else 26
            max_hot_gib = 8.20
            num_probe = 3
            tail_prio = [25, 49, 48, 47, 46]
        elif (not is_two_pass) and eff_attn_hi in ("spark_fidelity", "spark_balanced"):
            # Spark-H3 has no 1.04 GiB Sol3 workspace -> Hybrid Clean dGPU safely unlocks 7-hot [0, 1, 2, 25, 47, 48, 49]!
            default_sparse_hot = 7 if hybrid_clean_dgpu else 3
            max_hot_blk = user_hot_override if user_hot_override > 0 else default_sparse_hot
            if max_hot_blk <= 3:
                max_hot_gib = 1.65
            elif max_hot_blk == 4:
                max_hot_gib = 1.95
            elif max_hot_blk == 5:
                max_hot_gib = 2.35
            elif max_hot_blk == 6:
                max_hot_gib = 2.60
            else:
                max_hot_gib = 2.95
            num_probe = 1 if max_hot_blk <= 3 else (2 if max_hot_blk <= 5 else 3)
            tail_prio = [25, 49, 48, 47, 46] if max_hot_blk >= 6 else ([25, 49, 48, 47] if max_hot_blk >= 5 else [25, 49, 1, 48, 47])
        elif (not is_two_pass) and eff_attn_hi == "sol3":
            default_sparse_hot = 5 if hybrid_clean_dgpu else 3
            max_hot_blk = user_hot_override if user_hot_override > 0 else default_sparse_hot
            max_hot_gib = 1.65 if max_hot_blk <= 3 else (1.95 if max_hot_blk == 4 else 2.35)
            num_probe = 1 if max_hot_blk <= 3 else 2
            tail_prio = [25, 49, 48, 47] if max_hot_blk >= 5 else [25, 49, 1, 48, 47]
        else:
            # F2 Pass 1 (544p): Hybrid clean dGPU unlocks 12-hot (~3.77G), then demotes to 7-hot before 768p Pass 2!
            default_dense_hot = 12 if hybrid_clean_dgpu else 6
            max_hot_blk = user_hot_override if user_hot_override > 0 else default_dense_hot
            max_hot_gib = 4.25 if max_hot_blk >= 11 else (3.55 if max_hot_blk >= 9 else 2.55)
            tail_prio = [25, 49, 48, 47, 46, 45] if max_hot_blk >= 11 else [25, 49, 48, 47]
    else:
        max_hot_blk = user_hot_override if user_hot_override > 0 else None
        max_hot_gib = None
        tail_prio = [25, 49, 48, 47]
    plan = apply_vram_profile_and_partition(
        profile=args.vram_profile,
        block_bytes=eff_block_bytes,
        non_block_mib=eff_non_block_mib,
        width=width,
        height=height,
        num_frames=num_frames,
        safety_margin_gib=eff_safety,
        est_activation_peak_gib=est_act_gib,
        simulated_8gb_cap_gib=6.80,
        num_probe_blocks=num_probe,
        tail_blocks=tail_prio,
        long_clip_frame_threshold=240,
        max_hot_blocks=max_hot_blk,
        max_hot_total_gib=max_hot_gib,
    )

    cold_cache_path: Optional[Path] = None
    if use_nvme_cache and plan.cold_blocks:
        hot_sig = hashlib.sha1(",".join(str(b) for b in plan.hot_blocks).encode("utf-8")).hexdigest()[:8]
        lora_tag = ""
        if lora_path is not None:
            l_sig = hashlib.sha1(f"{lora_path.name}:{lora_path.stat().st_size}".encode("utf-8")).hexdigest()[:8]
            lora_tag = f"_lora_{l_sig}"
        cold_cache_path = H3_ROOT / "models" / ".cache" / f"{ckpt_path.stem}{lora_tag}_h{len(plan.hot_blocks)}_{hot_sig}_cold_packed.bin"

    print(
        f"[Stage2-H3] preset={preset} | mode={args.infer_mode} | sampler={args.sampler} | steps={steps} "
        f"(handoff={handoff_step if is_progressive else 'none'}) | profile={plan.profile_resolved} "
        f"| ckpt={ckpt_path.name} | {width}x{height} {num_frames}f (lat_t={latent_t}, aud_t={audio_t}, seq_hi={layout_hi.seq_len}) "
        f"| est_act={est_act_gib:.2f}G | hot={len(plan.hot_blocks)} ({plan.hot_total_gib:.2f}G) "
        f"| cold={len(plan.cold_blocks)} ({plan.cold_total_gib:.2f}G) | pp={plan.dual_ping_pong_gib:.2f}G "
        f"| hybrid_dgpu={hybrid_clean_dgpu}(idle={idle_nvml_used_gib:.2f}G) "
        f"| attn={args.attn_mode}->{eff_attn_hi} | dense={eff_dense_hi} | diffaid={args.diffaid_alpha} "
        f"| untwist={bool(args.untwist_rope)} | nvme_cache={bool(cold_cache_path)} | lora={lora_path.name if lora_path else 'none'}",
        flush=True,
    )

    # 2. Stream-load model with direct Hot-to-GPU placement + NVMe Zero-Swap cold cache (zero 16GB RAM spike!)
    device = torch.device("cuda:0")
    t_load = time.perf_counter()
    model, load_sum = load_h3_dynamic(
        ckpt_path,
        default_dtype=torch.bfloat16,
        hot_blocks=set(plan.hot_blocks),
        hot_device=device,
        cold_cache_path=cold_cache_path,
        use_fast_w8a8_int8=bool(getattr(args, "dit_w8a8", False)),
        lora_path=lora_path,
        lora_fp8_compact=True,
        lora_initial_scale=float(step_plan[0]["lora_scale"]),
    )
    lora_info: Dict[str, Any] = {"enabled": False}
    lora_inline = load_sum.get("lora_inline") or {}
    if lora_path is not None and lora_inline.get("enabled"):
        lora_info = dict(lora_inline)
        print(
            f"[Stage2-H3] Inline FP8-compact Domain LoRA (Zero-Swap NVMe): {lora_info.get('lora_file')} "
            f"({lora_info.get('attached_layers', 0)} layers, {lora_info.get('total_mib', 0.0)} MiB, scale={step_plan[0]['lora_scale']:.2f})",
            flush=True,
        )
    elif lora_path is not None:
        lora_info = attach_h3_lora_dynamic(
            model,
            lora_path,
            hot_blocks=set(plan.hot_blocks),
            hot_device=device,
            fp8_compact=True,
            initial_scale=float(step_plan[0]["lora_scale"]),
        )
        lora_info["enabled"] = True
        print(
            f"[Stage2-H3] Attached FP8-compact Domain LoRA: {lora_info['lora_file']} "
            f"({lora_info['attached_layers']} layers, {lora_info['total_mib']} MiB, scale={step_plan[0]['lora_scale']:.2f} in {lora_info['elapsed_s']}s)",
            flush=True,
        )
    load_s = round(time.perf_counter() - t_load, 2)
    cc_info = load_sum.get("cold_cache")
    print(
        f"[Stage2-H3] Dynamic quant_map: w4a8_svd={load_sum['dynamic_w4a8_with_svd']}, "
        f"int8={load_sum['dynamic_int8_layers']}(w8a8_tc={load_sum.get('dit_int8_fast_w8a8', False)}), "
        f"whitelist={load_sum['other_whitelist_tensors']} "
        f"| nvme_cache={'HIT' if (cc_info and cc_info.get('cache_hit')) else ('BUILT' if cc_info else 'OFF')}",
        flush=True,
    )

    # 2b. Attention controller: instantiate Spark-H3 (or seamless Sol3 fallback) only when needed!
    spark_ctrl: Optional[SparkH3SparseController] = None
    sol3_ctrl: Optional[Sol3SparseController] = None
    veda_ctrl: Optional[VedaSparseController] = None
    if eff_attn_hi in ("spark_fidelity", "spark_balanced"):
        spark_prof = "balanced" if eff_attn_hi == "spark_balanced" else "fidelity"
        spark_dense_steps = {0, 1} | {max(0, steps - 2), max(0, steps - 1)}
        spark_ctrl = SparkH3SparseController(
            device=device,
            profile=spark_prof,
            dense_backend=eff_dense_hi,
            dense_layers={0},
            dense_steps=spark_dense_steps,
            run_self_test=True,
        )
        torch.cuda.empty_cache()
        if not spark_ctrl.active and (not is_two_pass) and layout_hi.seq_len > 24000:
            # Automatic zero-crash fallback to Sol3 SM120 if Spark-H3 runtime self-test fails
            eff_attn_hi = "sol3"
            eff_dense_hi = "sage2" if layout_hi.seq_len < SAGE2_MAX_SAFE_TOKENS else "sdpa"
    if eff_attn_hi == "sol3" and (not is_two_pass):
        # Phase F flagship_768p_native: Steps {0, 1} & final 2 steps {steps-2, steps-1} 100% DENSE;
        # middle steps 2..steps-3 run Sol3 SM120 sparse with prefix_tokens & Block 0 100% dense!
        sol3_dense_steps = {0, 1, max(0, steps - 2), max(0, steps - 1)}
        sol3_ctrl = Sol3SparseController(
            device=device,
            profile="fast",
            dense_backend="sdpa",
            dense_layers={0},
            dense_steps=sol3_dense_steps,
            run_self_test=True,
        )
        torch.cuda.empty_cache()
    elif eff_attn_hi == "veda":
        has_refs = bool(payload_hi.get("refs") or payload_hi.get("keyframes"))
        pred_p = resolve_predictor_path(has_refs=has_refs, explicit_path=args.veda_predictor)
        veda_ctrl = VedaSparseController(
            pred_p,
            device=device,
            dense_layers={0},
            dense_steps={0},
            sparsity_override=args.veda_sparsity,
            ref_sparsity_override="0%",
        )
        torch.cuda.empty_cache()

    # 3. Initialize static pre-allocated Dual-Stream Ping-Pong Streamer (NVMe zero-swap direct IO when enabled!)
    streamer = DualStreamAsyncStreamer(
        model,
        plan,
        device=device,
        block_attr="blocks",
        install_hook=False,
        cold_cache_info=cc_info,
    )
    streamer_info = streamer.setup()
    print(
        f"[Stage2-H3] Loaded in {load_s}s | streamer_cold={streamer_info.get('cold_blocks_count', 0)} "
        f"| nvme_direct={streamer_info.get('nvme_direct_io', False)} | cold_cpu_gib={streamer_info.get('cold_pool_cpu_gib', 0.0)} "
        f"| pinned_ring={streamer_info.get('pinned_ring_mib', 0.0)} MiB | gpu_pp={streamer_info.get('gpu_pingpong_mib', 0.0)} MiB",
        flush=True,
    )

    # 4. Precompute refined text conditioning ONCE
    with torch.no_grad():
        ctx_gpu = context_cpu.to(device=device, dtype=torch.bfloat16)
        proj_ctx = model.condition_proj(ctx_gpu[0])
        del ctx_gpu
        set_h3_lora_scale(model, 0.0)
        refined_ctx_base = model.token_refiner(proj_ctx).unsqueeze(0)
        if lora_path is not None:
            init_sc = next((p["lora_scale"] for p in step_plan if p["lora_scale"] > 0.0), 0.90)
            set_h3_lora_scale(model, init_sc)
            refined_ctx_turbo = model.token_refiner(proj_ctx).unsqueeze(0)
        else:
            refined_ctx_turbo = refined_ctx_base
        del proj_ctx
        torch.cuda.empty_cache()

    # 5. Initialize deterministic noise latents on CPU generator
    gen_v = torch.Generator(device="cpu").manual_seed(int(args.seed))
    gen_a = torch.Generator(device="cpu").manual_seed(int(args.seed) + 17)
    video_x = torch.randn((1, 24, latent_t, cur_lat_h, cur_lat_w), generator=gen_v, dtype=torch.float32).to(device)
    audio_x = torch.randn((1, 32, 2, audio_t), generator=gen_a, dtype=torch.float32).to(device)

    # 6. Dual Shifted Flow-Matching Schedule (video shift=12.0, audio shift=3.0)
    u_grid = [1.0 - i / float(steps) for i in range(steps + 1)]
    sigmas_v = [float(time_shift_sigma(u, 1.0, model.sigma_shift_video)) for u in u_grid]
    sigmas_a = [float(time_shift_sigma(u, 1.0, model.sigma_shift_audio)) for u in u_grid]

    use_experimental_skip = args.skip_mode == "conservative"
    if use_experimental_skip:
        print("[Stage2-H3] WARNING: Phase 4 experimental conservative skip ENABLED.", flush=True)

    # Cross-step cache / optional TeaCache fast-preview switch (default OFF: teacache_thresh=0.0!)
    step_cache: Optional[Dict[str, Any]] = None
    teacache_th = float(getattr(args, "teacache_thresh", 0.0) or 0.0)
    if teacache_th > 0.0 and steps >= 10:
        step_cache = {
            "enabled": True,
            "mode": "teacache",
            "probe_end": 2,
            "tail_start": 46,
            "threshold": teacache_th,
            "max_consec_skip": 1,
            "allow_skip": False,
            "skipped_steps": 0,
            "accum_rel": 0.0,
            "consec_skips": 0,
        }
    elif args.cache_mode in ("quality", "fast_preview") and steps >= 12:
        step_cache = {
            "enabled": True,
            "mode": args.cache_mode,
            "probe_end": 2,
            "tail_start": 46,
            "threshold": 0.09 if args.cache_mode == "quality" else 0.18,
            "max_consec_skip": 1 if args.cache_mode == "quality" else 2,
            "allow_skip": False,
            "skipped_steps": 0,
            "accum_rel": 0.0,
            "consec_skips": 0,
        }

    # Spectrum v0.2.30 Chebyshev Target Forecaster (Phase F exact schedules):
    # - flagship_768p_2pass_ultra (16-step Pass 1): warmup=4, tail=5 -> 12 actual / 4 forecast (locks fast-action limbs!)
    # - flagship_768p_2pass_fast & draft_544p (16-step): warmup=3, tail=2 -> 10 actual / 6 forecast
    # - flagship_768p_native (18-step): warmup=3, tail=5 -> 13 actual / 5 forecast
    # - 20-step legacy native: warmup=4, tail=6 -> 15 actual / 5 forecast
    spectrum: Optional[SpectrumTargetForecaster] = None
    if args.infer_mode == "native_pure_spectrum" and steps >= 6:
        spec_mode = str(getattr(args, "spectrum_mode", "anti_ghost") or "anti_ghost").lower()
        tail_override = int(getattr(args, "spectrum_tail_actual", -1))
        if spec_mode == "anti_ghost":
            if preset == "flagship_768p_2pass_ultra" and steps <= 16:
                spec_warmup = 4
                spec_tail = tail_override if tail_override >= 2 else 5
            elif steps <= 16:
                spec_warmup = 3
                spec_tail = tail_override if tail_override >= 2 else 2
            elif steps <= 18:
                spec_warmup = 3
                spec_tail = tail_override if tail_override >= 2 else 5
            else:
                spec_warmup = 4
                spec_tail = tail_override if tail_override >= 2 else 6
        else:
            spec_warmup = 2
            spec_tail = tail_override if tail_override >= 1 else 2
        spectrum = SpectrumTargetForecaster(
            steps,
            degree=int(args.spectrum_degree),
            ridge_lambda=float(args.spectrum_lambda),
            blend_weight=float(args.spectrum_blend),
            audio_blend_weight=float(args.spectrum_audio_blend),
            warmup_steps=spec_warmup,
            tail_actual_steps=spec_tail,
            schedule_mode=spec_mode,
            max_history=3,
        )
        # Ensure the exact handoff step (handoff_step - 1) is ALWAYS actual so x0_pred is freshly computed!
        if is_progressive and 0 <= handoff_step - 1 < steps:
            spectrum.schedule[handoff_step - 1] = False

    padded_vx_shape = tuple(pad_to_patch_size(video_x, model.patch_size).shape[2:5])
    orig_vx_shape = (latent_t, cur_lat_h, cur_lat_w)

    delta_skip_mode = str(getattr(args, "delta_skip", "safe") or "safe").lower()
    delta_skip_ratio = float(getattr(args, "delta_skip_ratio", 0.185) or 0.185)
    delta_skipper: Optional[DeltaBlockSkipper] = None
    if delta_skip_mode == "safe" and plan.cold_blocks:
        delta_skipper = DeltaBlockSkipper(
            mode="safe",
            skip_ratio=delta_skip_ratio,
            total_steps=steps,
            cold_blocks=set(plan.cold_blocks),
            max_consec_skip=1,
        )
        delta_skipper.set_block_bytes(eff_block_bytes)
        print(
            f"[Stage2-H3] DeltaBlockSkipper ENABLED (mode=safe, target_ratio={delta_skip_ratio:.3f}, "
            f"target_k={delta_skipper.target_k}/27, eligible_cold={len(delta_skipper.eligible_blocks)})",
            flush=True,
        )

    step_times: List[float] = []
    actual_step_times: List[float] = []
    forecast_step_times: List[float] = []
    upscale_handoff_s = 0.0
    spectrum_reset_verified = False
    old_x0_v: Optional[torch.Tensor] = None
    old_x0_a: Optional[torch.Tensor] = None
    t_denoise = time.perf_counter()
    with torch.no_grad():
        for step_idx in range(steps):
            ts = time.perf_counter()
            sv_cur, sv_nxt = sigmas_v[step_idx], sigmas_v[step_idx + 1]
            sa_cur, sa_nxt = sigmas_a[step_idx], sigmas_a[step_idx + 1]
            sv_prev = sigmas_v[step_idx - 1] if step_idx > 0 else None
            sa_prev = sigmas_a[step_idx - 1] if step_idx > 0 else None

            # Resolve per-phase attention mode (Stage 2A 544p vs Stage 2B 768p)
            cur_eff_attn, cur_eff_dense = resolve_adaptive_attn_mode(args.attn_mode, cur_layout.seq_len, args.dense_backend)
            if args.attn_mode in ("sol3", "veda", "sdpa"):
                cur_eff_dense = eff_dense_hi
            cur_spark = spark_ctrl if (cur_eff_attn in ("spark_fidelity", "spark_balanced") and spark_ctrl is not None and spark_ctrl.active) else None
            if cur_eff_attn in ("spark_fidelity", "spark_balanced") and cur_spark is None:
                cur_eff_attn = "sol3" if (sol3_ctrl is not None and sol3_ctrl.active and cur_layout.seq_len > 24000) else "sage2"
            cur_sol3 = sol3_ctrl if (cur_spark is None and cur_eff_attn == "sol3") else None
            cur_veda = veda_ctrl if (cur_spark is None and cur_sol3 is None and cur_eff_attn == "veda") else None

            sp = step_plan[step_idx]
            cur_lora_sc = float(sp["lora_scale"])
            cur_force_dense = bool(sp["force_dense"]) if cur_eff_attn != "sage2" else False
            # Phase D Route A lossless tail polish: force lossless BF16 SDPA on final 2 steps of native 768p!
            force_sdpa_tail = bool(sp.get("force_sdpa_tail", False)) and (not is_two_pass) and (preset == "flagship_768p_native")
            step_dense_backend = "sdpa" if force_sdpa_tail else cur_eff_dense
            step_use_sage = (step_dense_backend == "sage2")
            cur_veda_sp = sp["veda_sparsity"]
            cur_ctx = refined_ctx_base if sp["use_base_ctx"] else refined_ctx_turbo
            if lora_path is not None:
                set_h3_lora_scale(model, cur_lora_sc)

            if step_cache is not None:
                step_cache["allow_skip"] = bool(2 <= step_idx <= steps - 4) and (not is_progressive or step_idx != handoff_step)

            skip_set = None
            if use_experimental_skip and 2 <= step_idx <= steps - 4 and (step_idx % 2 == 1):
                skip_set = {14, 16, 18, 20}

            is_forecast = spectrum is not None and spectrum.is_forecast_step(step_idx)
            if is_forecast:
                assert spectrum is not None
                v_h_pred, a_h_pred = spectrum.predict(step_idx, device=device, dtype=torch.bfloat16)
                v_vel, a_vel = model.decode_from_target_hidden(
                    v_h_pred,
                    a_h_pred,
                    sv_cur,
                    orig_shape=orig_vx_shape,
                    latent_shape=padded_vx_shape,
                    video_dtype=video_x.dtype,
                    audio_dtype=audio_x.dtype,
                    layout=cur_layout,
                    payload=cur_payload,
                )
                del v_h_pred, a_h_pred
            else:
                if delta_skipper is not None and delta_skipper.enabled:
                    d_skip = delta_skipper.prepare_step(step_idx)
                    if d_skip:
                        skip_set = set(d_skip) if skip_set is None else (set(skip_set) | set(d_skip))
                fwd_res = model.forward_step(
                    video_x,
                    audio_x,
                    cur_ctx,
                    sv_cur,
                    layout=cur_layout,
                    payload=cur_payload,
                    streamer=streamer,
                    q_chunk_tokens=q_chunk,
                    mlp_chunk_tokens=mlp_chunk,
                    use_sage=step_use_sage,
                    dense_backend=step_dense_backend,
                    skip_set=skip_set,
                    veda_ctrl=cur_veda,
                    sol3_ctrl=cur_sol3,
                    spark_ctrl=cur_spark,
                    delta_skipper=delta_skipper,
                    step_idx=step_idx,
                    step_cache=step_cache,
                    veda_sparsity_override=cur_veda_sp,
                    veda_force_dense=cur_force_dense,
                    diffaid_alpha=float(args.diffaid_alpha),
                    untwist_rope=bool(args.untwist_rope),
                    return_target_hidden=(spectrum is not None),
                )
                if spectrum is not None:
                    v_vel, a_vel, target_h = fwd_res
                    spectrum.record_actual(step_idx, target_h[0], target_h[1])
                    del target_h
                else:
                    v_vel, a_vel = fwd_res

            # Flow-Aligned x0 Prediction Progressive Handoff (544p -> 2D v1 Latent Upscaler -> native 768p!)
            if is_progressive and step_idx == handoff_step - 1:
                t_up = time.perf_counter()
                x0_pred_lo = (video_x.float() - float(sv_cur) * v_vel.float()).detach()
                # Advance audio_x seamlessly (32kHz stereo latent is resolution-independent!)
                if args.sampler == "res_multistep":
                    audio_x, old_x0_a = _res_multistep_update(audio_x, a_vel, sa_cur, sa_nxt, sa_prev, old_x0_a)
                else:
                    audio_x = audio_x + (sa_nxt - sa_cur) * a_vel.float()
                del v_vel, a_vel, video_x
                torch.cuda.empty_cache()

                upscaler_p = Path(args.upscaler_ckpt) if getattr(args, "upscaler_ckpt", "") else DEFAULT_UPSCALER_2D
                x0_up = upscale_h3_latent_2d_oneshot(
                    x0_pred_lo,
                    target_hw=(lat_h_hi, lat_w_hi),
                    ckpt_path=upscaler_p,
                    tier=int(getattr(args, "upscaler_tier", 1)),
                    already_normalized=False,
                    device=device,
                    dtype=torch.bfloat16,
                )
                del x0_pred_lo
                gen_hi = torch.Generator(device="cpu").manual_seed(int(args.seed) + 777)
                eps_hi = torch.randn((1, 24, latent_t, lat_h_hi, lat_w_hi), generator=gen_hi, dtype=torch.float32).to(device)
                video_x = ((1.0 - float(sv_nxt)) * x0_up.float() + float(sv_nxt) * eps_hi).contiguous()
                del x0_up, eps_hi

                # MANDATORY CROSS-RESOLUTION RESET: wipe Spectrum history & reset res_multistep old_x0_v to None!
                old_x0_v = None
                if spectrum is not None:
                    spectrum.reset(new_start_step=handoff_step, remaining_steps=steps - handoff_step)
                if step_cache is not None:
                    step_cache["prev_probe_delta"] = None
                    step_cache["mid_delta"] = None
                    step_cache["accum_rel"] = 0.0
                    step_cache["consec_skips"] = 0
                spectrum_reset_verified = True

                # Switch active layout/payload to native 1344x768 grid!
                cur_payload, cur_layout = payload_hi, layout_hi
                cur_lat_h, cur_lat_w = lat_h_hi, lat_w_hi
                q_chunk, mlp_chunk = q_chunk_hi, mlp_chunk_hi
                padded_vx_shape = tuple(pad_to_patch_size(video_x, model.patch_size).shape[2:5])
                orig_vx_shape = (latent_t, cur_lat_h, cur_lat_w)
                upscale_handoff_s = round(time.perf_counter() - t_up, 2)
                torch.cuda.empty_cache()
                print(
                    f"  [Handoff @ Step {step_idx + 1:02d}->{step_idx + 2:02d}] Flow-Aligned x0 -> 2D v1 Upscaler "
                    f"(tier={getattr(args, 'upscaler_tier', 1)}) {low_w}x{low_h}->{width}x{height} in {upscale_handoff_s}s "
                    f"| Spectrum RESET & old_x0_v=None",
                    flush=True,
                )
            else:
                if args.sampler == "res_multistep":
                    video_x, old_x0_v = _res_multistep_update(video_x, v_vel, sv_cur, sv_nxt, sv_prev, old_x0_v)
                    audio_x, old_x0_a = _res_multistep_update(audio_x, a_vel, sa_cur, sa_nxt, sa_prev, old_x0_a)
                else:
                    video_x = video_x + (sv_nxt - sv_cur) * v_vel.float()
                    audio_x = audio_x + (sa_nxt - sa_cur) * a_vel.float()
                del v_vel, a_vel

            torch.cuda.synchronize(device)
            # Release Sol3's ~1.04 GiB persistent workspace immediately once all sparse steps finish (before dense tail steps!)
            if sol3_ctrl is not None and sol3_ctrl.active and step_idx == max(0, steps - 3):
                sol3_ctrl.release()
                torch.cuda.empty_cache()
            dt = time.perf_counter() - ts
            step_times.append(round(dt, 3))
            res_tag = f"{cur_lat_w * 16}x{cur_lat_h * 16}"
            if is_forecast:
                forecast_step_times.append(round(dt, 3))
                attn_tag = f"SPECTRUM({res_tag})"
            else:
                actual_step_times.append(round(dt, 3))
                if force_sdpa_tail:
                    attn_tag = f"DENSE-BF16-SDPA({res_tag})"
                elif cur_spark is not None and cur_spark.active and (not cur_force_dense) and (step_idx not in cur_spark.dense_steps):
                    attn_tag = f"SPARK_{cur_spark.profile.upper()}({res_tag})"
                elif cur_eff_attn == "sage2":
                    attn_tag = f"SAGE2++({res_tag})"
                elif cur_force_dense:
                    attn_tag = f"DENSE-{step_dense_backend}({res_tag})"
                elif cur_eff_attn == "sol3" and cur_sol3 is not None and cur_sol3.active and (step_idx not in cur_sol3.dense_steps):
                    attn_tag = f"SOL3_SM120({res_tag})"
                elif cur_eff_attn == "veda":
                    attn_tag = f"VEDA({cur_veda_sp or args.veda_sparsity})"
                else:
                    attn_tag = f"DENSE-{step_dense_backend}({res_tag})"
            print(
                f"  [Step {step_idx + 1:02d}/{steps:02d}] sv={sv_cur:.4f}->{sv_nxt:.4f} | lora={cur_lora_sc:.2f} | {attn_tag} "
                f"| {dt:.2f}s | alloc={torch.cuda.memory_allocated() / (1024**3):.2f}G",
                flush=True,
            )

        # Route B (`flagship_768p_2pass_ultra` / `flagship_768p_2pass_fast`):
        # 1) Demote excess Pass-1 hot blocks (9-hot -> 5-hot [0,1,25,48,49]) + empty_cache() BEFORE 768p Pass 2!
        # 2) Clean sigma=0.0 2D v1 Latent Upscale -> Dedicated shift=6.0 Low-Sigma 768p Refine!
        pass2_info: Dict[str, Any] = {"enabled": False}
        if is_two_pass:
            t_up = time.perf_counter()
            audio_x_clean = audio_x.detach().clone()  # 100% locked clean Pass-1 32kHz stereo latent!
            x0_lo_clean = video_x.detach()
            del video_x
            if spectrum is not None:
                spectrum.clear()
            if delta_skipper is not None:
                delta_skipper.clear()
            keep_p2_hot = {0, 1, 2, 25, 47, 48, 49} if hybrid_clean_dgpu else {0, 1, 25, 48, 49}
            if eff_tier in ("16gb", "24gb"):
                demote_info = {
                    "demoted_blocks": [],
                    "freed_vram_mib": 0.0,
                    "hot_blocks_after": len(plan.hot_blocks),
                    "gpu_alloc_after_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 2),
                }
            elif len(plan.hot_blocks) > len(keep_p2_hot):
                demote_info = streamer.demote_hot_blocks_to_cpu_cold(keep_p2_hot)
                torch.cuda.empty_cache()
                print(
                    f"  [Pass 1 -> Pass 2 VRAM Guard] Demoted {demote_info.get('demoted_blocks')} -> CPU cold "
                    f"(freed {demote_info.get('freed_vram_mib', 0.0)} MiB VRAM, hot={demote_info.get('hot_blocks_after')}, "
                    f"alloc={demote_info.get('gpu_alloc_after_gib', 0.0):.2f}G)",
                    flush=True,
                )
            else:
                demote_info = {
                    "demoted_blocks": [],
                    "freed_vram_mib": 0.0,
                    "hot_blocks_after": len(plan.hot_blocks),
                    "gpu_alloc_after_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 2),
                }

            upscaler_p = Path(args.upscaler_ckpt) if getattr(args, "upscaler_ckpt", "") else DEFAULT_UPSCALER_2D
            x0_up = upscale_h3_latent_2d_oneshot(
                x0_lo_clean,
                target_hw=(lat_h_hi, lat_w_hi),
                ckpt_path=upscaler_p,
                tier=int(getattr(args, "upscaler_tier", 1)),
                already_normalized=False,
                device=device,
                dtype=torch.bfloat16,
            )
            del x0_lo_clean
            upscale_handoff_s = round(time.perf_counter() - t_up, 2)

            req_p2_steps = int(getattr(args, "pass2_steps", 0) or 0)
            if req_p2_steps <= 0:
                req_p2_steps = 2 if preset == "flagship_768p_2pass_fast" else 4
            p2_steps = max(2, min(6, req_p2_steps))
            req_p2_s0 = float(getattr(args, "pass2_sigma_start", 0.0) or 0.0)
            if req_p2_s0 <= 0.0:
                p2_sigma_start = 0.45 if preset == "flagship_768p_2pass_fast" else 0.58
            else:
                p2_sigma_start = req_p2_s0
            p2_shift = float(getattr(args, "pass2_shift", 6.0))
            p2_sigmas = build_pass2_low_sigma_schedule(p2_steps, p2_sigma_start, p2_shift)

            gen_hi = torch.Generator(device="cpu").manual_seed(int(args.seed) + 777)
            eps_hi = torch.randn((1, 24, latent_t, lat_h_hi, lat_w_hi), generator=gen_hi, dtype=torch.float32).to(device)
            s_init = float(p2_sigmas[0])
            video_x = ((1.0 - s_init) * x0_up.float() + s_init * eps_hi).contiguous()
            del x0_up, eps_hi
            torch.cuda.empty_cache()

            old_x0_v = None
            spectrum_reset_verified = True
            cur_payload, cur_layout = payload_hi, layout_hi
            cur_lat_h, cur_lat_w = lat_h_hi, lat_w_hi
            q_chunk, mlp_chunk = q_chunk_hi, mlp_chunk_hi
            padded_vx_shape = tuple(pad_to_patch_size(video_x, model.patch_size).shape[2:5])
            orig_vx_shape = (latent_t, cur_lat_h, cur_lat_w)
            use_spark_p2 = spark_ctrl is not None and spark_ctrl.active
            # Phase J fix: run BOTH Pass 2 steps of flagship_768p_2pass_fast on Spark-H3 fidelity (20% density, Block 0 dense,
            # 5-Block W8A16) -> eliminates the 70.1s Step-2 BF16 SDPA spike (~60s total for 2 steps vs ~99s)!
            p2_sdpa_tail_n = 0 if (preset == "flagship_768p_2pass_fast" and use_spark_p2) else (1 if p2_steps <= 2 else 2)
            print(
                f"  [Pass 1 -> Pass 2] Clean sigma=0.0 2D v1 Upscaler (tier={getattr(args, 'upscaler_tier', 1)}) "
                f"{low_w}x{low_h}->{width}x{height} in {upscale_handoff_s}s | Pass 2 ({preset}) shift={p2_shift} "
                f"sigmas={p2_sigmas} (spark={use_spark_p2}, final {p2_sdpa_tail_n} steps BF16 SDPA, audio_clean LOCKED)",
                flush=True,
            )

            p2_step_times: List[float] = []
            t_p2 = time.perf_counter()
            for p2_i in range(p2_steps):
                ts2 = time.perf_counter()
                sv_cur, sv_nxt = float(p2_sigmas[p2_i]), float(p2_sigmas[p2_i + 1])
                sv_prev = float(p2_sigmas[p2_i - 1]) if p2_i > 0 else None
                use_sdpa_p2 = (p2_i >= p2_steps - p2_sdpa_tail_n) or (layout_hi.seq_len >= SAGE2_MAX_SAFE_TOKENS)
                p2_spark = spark_ctrl if (use_spark_p2 and not use_sdpa_p2) else None
                p2_dense_be = "sdpa" if (use_sdpa_p2 or eff_dense_hi == "sdpa") else eff_dense_hi
                v_vel, _a_vel_discard = model.forward_step(
                    video_x,
                    audio_x_clean,
                    refined_ctx_base,
                    sv_cur,
                    layout=cur_layout,
                    payload=cur_payload,
                    streamer=streamer,
                    q_chunk_tokens=q_chunk,
                    mlp_chunk_tokens=mlp_chunk,
                    use_sage=(p2_dense_be == "sage2"),
                    dense_backend=p2_dense_be,
                    skip_set=None,
                    veda_ctrl=None,
                    sol3_ctrl=None,
                    spark_ctrl=p2_spark,
                    step_idx=steps + p2_i,
                    step_cache=None,
                    veda_force_dense=(p2_spark is None),
                    diffaid_alpha=float(args.diffaid_alpha),
                    untwist_rope=bool(args.untwist_rope),
                    return_target_hidden=False,
                    sigma_a_override=0.0,  # Exact t_a=1.0 matching clean Pass 1 audio!
                )
                del _a_vel_discard
                if args.sampler == "res_multistep":
                    video_x, old_x0_v = _res_multistep_update(video_x, v_vel, sv_cur, sv_nxt, sv_prev, old_x0_v)
                else:
                    video_x = video_x + (sv_nxt - sv_cur) * v_vel.float()
                del v_vel
                torch.cuda.synchronize(device)
                dt2 = round(time.perf_counter() - ts2, 3)
                p2_step_times.append(dt2)
                actual_step_times.append(dt2)
                step_times.append(dt2)
                if p2_spark is not None:
                    p2_tag = f"PASS2-SPARK_{p2_spark.profile.upper()}({width}x{height})"
                elif use_sdpa_p2:
                    p2_tag = f"PASS2-BF16-SDPA({width}x{height})"
                else:
                    p2_tag = f"PASS2-SAGE2++({width}x{height})"
                print(
                    f"  [Pass2 {p2_i + 1:02d}/{p2_steps:02d}] sv={sv_cur:.4f}->{sv_nxt:.4f} | lora=0.00 | {p2_tag} "
                    f"| {dt2:.2f}s | alloc={torch.cuda.memory_allocated() / (1024**3):.2f}G",
                    flush=True,
                )
            # Zero-loss audio inheritance: emit Pass 1's untouched 32kHz stereo audio latent!
            audio_x = audio_x_clean
            pass2_info = {
                "enabled": True,
                "steps": p2_steps,
                "sigma_start": p2_sigma_start,
                "shift": p2_shift,
                "sigmas": p2_sigmas,
                "upscale_s": upscale_handoff_s,
                "refine_s": round(time.perf_counter() - t_p2, 2),
                "step_times": p2_step_times,
                "audio_clean_inherited": True,
                "hot_demotion": demote_info,
            }

    denoise_s = round(time.perf_counter() - t_denoise, 2)
    video_out_cpu = video_x.detach().cpu()
    audio_out_cpu = audio_x.detach().cpu()
    assert torch.isfinite(video_out_cpu).all(), "Non-finite values in denoised video latent!"
    assert torch.isfinite(audio_out_cpu).all(), "Non-finite values in denoised audio latent!"

    # Fixed exact attribute name (`total_cold_block_transfers`, previously mismatched!)
    streamer_stats = {
        "total_h2d_mib": round(getattr(streamer, "total_h2d_bytes", 0) / (1024 ** 2), 2),
        "total_cold_blocks_transferred": int(getattr(streamer, "total_cold_block_transfers", 0)),
        "total_cold_blocks_skipped": int(getattr(streamer, "total_cold_blocks_skipped", 0)),
        "total_h2d_saved_mib": round(getattr(streamer, "total_h2d_saved_bytes", 0) / (1024 ** 2), 2),
        "nvme_streaming": bool(streamer_info.get("nvme_streaming", False)),
        "nvme_direct_io": bool(streamer_info.get("nvme_direct_io", False)),
        "total_nvme_read_s": round(float(getattr(streamer, "total_nvme_read_s", 0.0)), 2),
        "cold_pool_cpu_gib": float(streamer_info.get("cold_pool_cpu_gib", 0.0)),
    }
    spark_summary = spark_ctrl.summary() if spark_ctrl is not None else {"enabled": False, "active": False, "sparse_calls": 0, "dense_calls": 0, "available_in_env": is_spark_h3_available()}
    delta_skip_summary = delta_skipper.summary() if delta_skipper is not None else {"enabled": False, "mode": "off", "total_blocks_skipped": 0, "estimated_saved_pcie_mib": 0.0}
    sol3_summary = sol3_ctrl.summary() if sol3_ctrl is not None else {"enabled": False, "active": False, "sparse_calls": 0, "dense_calls": 0}
    veda_summary = veda_ctrl.summary() if veda_ctrl is not None else {"enabled": False}
    spectrum_summary = spectrum.summary() if spectrum is not None else {"enabled": False, "actual_steps": len(actual_step_times), "forecast_steps": 0}
    cache_summary = (
        {
            "mode": step_cache["mode"],
            "threshold": step_cache["threshold"],
            "skipped_steps": step_cache["skipped_steps"],
            "total_steps": steps,
        }
        if step_cache is not None
        else {"mode": "off", "skipped_steps": 0, "total_steps": steps}
    )

    if spark_ctrl is not None:
        spark_ctrl.release()
    if sol3_ctrl is not None:
        sol3_ctrl.release()
    if spectrum is not None:
        spectrum.clear()
    if delta_skipper is not None:
        delta_skipper.clear()
    streamer.teardown()
    del model, refined_ctx_base, refined_ctx_turbo, video_x, audio_x, old_x0_v, old_x0_a
    gc.collect()
    torch.cuda.empty_cache()

    out_w, out_h = width, height
    out_lat = Path(args.out_latent)
    out_lat.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "video_latent": video_out_cpu,
            "audio_latent": audio_out_cpu,
            "meta": {
                "width": out_w,
                "height": out_h,
                "fps": 24,
                "duration_s": round(num_frames / 24.0, 3),
                "num_frames": num_frames,
                "latent_t": latent_t,
                "audio_t": audio_t,
                "steps": steps,
                "seed": int(args.seed),
                "vram_profile": plan.profile_resolved,
                "infer_mode": "native_pure_spectrum",
                "attn_mode": args.attn_mode,
                "diffaid_alpha": float(args.diffaid_alpha),
                "untwist_rope": bool(args.untwist_rope),
                "skip_mode": args.skip_mode,
            },
        },
        str(out_lat),
    )

    telemetry = wd.stop()
    sec_per_actual = round(sum(actual_step_times) / max(1, len(actual_step_times)), 3)
    report = {
        "ok": True,
        "out_latent": str(out_lat),
        "vram_profile": plan.profile_resolved,
        "hybrid_clean_dgpu": bool(hybrid_clean_dgpu),
        "idle_nvml_used_gib": idle_nvml_used_gib,
        "preset": preset,
        "progressive_handoff_step": None,
        "upscale_handoff_s": upscale_handoff_s,
        "pass2": pass2_info,
        "spectrum_reset_verified": spectrum_reset_verified,
        "resolution": f"{out_w}x{out_h}",
        "num_frames": num_frames,
        "latent_t": latent_t,
        "audio_t": audio_t,
        "seq_len": layout_hi.seq_len,
        "steps": steps,
        "stage2_actual_steps": len(actual_step_times),
        "stage2_forecast_steps": len(forecast_step_times),
        "sec_per_actual_step": sec_per_actual,
        "infer_mode": args.infer_mode,
        "sampler": args.sampler,
        "attn_mode": args.attn_mode,
        "attn_mode_effective": eff_attn_hi,
        "dense_backend": eff_dense_hi,
        "diffaid_alpha": float(args.diffaid_alpha),
        "untwist_rope": bool(args.untwist_rope),
        "untwist_spans_hi": list(layout_hi.untwist_ref_spans),
        "seed": int(args.seed),
        "skip_mode": args.skip_mode,
        "lora": lora_info,
        "load_s": load_s,
        "denoise_s": denoise_s,
        "mean_step_s": round(sum(step_times) / max(1, len(step_times)), 3),
        "wall_s": round(time.perf_counter() - t_total, 2),
        "partition": dataclasses.asdict(plan),
        "quant_map_summary": {
            "w4a8_svd_layers": load_sum["dynamic_w4a8_with_svd"],
            "w8a16_int8_layers": load_sum["dynamic_int8_layers"],
            "whitelist_tensors": load_sum["other_whitelist_tensors"],
        },
        "nvme_cache": {
            "enabled": bool(cc_info),
            "cache_hit": bool(cc_info.get("cache_hit", False)) if cc_info else False,
            "bin_path": cc_info.get("bin_path") if cc_info else None,
        },
        "streamer": streamer_stats,
        "spark": spark_summary,
        "delta_skip": delta_skip_summary,
        "sol3": sol3_summary,
        "veda": veda_summary,
        "spectrum": spectrum_summary,
        "step_cache": cache_summary,
        "telemetry": {k: v for k, v in telemetry.items() if k != "samples_1hz"},
        "samples_1hz": telemetry["samples_1hz"],
        "video_latent_stats": {
            "shape": list(video_out_cpu.shape),
            "mean": round(float(video_out_cpu.mean()), 5),
            "std": round(float(video_out_cpu.std()), 5),
            "absmax": round(float(video_out_cpu.abs().max()), 5),
        },
        "audio_latent_stats": {
            "shape": list(audio_out_cpu.shape),
            "mean": round(float(audio_out_cpu.mean()), 5),
            "std": round(float(audio_out_cpu.std()), 5),
            "absmax": round(float(audio_out_cpu.abs().max()), 5),
        },
    }
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "profile": plan.profile_resolved,
                "denoise_s": denoise_s,
                "mean_step_s": report["mean_step_s"],
                "peak_torch_alloc_gib": report["telemetry"]["peak_torch_alloc_gib"],
                "peak_torch_reserved_gib": report["telemetry"]["peak_torch_reserved_gib"],
                "peak_nvml_used_gib": report["telemetry"]["peak_nvml_used_gib"],
                "peak_rss_gib": report["telemetry"]["peak_rss_gib"],
                "peak_swap_delta_gib": report["telemetry"]["peak_swap_delta_gib"],
                "video_shape": report["video_latent_stats"]["shape"],
                "audio_shape": report["audio_latent_stats"]["shape"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Stage 2: 50-Block Zero-Copy Async Streaming DiT Worker")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--cond-pt", required=True)
    ap.add_argument("--out-latent", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--vram-profile", choices=["auto", "8gb", "12gb", "16gb", "24gb"], default="auto")
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument(
        "--preset",
        choices=[
            "flagship_768p_2pass_fast",
            "flagship_768p_native",
        ],
        default="flagship_768p_2pass_fast",
    )
    ap.add_argument("--pass2-steps", type=int, default=0, help="0=auto (2 for F2 flagship_768p_2pass_fast); manual 2..6")
    ap.add_argument("--pass2-sigma-start", type=float, default=0.0, help="0=auto (0.45 for F2 flagship_768p_2pass_fast)")
    ap.add_argument("--pass2-shift", type=float, default=6.0, help="Pass 2 low-noise shift curve (default 6.0)")
    ap.add_argument("--max-hot-blocks", type=int, default=0, help="0=auto from VRAM profile")
    ap.add_argument("--spectrum-mode", choices=["anti_ghost", "standard"], default="anti_ghost")
    ap.add_argument("--spectrum-tail-actual", type=int, default=-1, help="-1=auto")
    ap.add_argument("--upscaler-ckpt", default="")
    ap.add_argument("--upscaler-tier", type=int, default=1, help="2D v1 Latent Upscaler sharpness tier 1..6 (1=most faithful)")
    ap.add_argument("--teacache-thresh", type=float, default=0.0, help="Optional TeaCache threshold (0.0=OFF)")
    ap.add_argument(
        "--infer-mode",
        choices=["native_pure_spectrum"],
        default="native_pure_spectrum",
    )
    ap.add_argument("--steps", type=int, default=0, help="0=auto (16 for F2 Pass 1, 18 for F3 native)")
    ap.add_argument("--sampler", choices=["res_multistep", "euler"], default="res_multistep")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--first-frame-pt", default="")
    ap.add_argument("--last-frame-pt", default="")
    ap.add_argument("--ref-image-pts", nargs="*", default=[])
    ap.add_argument("--ref-video-pts", nargs="*", default=[])
    ap.add_argument("--ref-audio-pt", default="")
    ap.add_argument("--continuum-tail-pt", default="")
    ap.add_argument("--attn-mode", choices=["auto", "spark_fidelity", "spark_balanced", "sage2", "sol3", "sdpa", "veda"], default="auto")
    ap.add_argument("--dense-backend", choices=["auto", "sdpa", "sage2"], default="auto")
    ap.add_argument("--diffaid-alpha", type=float, default=0.0)
    ap.add_argument("--untwist-rope", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--nvme-cold-cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dit-w8a8", action=argparse.BooleanOptionalAction, default=False, help="Opt-in SM120 W8A8 TC on protected INT8 ConvRot DiT blocks (default OFF = lossless W8A16 BF16 activation)")
    ap.add_argument("--spectrum-degree", type=int, default=1)
    ap.add_argument("--spectrum-lambda", type=float, default=0.10)
    ap.add_argument("--spectrum-blend", type=float, default=0.50)
    ap.add_argument("--spectrum-audio-blend", type=float, default=0.0)
    ap.add_argument("--veda-predictor", default="")
    ap.add_argument("--veda-sparsity", default="trained")
    ap.add_argument("--cache-mode", choices=["off", "quality", "fast_preview"], default="off")
    ap.add_argument("--delta-skip", choices=["off", "safe"], default="safe", help="Conservative Δ-Block cold-layer skip (Blocks 12..38)")
    ap.add_argument("--delta-skip-ratio", type=float, default=0.185, help="Fraction of middle 27 blocks to skip (0.185=5 blocks high-fidelity default, 0.111=3 blocks)")
    ap.add_argument("--skip-mode", choices=["off", "conservative"], default="off", help="Legacy experimental skip (DEFAULT: off)")
    ap.add_argument("--domain-lora", default="", help="Optional custom domain/style LoRA .safetensors (default empty = pure 0-LoRA)")
    ap.add_argument("--domain-lora-scale", type=float, default=0.75, help="Scale for optional --domain-lora (0.0..1.5, default 0.75)")
    args = ap.parse_args()
    run_stage2_dit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
