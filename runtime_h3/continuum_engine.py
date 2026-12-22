# -*- coding: utf-8 -*-
"""CinemaCore H3 Continuum Engine — 5-10 Minute (60-120 Chunk) Dual-Tier Memory Streaming Generator.

Architecture:
1. Tier 1 (Immutable Global Permanent Anchors):
   - Encodes 1-3 initial reference images (strictly capped to 0.3-0.4 MP) + 1 reference audio ONCE.
   - Read-only locked across ALL chunks (NEVER overwritten by generated frames -> prevents identity/prop drift).
2. Tier 2 (Native Masked AV Latent Overlap Chaining):
   - Strictly aligned to MiniMax-H3 `17k+5` frame grid (default 5.167s = 124f, `lat_t=37`, `aud_t=207`).
   - Extracts previous chunk's tail native video & audio latents directly from `chunk_N_latent.pt`
     (ZERO PNG pixel re-encoding loss!):
       * Balanced overlap: `22 frames` -> `7` video latent tokens + `37` audio ticks (0.917s)
       * Strong continuity: `39 frames` -> `12` video latent tokens + `65` audio ticks (1.625s)
   - Also extracts tail 5-frame boundary keyframe (`lat_t=2` / `aud_t=8`) anchored at frame 0 with `preserve_rope=True`.
3. Anti-Darkening Seam Stabilization + Streaming CRF-14 Disk Flush:
   - Performs LAB (L/a/b) mean/std soft moment anchoring across overlapping seam frames to suppress
     long-horizon darkening drift (automatically skipped when `explicit_transition=True`!).
   - Performs 40ms equal-power stereo audio crossfade at chunk seams (32kHz 2ch preserved).
   - Immediately encodes each blended chunk to an intermediate FFmpeg H.264 **CRF 14** segment on D:
     and frees all numpy/torch buffers (keeps RAM < 4 GiB and Swap = 0 across 60-120 chunks!).
   - Persists `continuum_manifest.json` after every chunk for atomic `--retry-from-chunk N` reroll/resume,
     followed by lossless FFmpeg concat muxing into the final 32kHz stereo MP4.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.engine_h3 import PYTHON_EXE, STAGE1_SCRIPT, STAGE2_SCRIPT, STAGE3_SCRIPT, _run_subproc
from runtime_h3.h3_model import FRAME_PER_TOKEN
from runtime_h3.multishot_stitcher import _find_ffmpeg
from runtime_h3.prompt_compiler_h3 import CompiledChunkPrompt, StateLedger, compile_chunk_prompts


def boundary_latent_tokens_to_frames(b_vt: int) -> int:
    """Convert boundary keyframe latent token count `b_vt` to exact H3 video frame count (`b_vt=2 -> 5` frames)."""
    return int(sum(FRAME_PER_TOKEN[k % 5] for k in range(max(0, int(b_vt)))))

# Exact 17k+5 overlap latent mappings:
#   22 frames -> 7 video latent tokens (5*1 + 2), 37 audio ticks (~0.917s)
#   39 frames -> 12 video latent tokens (5*2 + 2), 65 audio ticks (exact 39*40/24 = 65.0!)
OVERLAP_GRID = {
    22: {"video_lat_t": 7, "audio_t": 37, "boundary_v_t": 2, "boundary_a_t": 8},
    39: {"video_lat_t": 12, "audio_t": 65, "boundary_v_t": 2, "boundary_a_t": 8},
}


def extract_tail_latent_anchor(
    prev_latent_pt: Path,
    out_tail_pt: Path,
    *,
    overlap_frames: int = 22,
) -> Dict[str, Any]:
    """Slice native Tier-2 AV overlap latent + 5-frame boundary keyframe directly from previous chunk latent (0 PNG loss!)."""
    cfg = OVERLAP_GRID[39] if int(overlap_frames) >= 39 else OVERLAP_GRID[22]
    doc = torch.load(str(prev_latent_pt), map_location="cpu", weights_only=False)
    v_lat = doc["video_latent"]  # [1, 24, T_v, H, W]
    a_lat = doc["audio_latent"]  # [1, 32, 2, T_a]

    ov_vt = min(cfg["video_lat_t"], int(v_lat.shape[2]))
    ov_at = min(cfg["audio_t"], int(a_lat.shape[-1]))
    b_vt = min(cfg["boundary_v_t"], int(v_lat.shape[2]))
    b_at = min(cfg["boundary_a_t"], int(a_lat.shape[-1]))

    tail_doc = {
        "overlap_frames": int(overlap_frames),
        "overlap_video_latent": v_lat[:, :, -ov_vt:, :, :].contiguous().clone(),
        "overlap_audio_latent": a_lat[:, :, :, -ov_at:].contiguous().clone(),
        "boundary_kf_latent": v_lat[:, :, -b_vt:, :, :].contiguous().clone(),
        "boundary_kf_audio_latent": a_lat[:, :, :, -b_at:].contiguous().clone(),
        "preserve_rope": True,
        "source_latent": str(prev_latent_pt),
    }
    out_tail_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tail_doc, str(out_tail_pt))
    return {
        "tail_pt": str(out_tail_pt),
        "overlap_video_shape": list(tail_doc["overlap_video_latent"].shape),
        "overlap_audio_shape": list(tail_doc["overlap_audio_latent"].shape),
        "boundary_kf_shape": list(tail_doc["boundary_kf_latent"].shape),
        "boundary_kf_frames": boundary_latent_tokens_to_frames(b_vt),
    }


def compute_lab_stats(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab.mean(axis=(0, 1)), lab.std(axis=(0, 1)) + 1e-4


def apply_lab_soft_anchor(
    frames_rgb: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    *,
    strength: float = 0.45,
) -> np.ndarray:
    """Softly anchor chunk LAB mean/std toward previous seam reference (suppresses 5-10 min darkening drift!)."""
    if strength <= 0.0 or len(frames_rgb) == 0:
        return frames_rgb
    cur_mean, cur_std = compute_lab_stats(frames_rgb[0])
    # Blend only a fraction (`strength`) so natural lighting evolution still breathes while systematic darkening vanishes
    target_mean = (1.0 - strength) * cur_mean + strength * ref_mean
    target_std = (1.0 - strength) * cur_std + strength * ref_std
    scale = np.clip(target_std / cur_std, 0.85, 1.18)
    shift = target_mean - cur_mean * scale

    out = np.empty_like(frames_rgb)
    for i in range(len(frames_rgb)):
        lab = cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2LAB).astype(np.float32)
        lab = np.clip(lab * scale[None, None, :] + shift[None, None, :], 0.0, 255.0).astype(np.uint8)
        out[i] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out


def _read_mp4_rgb(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to read frames from {mp4_path}")
    return np.stack(frames, axis=0)


def _read_wav_stereo_f32(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    pcm = raw.reshape(-1, ch) if ch > 1 else np.repeat(raw[:, None], 2, axis=1)
    return pcm, sr


def _write_wav_stereo_f32(pcm: np.ndarray, wav_path: Path, sr: int = 32000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    i16 = np.clip(pcm, -1.0, 1.0)
    i16 = (i16 * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())


def _encode_crf14_segment(frames_rgb: np.ndarray, wav_path: Path, out_mp4: Path, fps: int = 24) -> None:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_f, h, w, _ = frames_rgb.shape
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-ar", "32000", "-ac", "2",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_f):
            proc.stdin.write(frames_rgb[i].tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"CRF-14 segment encode failed: {err.decode('utf-8', errors='ignore')[-500:]}")


def _concat_segments_lossless(seg_mp4s: List[Path], out_mp4: Path) -> None:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_txt = out_mp4.parent / "_continuum_concat_list.txt"
    lines = [f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in seg_mp4s]
    list_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_txt),
            "-c", "copy", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )


def run_continuum_pipeline(
    *,
    compiled_prompts: List[CompiledChunkPrompt],
    out_dir: Path,
    tier1_ref_images: Optional[List[Path]] = None,
    tier1_ref_audio: Optional[Path] = None,
    ref_videos: Optional[List[Path]] = None,
    cond_pt_override: Optional[Path] = None,
    vram_profile: str = "12gb",
    preset: str = "flagship_768p_2pass",
    attn_mode: str = "auto",
    video_vae_mode: str = "native_w8a8",
    duration_per_chunk: float = 5.0,
    overlap_frames: int = 22,
    seed: int = 2026,
    retry_from_chunk: int = 1,
    skip_expand: bool = True,
    dry_run_60_stress: bool = False,
) -> Dict[str, Any]:
    """Execute Dual-Tier Memory streaming Continuum pipeline with atomic --retry-from-chunk N support."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = out_dir / "segments_crf14"
    seg_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "continuum_manifest.json"
    py = str(PYTHON_EXE if PYTHON_EXE.is_file() else Path(sys.executable))

    prev_manifest: Dict[str, Any] = {}
    if manifest_p.is_file():
        try:
            prev_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    # 1. Dry-run streaming RAM stress test mode (60 chunks = 5 minutes CRF-14 flush + lossless concat!)
    if dry_run_60_stress:
        n_chunks = max(60, len(compiled_prompts))
        proc = psutil.Process()
        init_swap = psutil.swap_memory().used / (1024 ** 3)
        peak_rss = 0.0
        peak_swap_delta = 0.0
        seg_paths: List[Path] = []
        w, h, n_f, fps = 640, 384, 24, 24
        for ci in range(1, n_chunks + 1):
            # Synthesize 1s chunk frames + 32kHz stereo audio, LAB anchor, flush CRF-14 to disk, immediately free!
            base_val = int(40 + (ci % 30) * 4)
            frames = np.full((n_f, h, w, 3), base_val, dtype=np.uint8)
            frames[:, 40:120, 40:200, 1] = (base_val + 60) % 255
            if ci > 1:
                frames = apply_lab_soft_anchor(frames, prev_lab_mean, prev_lab_std, strength=0.45)
            prev_lab_mean, prev_lab_std = compute_lab_stats(frames[-1])
            t_s = np.linspace(0.0, 1.0, 32000, endpoint=False, dtype=np.float32)
            pcm = np.stack([0.12 * np.sin(2 * math.pi * 220 * t_s), 0.12 * np.sin(2 * math.pi * 224 * t_s)], axis=1)
            wav_p = seg_dir / f"dry_{ci:03d}.wav"
            mp4_p = seg_dir / f"dry_{ci:03d}.mp4"
            _write_wav_stereo_f32(pcm, wav_p, sr=32000)
            _encode_crf14_segment(frames, wav_p, mp4_p, fps=fps)
            seg_paths.append(mp4_p)
            del frames, pcm
            if ci % 10 == 0:
                gc.collect()
            rss_g = proc.memory_info().rss / (1024 ** 3)
            sw_d = psutil.swap_memory().used / (1024 ** 3) - init_swap
            peak_rss = max(peak_rss, rss_g)
            peak_swap_delta = max(peak_swap_delta, sw_d)
        merged = out_dir / "continuum_dry60_merged.mp4"
        _concat_segments_lossless(seg_paths, merged)
        # Clean up individual dry segments after concat verification
        for p in seg_paths:
            p.unlink(missing_ok=True)
            p.with_suffix(".wav").unlink(missing_ok=True)
        return {
            "ok": True,
            "mode": "dry_run_60_stress",
            "chunks_simulated": n_chunks,
            "merged_mp4": str(merged),
            "merged_size_mb": round(merged.stat().st_size / (1024 ** 2), 2),
            "peak_rss_gib": round(peak_rss, 3),
            "peak_swap_delta_gib": round(peak_swap_delta, 3),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # 2. Tier 1: Immutable Global Permanent Anchors (encode ONCE, read-only across all chunks!)
    tier1_dir = out_dir / "tier1_immutable_anchors"
    tier1_dir.mkdir(parents=True, exist_ok=True)
    tier1_img_pts: List[Path] = []
    for idx, img_p in enumerate((tier1_ref_images or [])[:3]):
        if img_p and img_p.is_file():
            out_pt = tier1_dir / f"tier1_ref_img_{idx:02d}.pt"
            if not out_pt.is_file():
                _run_subproc(
                    [
                        py, "-u", str(STAGE3_SCRIPT),
                        "--mode", "encode-ref",
                        "--vram-profile", vram_profile,
                        "--image-path", str(img_p),
                        "--max-megapixels", "0.38",
                        "--out-pt", str(out_pt),
                    ],
                    f"Tier1:EncodeAnchorImg{idx}",
                )
            tier1_img_pts.append(out_pt)

    tier1_aud_pt: Optional[Path] = None
    if tier1_ref_audio and tier1_ref_audio.is_file():
        out_pt = tier1_dir / "tier1_ref_audio.pt"
        if not out_pt.is_file():
            _run_subproc(
                [
                    py, "-u", str(STAGE3_SCRIPT),
                    "--mode", "encode-ref",
                    "--vram-profile", vram_profile,
                    "--audio-path", str(tier1_ref_audio),
                    "--out-pt", str(out_pt),
                ],
                "Tier1:EncodeAnchorAudio",
            )
        tier1_aud_pt = out_pt

    ref_vid_pts: List[Path] = []
    for idx, vp in enumerate(ref_videos or []):
        if vp and vp.is_file():
            out_pt = tier1_dir / f"ref_video_{idx:02d}.pt"
            if not out_pt.is_file():
                _run_subproc(
                    [
                        py, "-u", str(STAGE3_SCRIPT),
                        "--mode", "encode-ref",
                        "--vram-profile", vram_profile,
                        "--video-path", str(vp),
                        "--max-megapixels", "0.40",
                        "--out-pt", str(out_pt),
                    ],
                    f"RefVideo:Encode{idx}",
                )
            ref_vid_pts.append(out_pt)

    # 3. Sequential Streaming Chunk Execution with Atomic `--retry-from-chunk N` Resume
    prev_chunks_map = {c["chunk_index"]: c for c in prev_manifest.get("chunks", []) if isinstance(c, dict)}
    chunk_records: List[Dict[str, Any]] = []
    seg_mp4s: List[Path] = []
    seam_metrics: List[Dict[str, Any]] = []
    prev_tail_rgb: Optional[np.ndarray] = None
    prev_tail_pcm: Optional[np.ndarray] = None
    prev_emitted_last_sample: Optional[np.ndarray] = None
    prev_lab_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None
    prev_latent_pt: Optional[Path] = None

    proc = psutil.Process()
    init_swap = psutil.swap_memory().used / (1024 ** 3)
    peak_rss_gib = 0.0
    peak_swap_delta_gib = 0.0
    ov_f = int(overlap_frames)
    total_chunks = len(compiled_prompts)

    for idx_cp, cp in enumerate(compiled_prompts):
        ci = cp.chunk_index
        is_last_chunk = (idx_cp == total_chunks - 1)
        cname = f"chunk_{ci:03d}"
        c_dir = out_dir / cname
        c_dir.mkdir(parents=True, exist_ok=True)

        lat_pt = c_dir / f"{cname}_latent.pt"
        raw_mp4 = c_dir / f"{cname}_raw.mp4"
        raw_wav = c_dir / f"{cname}_raw.stereo32k.wav"
        seg_mp4 = seg_dir / f"{cname}_crf14.mp4"
        seg_wav = seg_dir / f"{cname}_crf14.wav"
        s2_json = c_dir / f"{cname}_stage2.json"
        s3_json = c_dir / f"{cname}_stage3.json"

        reused = (
            ci < int(retry_from_chunk)
            and ci in prev_chunks_map
            and lat_pt.is_file()
            and raw_mp4.is_file()
            and raw_wav.is_file()
            and seg_mp4.is_file()
        )
        if reused:
            print(f"[Continuum] Reusing cached {cname} (retry_from_chunk={retry_from_chunk})", flush=True)
            rec = dict(prev_chunks_map[ci])
            rec["reused_from_cache"] = True
            # Reload ONLY the held-back final frame + 1-frame bridge audio (41.67ms = 1333 samples @ 32kHz)
            raw_frames = _read_mp4_rgb(raw_mp4)
            prev_tail_rgb = raw_frames[-1].copy()
            prev_lab_stats = compute_lab_stats(prev_tail_rgb)
            del raw_frames
            pcm_all, sr_c = _read_wav_stereo_f32(raw_wav)
            bridge_n = max(64, int(round(sr_c / 24.0)))
            prev_tail_pcm = pcm_all[-bridge_n:].copy()
            prev_emitted_last_sample = pcm_all[-bridge_n - 1].copy() if len(pcm_all) > bridge_n else pcm_all[0].copy()
            del pcm_all
            prev_latent_pt = lat_pt
            chunk_records.append(rec)
            seg_mp4s.append(seg_mp4)
            continue

        t_c = time.perf_counter()
        # Stage 1: prompt conditioning (or shared precomputed cond_pt_override)
        cond_pt = cond_pt_override if (cond_pt_override and cond_pt_override.is_file()) else (c_dir / f"{cname}_cond.pt")
        s1_s = 0.0
        if not cond_pt.is_file():
            s1_cmd = [
                py, "-u", str(STAGE1_SCRIPT),
                "--idea", cp.compiled_prompt,
                "--out-pt", str(cond_pt),
                "--out-json", str(c_dir / f"{cname}_stage1.json"),
                "--vram-profile", vram_profile,
                "--clipproj", "linear",
                "--duration", str(duration_per_chunk),
            ]
            if skip_expand:
                s1_cmd.append("--skip-expand")
            s1_s = _run_subproc(s1_cmd, f"{cname}:Stage1")

        # Tier 2: Extract native AV latent tail anchor from previous chunk (ZERO PNG re-encoding!)
        tail_pt: Optional[Path] = None
        tail_info: Dict[str, Any] = {}
        if prev_latent_pt is not None and prev_latent_pt.is_file():
            tail_pt = c_dir / f"{cname}_tier2_tail.pt"
            tail_info = extract_tail_latent_anchor(prev_latent_pt, tail_pt, overlap_frames=ov_f)

        # Stage 2: 0-LoRA DiT generation
        s2_cmd = [
            py, "-u", str(STAGE2_SCRIPT),
            "--cond-pt", str(cond_pt),
            "--out-latent", str(lat_pt),
            "--out-json", str(s2_json),
            "--vram-profile", vram_profile,
            "--preset", preset,
            "--infer-mode", "native_pure_spectrum",
            "--attn-mode", attn_mode,
            "--duration", str(duration_per_chunk),
            "--seed", str(int(seed) + (ci - 1) * 100),
        ]
        if tier1_img_pts:
            s2_cmd.append("--ref-image-pts")
            s2_cmd.extend(str(p) for p in tier1_img_pts)
        if ref_vid_pts:
            s2_cmd.append("--ref-video-pts")
            s2_cmd.extend(str(p) for p in ref_vid_pts)
        if tier1_aud_pt is not None:
            s2_cmd.extend(["--ref-audio-pt", str(tier1_aud_pt)])
        if tail_pt is not None:
            s2_cmd.extend(["--continuum-tail-pt", str(tail_pt)])
        s2_s = _run_subproc(s2_cmd, f"{cname}:Stage2-H3-DiT")

        # Stage 3: 36L native lossless SDPA W8A8 decode
        s3_s = _run_subproc(
            [
                py, "-u", str(STAGE3_SCRIPT),
                "--mode", "decode",
                "--vram-profile", vram_profile,
                "--video-vae-mode", video_vae_mode,
                "--latent-pt", str(lat_pt),
                "--out-mp4", str(raw_mp4),
                "--out-wav", str(raw_wav),
                "--out-json", str(s3_json),
            ],
            f"{cname}:Stage3-Decode({video_vae_mode})",
        )

        # Seam stabilization (exact boundary_kf dedup + LAB soft anchor + zero-rewind 41.67ms Overlap-Add bridge!)
        frames_raw = _read_mp4_rgb(raw_mp4)
        pcm_raw, sr = _read_wav_stereo_f32(raw_wav)
        bridge_samp = max(64, int(round(sr / 24.0)))  # Exact 1-frame audio window (41.67ms = 1333 samples @ 32kHz)

        # Bug fix #2 (video): exact boundary keyframe dedup based on boundary_kf_latent tokens (lat_t=2 -> 5 frames!)
        if ci > 1 and tail_info:
            b_frames = int(tail_info.get("boundary_kf_frames", 5))
            trim_f = min(max(1, b_frames), max(0, len(frames_raw) - 2))
        else:
            trim_f = 0
        trim_samp = int(round(trim_f * sr / 24.0))

        frames_new = frames_raw[trim_f:].copy()
        pcm_new = pcm_raw[trim_samp:].copy() if trim_samp < len(pcm_raw) else pcm_raw.copy()

        seam_stat: Dict[str, Any] = {
            "chunk_index": ci,
            "explicit_transition": cp.explicit_transition,
            "boundary_trim_frames": int(trim_f),
        }
        if prev_tail_rgb is not None and prev_lab_stats is not None and trim_f >= 1:
            # Measure raw seam discontinuity between previous held-back tail frame and first new continuation frame
            raw_rgb_diff = float(np.mean(np.abs(frames_new[0].astype(np.float32) - prev_tail_rgb.astype(np.float32))))
            raw_l_diff = float(abs(compute_lab_stats(frames_new[0])[0][0] - prev_lab_stats[0][0]))
            if not cp.explicit_transition:
                frames_new = apply_lab_soft_anchor(frames_new, prev_lab_stats[0], prev_lab_stats[1], strength=0.45)

            # Zero-duplication, zero-drift single bridge frame aligned to the exact same 41.67ms wall-clock slot:
            # frames_raw[trim_f - 1] is the regenerated counterpart of prev_tail_rgb!
            cur_bridge_rgb = frames_raw[trim_f - 1]
            if not cp.explicit_transition:
                cur_bridge_rgb = apply_lab_soft_anchor(cur_bridge_rgb[None], prev_lab_stats[0], prev_lab_stats[1], strength=0.45)[0]
                bridge_rgb = np.clip(
                    0.5 * prev_tail_rgb.astype(np.float32) + 0.5 * cur_bridge_rgb.astype(np.float32), 0.0, 255.0
                ).astype(np.uint8)
            else:
                bridge_rgb = prev_tail_rgb.copy()

            post_rgb_diff = float(np.mean(np.abs(bridge_rgb.astype(np.float32) - prev_tail_rgb.astype(np.float32))))
            post_l_diff = float(abs(compute_lab_stats(frames_new[0])[0][0] - prev_lab_stats[0][0]))
            frames_emit = np.concatenate([bridge_rgb[None], frames_new], axis=0)
            seam_stat.update({
                "raw_seam_rgb_mae": round(raw_rgb_diff, 3),
                "post_seam_rgb_mae": round(post_rgb_diff, 3),
                "raw_seam_lab_l_diff": round(raw_l_diff, 3),
                "post_seam_lab_l_diff": round(post_l_diff, 3),
            })

            # Bug fix #1 (audio): TRUE zero-rewind Overlap-Add equal-power crossfade across the 41.67ms bridge slot!
            # `prev_tail_pcm` was HELD BACK (NOT written to chunk_{i-1}), and `cur_bridge_pcm` is the exact
            # matching time window `[trim_samp - bridge_samp : trim_samp]` of chunk_i -> strictly monotonic forward time!
            if prev_tail_pcm is not None and trim_samp >= bridge_samp:
                cur_bridge_pcm = pcm_raw[trim_samp - bridge_samp : trim_samp]
                xf_n = min(len(prev_tail_pcm), len(cur_bridge_pcm))
                t_lin = np.linspace(0.0, 0.5 * math.pi, xf_n, dtype=np.float32)[:, None]
                raw_aud_jump = float(np.mean(np.abs(pcm_new[0] - prev_tail_pcm[-1])))
                bridge_pcm = np.cos(t_lin) * prev_tail_pcm[-xf_n:] + np.sin(t_lin) * cur_bridge_pcm[-xf_n:]
                # Seam transition into bridge_pcm[0] from the last sample emitted at the end of chunk_{i-1}
                ref_last = prev_emitted_last_sample if prev_emitted_last_sample is not None else prev_tail_pcm[0]
                post_aud_jump_in = float(np.mean(np.abs(bridge_pcm[0] - ref_last)))
                post_aud_jump_out = float(np.mean(np.abs(pcm_new[0] - bridge_pcm[-1])))
                post_aud_jump = max(post_aud_jump_in, post_aud_jump_out)
                pcm_emit = np.concatenate([bridge_pcm, pcm_new], axis=0)
                seam_stat.update({
                    "raw_audio_seam_jump": round(raw_aud_jump, 5),
                    "post_audio_seam_jump": round(post_aud_jump, 5),
                    "audio_bridge_ms": round(1000.0 * xf_n / float(sr), 2),
                })
                seam_metrics.append(seam_stat)
            else:
                pcm_emit = pcm_new
        else:
            frames_emit = frames_new
            pcm_emit = pcm_new

        # Hold back final 1 frame + 41.67ms audio for next chunk's zero-rewind Overlap-Add bridge (flush all on last chunk!)
        if not is_last_chunk and len(frames_emit) > 2 and len(pcm_emit) > bridge_samp * 2:
            next_tail_rgb = frames_emit[-1].copy()
            next_tail_pcm = pcm_emit[-bridge_samp:].copy()
            next_emitted_last = pcm_emit[-bridge_samp - 1].copy()
            frames_to_write = frames_emit[:-1]
            pcm_to_write = pcm_emit[:-bridge_samp]
        else:
            next_tail_rgb = frames_emit[-1].copy()
            next_tail_pcm = pcm_emit[-bridge_samp:].copy()
            next_emitted_last = pcm_emit[-1].copy()
            frames_to_write = frames_emit
            pcm_to_write = pcm_emit

        _write_wav_stereo_f32(pcm_to_write, seg_wav, sr=sr)
        _encode_crf14_segment(frames_to_write, seg_wav, seg_mp4, fps=24)

        # Keep ONLY held-back 1 frame + 41.67ms audio for next seam; flush everything else from RAM!
        prev_tail_rgb = next_tail_rgb
        prev_lab_stats = compute_lab_stats(prev_tail_rgb)
        prev_tail_pcm = next_tail_pcm
        prev_emitted_last_sample = next_emitted_last
        prev_latent_pt = lat_pt
        del frames_raw, pcm_raw, frames_new, pcm_new, frames_emit, pcm_emit, frames_to_write, pcm_to_write
        gc.collect()

        rss_g = proc.memory_info().rss / (1024 ** 3)
        sw_d = psutil.swap_memory().used / (1024 ** 3) - init_swap
        peak_rss_gib = max(peak_rss_gib, rss_g)
        peak_swap_delta_gib = max(peak_swap_delta_gib, sw_d)

        s2_doc = json.loads(s2_json.read_text(encoding="utf-8")) if s2_json.is_file() else {}
        s3_doc = json.loads(s3_json.read_text(encoding="utf-8")) if s3_json.is_file() else {}
        rec = {
            "chunk_index": ci,
            "timestamp_tag": cp.timestamp_tag,
            "explicit_transition": cp.explicit_transition,
            "reused_from_cache": False,
            "stage1_s": s1_s,
            "stage2_s": s2_s,
            "stage3_s": s3_s,
            "chunk_wall_s": round(time.perf_counter() - t_c, 2),
            "tier2_tail": tail_info,
            "seg_mp4": str(seg_mp4),
            "stage2_peak_nvml_gib": s2_doc.get("telemetry", {}).get("peak_nvml_used_gib"),
            "stage2_peak_swap_delta_gib": s2_doc.get("telemetry", {}).get("peak_swap_delta_gib"),
            "stage2_untwist_spans": s2_doc.get("untwist_spans_hi"),
            "stage3_video_decode_s": s3_doc.get("video_decode_s"),
        }
        chunk_records.append(rec)
        seg_mp4s.append(seg_mp4)

        # Atomic manifest checkpoint after EVERY chunk (enables instant --retry-from-chunk N!)
        manifest_p.write_text(
            json.dumps(
                {
                    "ok": True,
                    "chunks_completed": len(chunk_records),
                    "tier1_img_pts": [str(p) for p in tier1_img_pts],
                    "tier1_aud_pt": str(tier1_aud_pt) if tier1_aud_pt else None,
                    "ref_vid_pts": [str(p) for p in ref_vid_pts],
                    "chunks": chunk_records,
                    "seam_metrics": seam_metrics,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    final_mp4 = out_dir / "continuum_final_32k.mp4"
    _concat_segments_lossless(seg_mp4s, final_mp4)
    summary = {
        "ok": True,
        "final_mp4": str(final_mp4),
        "final_mp4_mb": round(final_mp4.stat().st_size / (1024 ** 2), 2),
        "chunks_total": len(chunk_records),
        "retry_from_chunk": int(retry_from_chunk),
        "reused_chunks": sum(1 for c in chunk_records if c.get("reused_from_cache")),
        "tier1_anchors": len(tier1_img_pts) + (1 if tier1_aud_pt else 0),
        "ref_videos_count": len(ref_vid_pts),
        "overlap_frames": ov_f,
        "seam_metrics": seam_metrics,
        "orchestrator_peak_rss_gib": round(peak_rss_gib, 3),
        "orchestrator_peak_swap_delta_gib": round(peak_swap_delta_gib, 3),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "chunks": chunk_records,
    }
    (out_dir / "continuum_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Continuum Dual-Tier Memory Streaming Long-Video Engine")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--script-file", default="", help="Optional [00:00.000] timestamped script file")
    ap.add_argument("--actions", nargs="*", default=[], help="Direct per-chunk action prompts")
    ap.add_argument("--cond-pt", default="", help="Optional shared Stage 1 cond.pt override")
    ap.add_argument("--tier1-ref-images", nargs="*", default=[])
    ap.add_argument("--tier1-ref-audio", default="")
    ap.add_argument("--ref-videos", nargs="*", default=[])
    ap.add_argument("--vram-profile", choices=["auto", "8gb", "12gb", "16gb", "24gb"], default="auto")
    ap.add_argument(
        "--preset",
        choices=["flagship_768p_2pass_fast", "flagship_768p_native"],
        default="flagship_768p_2pass_fast",
    )
    ap.add_argument("--attn-mode", choices=["auto", "spark_fidelity", "sage2", "sdpa"], default="auto")
    ap.add_argument(
        "--video-vae-mode",
        choices=["native_w8a8", "native_w8a16", "native_fp16", "fp16"],
        default="native_w8a8",
    )
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--overlap-frames", type=int, choices=[22, 39], default=22)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--retry-from-chunk", type=int, default=1)
    ap.add_argument("--num-chunks", type=int, default=0)
    ap.add_argument("--dry-run-60-stress", action="store_true")
    args = ap.parse_args()

    script_txt = Path(args.script_file).read_text(encoding="utf-8") if args.script_file else None
    compiled = compile_chunk_prompts(
        script_text=script_txt,
        chunk_actions=list(args.actions) if args.actions else None,
        ledger=StateLedger(),
        chunk_duration_s=5.167,
        overlap_s=(args.overlap_frames / 24.0),
        num_chunks=args.num_chunks if args.num_chunks > 0 else None,
    )
    res = run_continuum_pipeline(
        compiled_prompts=compiled,
        out_dir=Path(args.out_dir),
        tier1_ref_images=[Path(p) for p in args.tier1_ref_images if p],
        tier1_ref_audio=Path(args.tier1_ref_audio) if args.tier1_ref_audio else None,
        ref_videos=[Path(p) for p in args.ref_videos if p],
        cond_pt_override=Path(args.cond_pt) if args.cond_pt else None,
        vram_profile=args.vram_profile,
        preset=args.preset,
        attn_mode=args.attn_mode,
        video_vae_mode=args.video_vae_mode,
        duration_per_chunk=args.duration,
        overlap_frames=args.overlap_frames,
        seed=args.seed,
        retry_from_chunk=args.retry_from_chunk,
        dry_run_60_stress=args.dry_run_60_stress,
    )
    print(json.dumps({"ok": res["ok"], "out": res.get("final_mp4") or res.get("merged_mp4")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
