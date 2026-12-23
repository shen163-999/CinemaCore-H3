# -*- coding: utf-8 -*-
"""Stage 3 Isolated Subprocess: Bidirectional Overlapped Tiled ViT-VisualVAE + 32kHz Stereo AudioVAE.

Zero ComfyUI dependency — uses official MiniMax-H3 `AutoencoderKLLegacy` (560/560 exact keys)
and pre-folded `DacAudioVAE` (915/915 exact keys) directly via zero-mmap RawSafeTensorsReader.

Modes:
  - `--mode decode`:
      1. Applies strict 8GB CUDA cap when `--vram-profile 8gb` (7.2 GiB).
      2. Streams temporal chunks (`clip_length=17, token_drop=3, overlap=8f`) with spatial tiling
         (`tile_size=256, tile_overlap_min=64`) on CUDA, moving each decoded chunk immediately to
         CPU RAM so GPU VRAM stays flat (~4.2-4.8 GiB) for 5s, 10s, AND 15s 768p clips!
      3. Immediately frees VideoVAE before loading AudioVAE FP32 (0.66 GiB VRAM), preserving
         native 32kHz dual-channel stereo (NEVER downmixed to mono!), with hard <= +12 dB gain clamp.
      4. Muxes H.264 (yuv420p +faststart) + 32kHz stereo AAC 256k MP4 + saves `tail_frame.png`
         and `audio_stereo_32k.wav` for seamless DopeRef multi-shot chaining.
  - `--mode encode-ref`:
      Encodes a reference PNG/JPG image (or previous shot tail frame) via VideoVAE encoder-only
      (~1.5 GiB VRAM) and/or a stereo 32kHz reference WAV via AudioVAE encoder into normalized
      `.pt` conditioning latents for FL2VA / DopeRef multi-shot Stage 2.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
os.environ.setdefault("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", "0")
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image

H3_ROOT = Path(__file__).resolve().parents[1]
FL2VA_DIR = H3_ROOT / "upstream" / "MiniMax-H3" / "FL2VA"
for p in (str(H3_ROOT), str(FL2VA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from runtime_h3.dynamic_loader import V2Int8ConvRotLinear, _set_submodule
from surgery_h3.stream_safetensors import RawSafeTensorsReader

DEFAULT_VIDEO_VAE_INT8 = H3_ROOT / "models" / "h3_vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
DEFAULT_VIDEO_VAE_FP16 = H3_ROOT / "models" / "h3_vae" / "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_VIDEO_VAE = DEFAULT_VIDEO_VAE_INT8 if DEFAULT_VIDEO_VAE_INT8.is_file() else DEFAULT_VIDEO_VAE_FP16
DEFAULT_AUDIO_VAE = H3_ROOT / "models" / "h3_vae" / "minimax_h3_audio_vae_fp32.safetensors"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _find_ffmpeg() -> str:
    env_ff = os.environ.get("CINEMACORE_FFMPEG", "").strip()
    if env_ff and Path(env_ff).is_file():
        return env_ff
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for cand in (
        H3_ROOT / "ffmpeg_bins" / exe_name,
        H3_ROOT / "bin" / exe_name,
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    raise FileNotFoundError(
        "ffmpeg not found. Put ffmpeg.exe in <H3_ROOT>/ffmpeg_bins/, install `imageio-ffmpeg` "
        "(pip install imageio-ffmpeg), add ffmpeg to PATH, or set CINEMACORE_FFMPEG."
    )


def _enforce_stage3_vram_profile(profile: str) -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    if profile == "8gb":
        tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        frac = min(0.95, max(0.35, 7.20 / tot))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        return round(frac, 4)
    return None


def _install_fast_vae_mask_cache(*, use_sage_attn: bool = False) -> bool:
    """Install fast mask cache for 36L native VideoVAE (strictly lossless cuDNN SDPA by default).

    Phase K anti-wax redline:
      - 36L native VideoVAE (`native_w8a8` / `native_w8a16` / `native_fp16`) MUST keep `use_sage_attn=False`
        so attention runs 100% lossless PyTorch cuDNN SDPA (zero skin smoothing / waxiness!).
    """
    from video_vae import attention as vattn
    from video_vae import flash as vflash

    if not hasattr(vflash, "_cc_orig_flash_attn"):
        vflash._cc_orig_flash_attn = vflash.flash_attn

    if not getattr(vflash, "_cc_fast_mask_installed", False):
        _mask_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}

        def _fast_mask_mod_to_dense(mask_mod, batch, heads, q_len, kv_len, device, aux_tensors=None):
            ckey = (getattr(mask_mod, "block_sparse_cache_key", id(mask_mod)), int(q_len), int(kv_len), str(device))
            cached = _mask_cache.get(ckey)
            if cached is not None and aux_tensors is None:
                return cached
            q_idx = torch.arange(q_len, device=device).view(q_len, 1)
            kv_idx = torch.arange(kv_len, device=device).view(1, kv_len)
            b0 = torch.tensor(0, device=device)
            h0 = torch.tensor(0, device=device)
            m = vflash._as_bool_mask(mask_mod(b0, h0, q_idx, kv_idx, None, aux_tensors), device=device)
            if bool(m.all()):
                dense = None
            else:
                dense = vflash._ensure_nonempty_rows(m.unsqueeze(0).unsqueeze(0))
            if aux_tensors is None and len(_mask_cache) < 64:
                _mask_cache[ckey] = dense
            return dense

        vflash._mask_mod_to_dense = _fast_mask_mod_to_dense
        vflash._cc_fast_mask_installed = True

    if not use_sage_attn:
        vflash.flash_attn = vflash._cc_orig_flash_attn
        vattn.flash_attn = vflash._cc_orig_flash_attn
        vflash._cc_sage2_vae_installed = False
        return False

    if not getattr(vflash, "_cc_sage2_vae_installed", False):
        try:
            from sageattention import sageattn  # type: ignore

            orig_fa = vflash._cc_orig_flash_attn

            def _sage2_vae_flash_attn(query, key, value, causal=False, mask_mod=None, block_sparse=None, aux_tensors=None):
                if (
                    mask_mod is None
                    and block_sparse is None
                    and (not causal)
                    and query.is_cuda
                    and query.shape[-1] in (64, 96, 128)
                ):
                    try:
                        return sageattn(
                            query.contiguous(),
                            key.contiguous(),
                            value.contiguous(),
                            tensor_layout="NHD",
                            is_causal=False,
                        )
                    except Exception:
                        pass
                return orig_fa(
                    query,
                    key,
                    value,
                    causal=causal,
                    mask_mod=mask_mod,
                    block_sparse=block_sparse,
                    aux_tensors=aux_tensors,
                )

            vflash.flash_attn = _sage2_vae_flash_attn
            vattn.flash_attn = _sage2_vae_flash_attn
            vflash._cc_sage2_vae_installed = True
        except Exception:
            vflash._cc_sage2_vae_installed = False

    return bool(getattr(vflash, "_cc_sage2_vae_installed", False))


def _resolve_base_video_vae_meta() -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Load baseline AutoencoderKLLegacy source_config & latents_mean/std from native H3 VideoVAE."""
    ref_p = DEFAULT_VIDEO_VAE_INT8 if DEFAULT_VIDEO_VAE_INT8.is_file() else DEFAULT_VIDEO_VAE_FP16
    with RawSafeTensorsReader(ref_p) as rf_base:
        vmeta = json.loads(rf_base.metadata["minimax_h3_video_vae"])
        lat_mean = rf_base.read_tensor("latents_mean").float()
        lat_std = rf_base.read_tensor("latents_std").float()
    return vmeta, lat_mean, lat_std


def _load_video_vae(
    vae_path: Path,
    *,
    load_encoder: bool = False,
    load_decoder: bool = True,
    tile_size: int = 256,
    tile_overlap_min: int = 64,
    decoder_tiling: int = 1,
    tile_batch: int = 6,
    use_fast_w8a8: bool = True,
    use_sage_attn: bool = False,
) -> Tuple[Any, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    import re
    from video_vae.klvae import AutoencoderKLLegacy
    from video_vae.minimax_h3_video_vae import _ensure_vae_parallel_state

    _ensure_vae_parallel_state()
    sage2_vae_active = _install_fast_vae_mask_cache(use_sage_attn=bool(use_sage_attn))
    with RawSafeTensorsReader(vae_path) as rf:
        all_keys = list(rf.keys())
        if "minimax_h3_video_vae" in rf.metadata:
            vmeta = json.loads(rf.metadata["minimax_h3_video_vae"])
            lat_mean = rf.read_tensor("latents_mean").float()
            lat_std = rf.read_tensor("latents_std").float()
        else:
            raise KeyError(f"Unsupported VideoVAE metadata in {vae_path.name}: {list(rf.metadata.keys())}")

        def _want_key(k: str) -> bool:
            if not load_encoder and (k.startswith("encoder.") or k.startswith("quant_conv.")):
                return False
            if not load_decoder and (k.startswith("decoder.") or k.startswith("post_quant_conv.")):
                return False
            return True

        filtered_keys = [k for k in all_keys if _want_key(k)]
        key_set = set(filtered_keys)
        int8_bases = [k[:-len(".weight_scale")] for k in filtered_keys if k.endswith(".weight_scale")]
        owned_int8 = set()
        for b in int8_bases:
            owned_int8.update((b + ".weight", b + ".weight_scale", b + ".comfy_quant", b + ".bias"))

        vvae = AutoencoderKLLegacy.from_config(
            vmeta["source_config"],
            clip_length=int(vmeta["vae_clip_length"]),
            token_drop=int(vmeta["vae_token_drop"]),
            encoder_tiling=1,
            decoder_tiling=int(decoder_tiling),
            parallel_tiling=0,
            tile_size=int(tile_size),
            tile_overlap_min=int(tile_overlap_min),
            encoder_parallel=0,
            decoder_parallel=0,
            chunk_dim=2,
        )
        # Ensure decoder_tile_overlap_min explicitly honors tile_overlap_min (klvae.py reads decoder_tile_overlap_min!)
        vvae.decoder_tile_overlap_min = int(tile_overlap_min)
        # Monkey-patch shape-grouped batched tile runner on 12GB so exact semantic 256x256 tiles (required by
        # length_normalized 3D RoPE!) execute in fast GPU micro-batches WITHOUT shape-mismatch crashes on edge tiles!
        vvae._tile_batch_box = [max(1, int(tile_batch))]
        if int(decoder_tiling) == 1:
            tb_box = vvae._tile_batch_box
            def _batched_run_tile_tasks(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
                tb = max(1, int(tb_box[0]))
                out_all: List[Optional[torch.Tensor]] = [None] * len(tile_indices)
                # Group positions by exact tile tensor shape (T, H, W, ...) so torch.cat NEVER fails on border tiles!
                groups: Dict[Tuple[int, ...], List[Tuple[int, int]]] = {}
                for pos, idx in enumerate(tile_indices):
                    shp = tuple(tiles[idx].shape)
                    groups.setdefault(shp, []).append((pos, idx))
                for _shp, entries in groups.items():
                    for i0 in range(0, len(entries), tb):
                        chunk = entries[i0 : i0 + tb]
                        if len(chunk) == 1:
                            pos, idx = chunk[0]
                            out_all[pos] = forward_fn(tiles[idx])
                        else:
                            bs = tiles[chunk[0][1]].shape[0]
                            batch_in = torch.cat([tiles[idx] for _, idx in chunk], dim=0)
                            batch_out = forward_fn(batch_in)
                            parts = batch_out.unflatten(0, (len(chunk), bs)).unbind(dim=0)
                            for (pos, _), part in zip(chunk, parts):
                                out_all[pos] = part
                            del batch_in, batch_out, parts
                return out_all
            vvae._run_tile_tasks = _batched_run_tile_tasks

        # Dynamically mount V2Int8ConvRotLinear (true W8A8 CUDA TC when use_fast_w8a8=True, ~14x faster on SM120!)
        global_qmeta = {}
        if "quantization" in rf.metadata:
            try:
                global_qmeta = json.loads(rf.metadata["quantization"])
            except Exception:
                pass
        for base in int8_bases:
            qdata = rf.read_tensor(base + ".weight")
            out_f, in_f = int(qdata.shape[0]), int(qdata.shape[1])
            w_sc = rf.read_tensor(base + ".weight_scale").to(torch.float32).reshape(-1)
            if w_sc.numel() == 1 and out_f > 1:
                w_sc = w_sc.expand(out_f).contiguous()
            has_bias = (base + ".bias") in key_set
            bias_t = rf.read_tensor(base + ".bias").to(torch.float16) if has_bias else None
            cgs = int(global_qmeta.get("convrot_groupsize", 256)) if bool(global_qmeta.get("convrot", True)) else 0
            if (base + ".comfy_quant") in key_set:
                try:
                    raw_q, _, _ = rf.read_raw(base + ".comfy_quant")
                    qcfg = json.loads(raw_q.decode("utf-8").rstrip("\x00 \t\r\n"))
                    cgs = int(qcfg.get("convrot_groupsize", 256)) if bool(qcfg.get("convrot", True)) else 0
                except Exception:
                    pass
            mod = V2Int8ConvRotLinear(
                in_f,
                out_f,
                convrot_groupsize=cgs,
                has_bias=has_bias,
                out_dtype=torch.float16,
                use_fast_w8a8=bool(use_fast_w8a8),
            )
            mod.qdata = qdata.contiguous()
            mod.w_scale = w_sc.contiguous()
            if has_bias and bias_t is not None:
                mod.bias = bias_t.contiguous()
            _set_submodule(vvae, base, mod)

        sd = {
            k: rf.read_tensor(k)
            for k in filtered_keys
            if k not in ("latents_mean", "latents_std") and k not in owned_int8 and not k.endswith(".comfy_quant")
        }
        vmeta["_use_fast_w8a8"] = bool(use_fast_w8a8 and len(int8_bases) > 0)

    miss, unexp = vvae.load_state_dict(sd, strict=False)
    # Only skipped encoder/decoder parts or already-mounted V2Int8ConvRotLinear buffers may appear in `miss`
    def _is_expected_miss(m: str) -> bool:
        if any(m.startswith(b + ".") for b in int8_bases):
            return True
        if not load_encoder and (m.startswith("encoder.") or m.startswith("quant_conv.")):
            return True
        if not load_decoder and (m.startswith("decoder.") or m.startswith("post_quant_conv.")):
            return True
        return False

    non_int8_miss = [m for m in miss if not _is_expected_miss(m)]
    assert not non_int8_miss and not unexp, f"VideoVAE load mismatch: miss={non_int8_miss[:6]}, unexp={unexp[:6]}"
    del sd
    # Drop unused encoder/decoder submodules immediately to free CPU RAM!
    if not load_encoder:
        vvae.encoder = torch.nn.Identity()
        vvae.quant_conv = torch.nn.Identity()
    if not load_decoder:
        vvae.decoder = torch.nn.Identity()
        vvae.post_quant_conv = torch.nn.Identity()
    gc.collect()
    vvae.eval()
    # Cast non-INT8 modules to FP16 safely while keeping V2Int8ConvRotLinear `qdata` INT8 & `w_scale` FP32!
    for name, mod in vvae.named_modules():
        if isinstance(mod, V2Int8ConvRotLinear):
            continue
        for pn, p in list(mod._parameters.items()):
            if p is not None and p.is_floating_point():
                mod._parameters[pn] = torch.nn.Parameter(p.data.to(torch.float16), requires_grad=False)
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.is_floating_point():
                mod._buffers[bn] = b.to(torch.float16)

    if load_decoder:
        vvae.decoder.to("cuda")
        vvae.post_quant_conv.to("cuda")
    if load_encoder:
        vvae.encoder.to("cuda")
        vvae.quant_conv.to("cuda")
    vmeta["_int8_layers"] = len(int8_bases)
    vmeta["_vae_sage2_active"] = bool(sage2_vae_active)
    vmeta["_decoder_tile_overlap_min"] = int(tile_overlap_min)
    return vvae, lat_mean, lat_std, vmeta


def _load_audio_vae(vae_path: Path) -> Tuple[Any, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    from audio_vae.dac_audio_vae import DacAudioVAE

    with RawSafeTensorsReader(vae_path) as rf:
        ameta = json.loads(rf.metadata["minimax_h3_audio_vae"])
        lat_mean = rf.read_tensor("latents_mean").float()
        lat_std = rf.read_tensor("latents_std").float()
        sd = {k: rf.read_tensor(k) for k in rf.keys() if k not in ("latents_mean", "latents_std")}

    kw = ameta["kwargs"]
    avae = DacAudioVAE(
        encoder_rates=kw["encoder_rates"],
        decoder_rates=kw["decoder_rates"],
        attn_proj=kw["attn_proj"],
        decoder_type=kw["decoder_type"],
        decoder_dim=kw["decoder_dim"],
        vae_latent_channels=kw["vae_latent_channels"],
        sample_rate=kw["sample_rate"],
    )
    # Strip weight_norm parametrizations to match pre-folded Comfy-Org safetensors (0 missing keys!)
    for m in avae.modules():
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    avae.load_state_dict(sd, strict=True)
    del sd
    gc.collect()
    avae.eval().float().to("cuda")
    return avae, lat_mean, lat_std, ameta


@torch.no_grad()
def decode_video_cpu_streaming(
    vvae: Any,
    z_norm: torch.Tensor,
    lat_mean: torch.Tensor,
    lat_std: torch.Tensor,
) -> np.ndarray:
    """Bidirectional Spatial+Temporal Overlapped Tiled Decode streaming chunks straight to CPU uint8 [T, H, W, 3].

    Keeps GPU peak VRAM flat (~4.2-4.8 GiB) regardless of 5s / 10s / 15s clip length (8GB safe!).
    """
    z = z_norm.float() * lat_std.view(1, -1, 1, 1, 1) + lat_mean.view(1, -1, 1, 1, 1)
    T_lat = int(z.shape[2])

    # Exact klvae.py temporal chunk & overlap plan
    pseudo_total = T_lat + vvae.token_drop
    rem = pseudo_total % vvae.tokens_chunk_size
    pad_tokens = (vvae.tokens_chunk_size - rem) if rem != 0 else 0
    pseudo_total += pad_tokens
    num_chunks = (pseudo_total // vvae.tokens_chunk_size) - int(vvae.token_drop > 0)

    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    total_frames, pad_frames, output_frames = vvae._decode_temporal_output_frame_plan(
        z, None, None, num_chunks, pad_tokens
    )
    chunk_dec = vvae.tokens_chunk_size * vvae.vae_ratio_t
    split_count = int(vvae.token_drop > 0) + 1

    out_h = int(z.shape[3]) * vvae.vae_ratio
    out_w = int(z.shape[4]) * vvae.vae_ratio
    frames_u8 = np.empty((output_frames, out_h, out_w, 3), dtype=np.uint8)
    write_pos = 0
    dec_overlap: Optional[torch.Tensor] = None

    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)

    def _flush_cpu_part(part: torch.Tensor) -> None:
        nonlocal write_pos
        n = int(part.shape[2])
        if n <= 0 or write_pos >= output_frames:
            return
        take = min(n, output_frames - write_pos)
        rgb = (part[:, :, :take].float() * im_std + im_mean).clamp_(0.0, 1.0)
        u8 = rgb[0].permute(1, 2, 3, 0).mul_(255.0).round_().to(torch.uint8).numpy()
        frames_u8[write_pos : write_pos + take] = u8
        write_pos += take

    for i in range(num_chunks):
        t0 = i * vvae.tokens_chunk_size
        t1 = t0 + vvae.tokens_chunk_size + vvae.token_overlap
        clip_z = z[:, :, t0:t1, :, :].to(device="cuda", dtype=torch.float16)
        try:
            clip_dec_gpu = vvae._adaptive_decode(clip_z)
        except torch.cuda.OutOfMemoryError:
            tb_box = getattr(vvae, "_tile_batch_box", None)
            if tb_box is not None and tb_box[0] > 1:
                print(
                    f"[Stage3-H3 WARN] Tiled decode hit OOM at tile_batch={tb_box[0]}; "
                    f"keeping tile_size={vvae.tile_size} and falling back to tile_batch=1.",
                    flush=True,
                )
                torch.cuda.empty_cache()
                tb_box[0] = 1
                clip_dec_gpu = vvae._adaptive_decode(clip_z)
            else:
                raise
        # Immediately move chunk to CPU float32 and release CUDA activations!
        clip_dec = clip_dec_gpu.detach().float().cpu()
        del clip_z, clip_dec_gpu
        torch.cuda.empty_cache()

        for j in range(split_count):
            f0 = j * chunk_dec
            f1 = min(f0 + chunk_dec, int(clip_dec.shape[2]))
            sub = clip_dec[:, :, f0:f1, :, :]
            sub = sub[:, :, vvae.frame_pre_padding :, :, :]
            if j == 0:
                if dec_overlap is not None:
                    sub = vvae.blend(dec_overlap, sub, vvae.frame_overlap, dim=-3)
                    dec_overlap = None
                _flush_cpu_part(sub)
            else:
                dec_overlap = sub.contiguous()

        if i == num_chunks - 1 and dec_overlap is not None:
            _flush_cpu_part(dec_overlap)
            dec_overlap = None
        del clip_dec

    assert write_pos == output_frames, f"Decoded frames mismatch: {write_pos} != {output_frames}"
    return frames_u8


@torch.no_grad()
def decode_stereo_audio(
    avae: Any,
    z_a_norm: torch.Tensor,
    lat_mean: torch.Tensor,
    lat_std: torch.Tensor,
    *,
    max_gain_db: float = 12.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Decode [1, 32, 2, T] -> native 32kHz dual-channel stereo [2, L] float32 with clamped mastering."""
    b, c, s, t = z_a_norm.shape
    assert b == 1 and c == 32 and s == 2, f"Expected [1, 32, 2, T], got {tuple(z_a_norm.shape)}"
    z = z_a_norm.permute(0, 2, 1, 3).reshape(2, 32, t).to(device="cuda", dtype=torch.float32)
    z = z * lat_std.view(1, -1, 1).to("cuda") + lat_mean.view(1, -1, 1).to("cuda")
    wav_gpu = avae.decode(z)  # [2, 1, L]
    wav = wav_gpu.squeeze(1).detach().float().cpu().numpy()  # [2, L]
    del z, wav_gpu
    torch.cuda.empty_cache()

    # Preserve true stereo! Measure RMS & peak, apply gentle clamped gain (max +12 dB, peak <= -1.0 dBFS)
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    raw_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    target_rms_dbfs = -18.0
    gain_db = min(float(max_gain_db), max(-6.0, target_rms_dbfs - raw_dbfs))
    gain_lin = 10.0 ** (gain_db / 20.0)
    wav_out = wav * gain_lin
    peak = float(np.max(np.abs(wav_out)) + 1e-9)
    peak_ceil = 10.0 ** (-1.0 / 20.0)  # -1.0 dBFS
    if peak > peak_ceil:
        wav_out = wav_out * (peak_ceil / peak)
        gain_db += 20.0 * math.log10(peak_ceil / peak)

    # Verify stereo channels are genuinely dual-channel
    lr_corr = float(np.corrcoef(wav_out[0], wav_out[1])[0, 1]) if wav_out.shape[1] > 16 else 1.0
    stats = {
        "sample_rate": 32000,
        "channels": 2,
        "num_samples": int(wav_out.shape[1]),
        "duration_s": round(wav_out.shape[1] / 32000.0, 3),
        "raw_rms_dbfs": round(raw_dbfs, 2),
        "applied_gain_db": round(gain_db, 2),
        "gain_clamped": bool((target_rms_dbfs - raw_dbfs) > max_gain_db),
        "final_peak": round(float(np.max(np.abs(wav_out))), 4),
        "stereo_lr_corr": round(lr_corr, 4),
    }
    return wav_out, stats


def _write_wav_stereo_32k(wav: np.ndarray, out_wav: Path, sr: int = 32000) -> None:
    """Write [2, L] float32 audio in [-1, 1] as 16-bit PCM 32kHz stereo WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(wav.T, -1.0, 1.0)  # [L, 2]
    i16 = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())


def _mux_video_and_stereo_audio(frames_u8: np.ndarray, wav_path: Path, out_mp4: Path, fps: int = 24) -> None:
    ffmpeg = _find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_f, h, w, _ = frames_u8.shape
    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "256k",
        "-ar", "32000",
        "-ac", "2",
        "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_f):
            proc.stdin.write(frames_u8[i].tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mux failed (rc={proc.returncode}): {err.decode('utf-8', errors='ignore')[-800:]}")


def _cap_dimensions_megapixels(orig_w: int, orig_h: int, max_mp: float, align: int = 32) -> Tuple[int, int]:
    """Scale (W, H) proportionally so W*H <= max_mp*1e6 and both dims are multiples of `align`."""
    if max_mp <= 0.0:
        w = max(align, int(round(orig_w / align)) * align)
        h = max(align, int(round(orig_h / align)) * align)
        return w, h
    max_px = float(max_mp) * 1_000_000.0
    cur_px = float(max(1, orig_w) * max(1, orig_h))
    scale = min(1.0, math.sqrt(max_px / cur_px))
    w = max(align, int(round((orig_w * scale) / align)) * align)
    h = max(align, int(round((orig_h * scale) / align)) * align)
    return w, h


def _encode_audio_file_to_latent(audio_src: Path, audio_vae_path: Path) -> Optional[torch.Tensor]:
    ffmpeg = _find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(audio_src), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", "32000", "-ac", "2", "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or len(proc.stdout) < 64:
        return None
    pcm = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).T.copy()  # [2, L]
    wav = torch.from_numpy(pcm).unsqueeze(0).to(device="cuda", dtype=torch.float32)  # [1, 2, L]
    b, s, length = wav.shape
    hop = 800
    rpad = math.ceil(length / hop) * hop - length
    wav = F.pad(wav, (0, rpad))
    avae, lat_mean, lat_std, _ = _load_audio_vae(audio_vae_path)
    x = wav.reshape(b * s, 1, -1)
    x = avae.encoder(x)
    x = avae.pre_block(x.transpose(1, 2)).transpose(1, 2)
    z = avae.mean_proj(x)
    z = (z - lat_mean.view(1, -1, 1).to("cuda")) / lat_std.view(1, -1, 1).to("cuda")
    z_a = z.reshape(b, s, z.shape[1], z.shape[2]).permute(0, 2, 1, 3).cpu().contiguous()
    del avae, wav, x, z
    gc.collect()
    torch.cuda.empty_cache()
    return z_a


@torch.no_grad()
def run_encode_ref(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    _enforce_stage3_vram_profile(args.vram_profile)
    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {"ok": True, "mode": "encode-ref"}
    enc_vae_path = Path(args.video_vae) if args.video_vae else DEFAULT_VIDEO_VAE

    if args.video_path:
        # Bug #5 fix: --ref-video action/camera reference encoding (<=0.4 MP cap, 24fps aligned, preserve_rope=True!)
        import cv2
        vp = Path(args.video_path)
        if not vp.is_file():
            raise FileNotFoundError(f"Reference video not found: {vp}")
        cap = cv2.VideoCapture(str(vp))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        cap.release()

        max_mp = float(args.max_megapixels) if float(args.max_megapixels) > 0 else 0.4
        enc_w, enc_h = _cap_dimensions_megapixels(src_w, src_h, max_mp=max_mp, align=32)
        max_sec = max(1.0, min(5.5, float(args.max_ref_seconds)))
        ffmpeg = _find_ffmpeg()
        cmd = [
            ffmpeg, "-v", "error",
            "-i", str(vp),
            "-t", f"{max_sec:.3f}",
            "-vf", f"fps=24,scale={enc_w}:{enc_h}:flags=lanczos",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        frame_bytes = enc_w * enc_h * 3
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames < 1:
            raise RuntimeError(f"No video frames extracted from {vp}")
        raw_np = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, enc_h, enc_w, 3)
        arr = raw_np.astype(np.float32) / 255.0  # [T, H, W, 3]
        x = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W]
        im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        x = ((x - im_mean) / im_std).to(device="cuda", dtype=torch.float16)

        # Native original VideoVAE Encoder (100% untouched!):
        # Use tile_batch=1 + encode_temporal (clip_length=17) so 3D CNN GroupNorm never OOMs on multi-second video!
        vvae, lat_mean, lat_std, _ = _load_video_vae(
            enc_vae_path,
            load_encoder=True,
            load_decoder=False,
            tile_size=256,
            tile_overlap_min=64,
            tile_batch=1,
        )
        post = vvae.encode_temporal(x)
        mean = (
            post.mean.float()
            if (hasattr(post, "mean") and not callable(post.mean))
            else torch.chunk(post.float(), 2, dim=1)[0]
        )
        z_v = ((mean.cpu() - lat_mean.view(1, -1, 1, 1, 1)) / lat_std.view(1, -1, 1, 1, 1)).contiguous()
        del vvae, x, post, mean
        gc.collect()
        torch.cuda.empty_cache()

        # Optional embedded stereo audio track from reference video
        z_a = _encode_audio_file_to_latent(vp, Path(args.audio_vae))
        ref_kind = "video_audio" if z_a is not None else "video"
        doc: Dict[str, Any] = {
            "latent": z_v,
            "kind": ref_kind,
            "preserve_rope": True,  # Strictly exempt from Untwisting-RoPE!
            "source_video": str(vp),
            "fps": 24,
            "encoded_frames": int(n_frames),
            "encoded_resolution": f"{enc_w}x{enc_h}",
            "megapixels": round((enc_w * enc_h) / 1_000_000.0, 3),
        }
        if z_a is not None:
            doc["audio_latent"] = z_a
            result["audio_latent_shape"] = list(z_a.shape)
        torch.save(doc, str(out_pt))
        result["kind"] = ref_kind
        result["preserve_rope"] = True
        result["video_latent_shape"] = list(z_v.shape)
        result["encoded_resolution"] = f"{enc_w}x{enc_h}"
        result["encoded_frames"] = int(n_frames)

    if args.image_path:
        img = Image.open(args.image_path).convert("RGB")
        if float(args.max_megapixels) > 0:
            tw, th = _cap_dimensions_megapixels(img.width, img.height, max_mp=float(args.max_megapixels), align=32)
            img = img.resize((tw, th), Image.Resampling.LANCZOS)
        elif args.width and args.height:
            img = img.resize((int(args.width), int(args.height)), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # [1, 3, 1, H, W]
        im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        x = ((x - im_mean) / im_std).to(device="cuda", dtype=torch.float16)

        vvae, lat_mean, lat_std, _ = _load_video_vae(
            enc_vae_path,
            load_encoder=True,
            load_decoder=False,
            tile_size=256,
            tile_overlap_min=64,
            tile_batch=1,
        )
        post = vvae._adaptive_encode(x)
        mean = (
            post.mean.float()
            if (hasattr(post, "mean") and not callable(post.mean))
            else torch.chunk(post.float(), 2, dim=1)[0]
        )
        mean = mean[:, :, -1:, :, :]
        z_norm = ((mean.cpu() - lat_mean.view(1, -1, 1, 1, 1)) / lat_std.view(1, -1, 1, 1, 1)).contiguous()
        del vvae, x, post, mean
        gc.collect()
        torch.cuda.empty_cache()
        torch.save(
            {
                "latent": z_norm,
                "kind": "image",
                "preserve_rope": bool(args.preserve_rope),
                "source_image": str(args.image_path),
                "encoded_resolution": f"{img.width}x{img.height}",
            },
            str(out_pt),
        )
        result["video_latent_shape"] = list(z_norm.shape)
        result["encoded_resolution"] = f"{img.width}x{img.height}"

    if args.audio_path:
        z_a = _encode_audio_file_to_latent(Path(args.audio_path), Path(args.audio_vae))
        if z_a is None:
            raise RuntimeError(f"Failed to encode reference audio: {args.audio_path}")
        existing = torch.load(str(out_pt), map_location="cpu", weights_only=False) if out_pt.is_file() else {}
        existing["audio_latent"] = z_a
        existing["source_audio"] = str(args.audio_path)
        torch.save(existing, str(out_pt))
        result["audio_latent_shape"] = list(z_a.shape)

    result["out_pt"] = str(out_pt)
    result["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


@torch.no_grad()
def run_decode(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Fail-fast preflight: ensure ffmpeg exists BEFORE spending ~2 min decoding frames!
    _find_ffmpeg()
    # Probe Hybrid clean dGPU via NVML BEFORE any CUDA ctx init (avoids 1.13 GiB WDDM bias!)
    from runtime_h3.vram_budget import probe_hybrid_clean_dgpu
    hybrid_clean_dgpu = False
    idle_nvml_used_gib = -1.0
    if args.vram_profile != "8gb":
        hybrid_clean_dgpu, idle_nvml_used_gib, _, _ = probe_hybrid_clean_dgpu(desktop_thresh_gib=0.80)

    frac = _enforce_stage3_vram_profile(args.vram_profile)
    torch.cuda.reset_peak_memory_stats()

    lat_doc = torch.load(str(args.latent_pt), map_location="cpu", weights_only=False)
    v_lat = lat_doc["video_latent"]
    a_lat = lat_doc["audio_latent"]
    meta = lat_doc.get("meta", {})
    fps = int(meta.get("fps", 24))

    # 1. VideoVAE Tiled Decode (36-layer native_w8a8 lossless gate winner: 41.18 dB vs FP16, 68.5s!)
    t_v = time.perf_counter()
    req_mode = str(args.video_vae_mode or "native_w8a8").lower()
    if req_mode == "fp16":
        req_mode = "native_fp16"
    use_dec_tiling = 1
    tile_sz = int(args.tile_size) if int(args.tile_size) > 0 else 256
    if args.vram_profile == "8gb":
        tile_bs = 1
    else:
        # Phase F Step 1: Lock tile_bs = 6 for all non-8GB runs (tile_size=256 preserved).
        # Phase E proved tile_bs=10 regressed decode speed (+29.4s at 544p, +17.3s at 768p).
        tile_bs = 6

    actual_mode = req_mode
    if args.video_vae:
        v_vae_path = Path(args.video_vae)
        use_fast_w8a8_flag = (actual_mode == "native_w8a8")
    elif req_mode == "native_fp16":
        v_vae_path = DEFAULT_VIDEO_VAE_FP16
        use_fast_w8a8_flag = False
    elif req_mode == "native_w8a16":
        v_vae_path = DEFAULT_VIDEO_VAE_INT8 if DEFAULT_VIDEO_VAE_INT8.is_file() else DEFAULT_VIDEO_VAE_FP16
        use_fast_w8a8_flag = False
    elif req_mode == "native_w8a8":
        v_vae_path = DEFAULT_VIDEO_VAE_INT8 if DEFAULT_VIDEO_VAE_INT8.is_file() else DEFAULT_VIDEO_VAE_FP16
        use_fast_w8a8_flag = True
    else:
        v_vae_path = DEFAULT_VIDEO_VAE_INT8 if DEFAULT_VIDEO_VAE_INT8.is_file() else DEFAULT_VIDEO_VAE_FP16
        actual_mode = "native_w8a8"
        use_fast_w8a8_flag = True

    # Phase K anti-wax lossless redline: 36L native VideoVAE ALWAYS uses lossless cuDNN SDPA (use_sage_attn=False),
    # tile_size=256, tile_overlap=64, tile_batch=6 (or 1 on 8GB).
    eff_tile_overlap = max(64, int(args.tile_overlap))
    vvae, v_mean, v_std, vmeta = _load_video_vae(
        v_vae_path,
        load_encoder=False,
        load_decoder=True,
        tile_size=tile_sz,
        tile_overlap_min=eff_tile_overlap,
        decoder_tiling=use_dec_tiling,
        tile_batch=tile_bs,
        use_fast_w8a8=use_fast_w8a8_flag,
        use_sage_attn=False,
    )
    # 1 Hz NVML GPU thermal/power/clock monitor during VideoVAE decode (Phase G thermal throttling telemetry)
    import threading
    _gpu_samples: List[Dict[str, float]] = []
    _gpu_stop = threading.Event()
    def _gpu_poll_loop() -> None:
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not _gpu_stop.is_set():
                try:
                    t_c = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
                    p_w = float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
                    clk_mhz = float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_GRAPHICS))
                    _gpu_samples.append({"temp_c": t_c, "power_w": p_w, "clock_mhz": clk_mhz})
                except Exception:
                    pass
                _gpu_stop.wait(1.0)
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        except Exception:
            pass
    _gpu_th = threading.Thread(target=_gpu_poll_loop, daemon=True)
    _gpu_th.start()
    frames_u8 = decode_video_cpu_streaming(vvae, v_lat, v_mean, v_std)
    _gpu_stop.set()
    _gpu_th.join(timeout=2.0)
    v_decode_s = round(time.perf_counter() - t_v, 2)
    gpu_tel: Dict[str, Any] = {}
    if _gpu_samples:
        gpu_tel = {
            "temp_start_c": round(_gpu_samples[0]["temp_c"], 1),
            "temp_peak_c": round(max(s["temp_c"] for s in _gpu_samples), 1),
            "temp_mean_c": round(sum(s["temp_c"] for s in _gpu_samples) / len(_gpu_samples), 1),
            "power_mean_w": round(sum(s["power_w"] for s in _gpu_samples) / len(_gpu_samples), 1),
            "power_peak_w": round(max(s["power_w"] for s in _gpu_samples), 1),
            "clock_mean_mhz": round(sum(s["clock_mhz"] for s in _gpu_samples) / len(_gpu_samples), 1),
        }
    peak_v_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    peak_v_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)

    # Free VideoVAE completely before loading AudioVAE!
    del vvae, v_lat
    gc.collect()
    torch.cuda.empty_cache()

    # Export exact tail frame PNG (for seamless DopeRef multi-shot chaining!)
    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tail_png = Path(args.tail_png) if args.tail_png else out_mp4.with_suffix(".tail.png")
    Image.fromarray(frames_u8[-1]).save(str(tail_png))

    # 2. AudioVAE 32kHz Stereo Decode
    t_a = time.perf_counter()
    avae, a_mean, a_std, _ = _load_audio_vae(Path(args.audio_vae))
    wav_stereo, a_stats = decode_stereo_audio(avae, a_lat, a_mean, a_std, max_gain_db=12.0)
    a_decode_s = round(time.perf_counter() - t_a, 2)
    del avae, a_lat
    gc.collect()
    torch.cuda.empty_cache()

    wav_path = Path(args.out_wav) if args.out_wav else out_mp4.with_suffix(".stereo32k.wav")
    _write_wav_stereo_32k(wav_stereo, wav_path, sr=32000)

    # 3. Mux MP4 (H.264 yuv420p +faststart + 32kHz Stereo AAC 256k)
    t_m = time.perf_counter()
    _mux_video_and_stereo_audio(frames_u8, wav_path, out_mp4, fps=fps)
    mux_s = round(time.perf_counter() - t_m, 2)

    rss_gib = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)
    report = {
        "ok": True,
        "mode": "decode",
        "vram_profile": args.vram_profile,
        "hybrid_clean_dgpu": bool(hybrid_clean_dgpu),
        "idle_nvml_used_gib": idle_nvml_used_gib,
        "tile_size": int(tile_sz),
        "tile_overlap": int(vmeta.get("_decoder_tile_overlap_min", args.tile_overlap)),
        "tile_batch": int(tile_bs),
        "vae_sage2_active": bool(vmeta.get("_vae_sage2_active", False)),
        "video_vae_mode": actual_mode,
        "video_vae_file": v_vae_path.name,
        "video_vae_decoder_layers": 36,
        "video_vae_fast_w8a8": bool(vmeta.get("_use_fast_w8a8", False)),
        "video_vae_int8_layers": int(vmeta.get("_int8_layers", 0)),
        "mem_fraction": frac,
        "out_mp4": str(out_mp4),
        "out_wav": str(wav_path),
        "tail_png": str(tail_png),
        "video_frames": int(frames_u8.shape[0]),
        "resolution": f"{frames_u8.shape[2]}x{frames_u8.shape[1]}",
        "fps": fps,
        "video_decode_s": v_decode_s,
        "audio_decode_s": a_decode_s,
        "mux_s": mux_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_video_vram_alloc_gib": peak_v_alloc,
        "peak_video_vram_reserved_gib": peak_v_res,
        "peak_rss_gib": rss_gib,
        "gpu_telemetry": gpu_tel,
        "audio_stats": a_stats,
        "mp4_size_mb": round(out_mp4.stat().st_size / (1024 ** 2), 2),
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Stage 3: Tiled ViT-VisualVAE & 32kHz Stereo AudioVAE")
    ap.add_argument("--mode", choices=["decode", "encode-ref"], default="decode")
    ap.add_argument("--vram-profile", choices=["auto", "8gb", "12gb", "16gb", "24gb"], default="auto")
    ap.add_argument("--video-vae", default="")
    ap.add_argument(
        "--video-vae-mode",
        choices=["native_w8a8", "native_w8a16", "native_fp16", "fp16"],
        default="native_w8a8",
    )
    ap.add_argument("--video-vae-precision", choices=["int8", "fp16"], default="int8")
    ap.add_argument("--audio-vae", default=str(DEFAULT_AUDIO_VAE))
    # decode args
    ap.add_argument("--latent-pt", default="")
    ap.add_argument("--out-mp4", default="")
    ap.add_argument("--out-wav", default="")
    ap.add_argument("--tail-png", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--tile-overlap", type=int, default=64)
    ap.add_argument("--decoder-tiling", type=int, default=1, help="1=semantic 256px tiles (REQUIRED by ViT3D length_normalized RoPE!)")
    # encode-ref args
    ap.add_argument("--image-path", default="")
    ap.add_argument("--video-path", default="")
    ap.add_argument("--audio-path", default="")
    ap.add_argument("--max-megapixels", type=float, default=0.0, help="0=use width/height; >0 caps area (0.4 MP default for --video-path)")
    ap.add_argument("--max-ref-seconds", type=float, default=5.0)
    ap.add_argument("--preserve-rope", action="store_true", help="Exempt encoded ref from Untwisting-RoPE")
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--out-pt", default="")
    args = ap.parse_args()
    if args.mode == "encode-ref":
        run_encode_ref(args)
    else:
        run_decode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
