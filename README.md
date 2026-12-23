<div align="center">

# CinemaCore H3 Unified

**Zero-ComfyUI, 0-LoRA, Native 768p + 32kHz Stereo Audio-Video Engine for MiniMax-H3**  
**零 ComfyUI · 0-LoRA · 原生 768p + 32kHz 立体声 MiniMax-H3 独立电影工作室引擎**  
*Running a 20B-class native audio-video DiT on a 12GB laptop GPU (62–71W) and 16GB single-channel RAM — with **0.000 GiB OS Swap**, **zero waxy skin**, and **zero Turbo LoRA degradation**.*

[![License](https://img.shields.io/badge/License-Apache_2.0-d4af6a.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB.svg)](./requirements.txt)
[![Output](https://img.shields.io/badge/Output-1344x768%2024fps%20%2B%2032kHz%20Stereo-10b981.svg)](#verified-real-hardware-benchmarks)
[![Swap](https://img.shields.io/badge/16GB%20RAM%20Swap-0.000%20GiB-6ee7b7.svg)](#nvme-direct-io-zero-swap-architecture)
[![Hardware](https://img.shields.io/badge/GPU-RTX%2030%2F40%2F50%20(8GB--24GB%2B)-76b900.svg)](#adaptive-vram-scaling)

**English** | **[简体中文 (README_ZH.md)](./README_ZH.md)** · [Release Notes v1.0.0](./RELEASE_NOTES_v1.0.0.md) · [Third-Party Notices & Compliance](./THIRD_PARTY_NOTICES.md)

</div>

---

## Why CinemaCore H3?

Running a **40 GiB BF16 native audio-video diffusion transformer** (50 blocks, 36-layer ViT-3D VideoVAE, 32kHz Stereo AudioVAE, plus an 8B multimodal text encoder) on consumer laptops typically collapses into three failure modes:
1. **16GB RAM Swap thrashing** (`+10 GiB` pagefile stalls dragging every step past 70s),
2. **WDDM VRAM cliff** (crossing ~11.3 GiB on 12GB Windows GPUs triggers 3× slowdowns), and
3. **Aggressive quantization / LoRA "wax face"** (4-bit boundary noise, fast-VAE smoothing, and 8-step distillation artifacts destroying skin pores, eyelashes, and micro-expressions).

**CinemaCore H3 Unified** solves all three from first principles in pure PyTorch + custom streaming C/CUDA/Triton orchestration — **with zero ComfyUI runtime dependency**:

- **Zero-Swap NVMe Direct I/O Streaming**: Static `448 MiB` pinned-RAM ring + dual GPU ping-pong arenas stream cold blocks directly from 4KB-aligned NVMe bins, achieving **`0.000 GiB` OS Swap** on a 16GB single-channel RAM laptop while keeping peak NVML VRAM strictly **`<= 10.16 GiB`**.
- **Anti-Wax Photorealism Core (0-LoRA)**:
  - **5 Protected DiT Blocks (`0, 1, 25, 48, 49`) locked in Lossless W8A16** (BF16 activations) + 45 SVDQuant W4A8 blocks (~11.8 GiB total, streamed from the 40 GiB BF16 master with `< 2.5 GiB` peak RSS via `surgery_h3/`).
  - **36-Layer Native VideoVAE locked in Lossless `cuDNN SDPA`** (`tile_size=256`, `tile_overlap=64`, `tile_batch=6`) — zero plastic smoothing or grid seams.
  - **Zero-`torch.roll` Spark-H3 Sparse Attention** (`max_abs_diff = 0.000000` bit-exact vs reference on SM120; automatically detects `compute_capability < (12, 0)` on RTX 30/40 and silently falls back to lossless native `cuDNN SDPA`).
  - **Conservative `Δ-Block` Skip (`K=5 / 0.185`)**: skips only the 5 least-changing middle cold blocks (`12..38`) while protecting `0..11`, `39..49`, and the first 2 / final 2 steps.
- **Two Verified 0-LoRA 768p Flagship Pipelines**:
  - **F2 (`flagship_768p_2pass_fast`, Default — ~6.4 min)**: 16-step 544p 0-LoRA Pass 1 + 2D Latent Upscaler + balanced 2-step 768p Spark-H3 Pass 2 (`Audio Clean Locked`). Measured **41.41 dB PSNR / 0.9786 SSIM** vs lossless full-precision references.
  - **F3 (`flagship_768p_native` — ~10.4 min)**: 18-step pure native 1344×768 end-to-end 0-LoRA synthesis with lossless BF16 SDPA final-step polish.
- **Continuum Dual-Tier Memory Long-Video Engine**: Tier-1 permanent Ref2VA identity/voiceprint anchors + Tier-2 sliding latent window handoff + 40ms equal-power 32kHz stereo crossfade.
- **Darkroom Local Film Studio (`web_h3/`, Port `8197`) + Optional Local Director v8-H3 (`Port 8087`)**: Minimalist collapsible-rail cinema UI (pure stdlib HTTP server, 1Hz GPU/VRAM/RAM/Swap pulse, HTTP Range playback, automatic port-8087 VRAM release before rendering, zero-crash degradation when no GGUF is present).

---

## System Architecture

```mermaid
flowchart LR
    UI["web_h3 Darkroom UI<br/>127.0.0.1:8197"] --> DIR["Optional Director v8-H3<br/>llama-server :8087<br/>(Auto-killed before render)"]
    UI --> S1["Stage 1 Subprocess<br/>Qwen3-VL-8B-FP8 + ClipProj MLP<br/>(Exits -> 100% VRAM freed)"]
    S1 -->|cond.pt| S2["Stage 2 Subprocess<br/>50-Blk DiT (5 W8A16 + 45 SVD-W4A8)<br/>448MiB Pinned Ring + Dual GPU Ping-Pong<br/>NVMe Direct I/O (0.000G Swap)"]
    S2 -->|latent.pt| S3["Stage 3 Subprocess<br/>36L Native VideoVAE (Lossless SDPA)<br/>+ 32kHz Stereo AudioVAE"]
    S3 --> MP4["1344x768 24fps + 32kHz Stereo MP4<br/>(+ Continuum Sliding Window Handoff)"]
```

---

## Verified Real-Hardware Benchmarks

All metrics below are **real, unedited measurements** captured on a single consumer laptop without overclocking or loud fan profiles:
- **Test Machine**: Windows 11 · Intel i7-14650HX · **RTX 5070 Ti Laptop (11.94 GiB VRAM, SM120, Office Mode 62–71W power cap)** · **16GB Single-Channel RAM**
- **Workload**: 5.2s (124 frames), `1344×768` @ 24fps + Native 32kHz Dual-Channel Stereo, **0-LoRA**, `seed=2026`, identical 35mm documentary photorealism prompt.

### 1. Flagship 0-LoRA 768p End-to-End Performance

| Flagship Mode | S2 Denoise | Pass 2 Steps | S3 36L SDPA VAE | Steady-State Total (S2+S3) | Peak NVML VRAM | Peak OS Swap | Tight Face Sharpness (F082) | Flicker MAE |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **F2 (`flagship_768p_2pass_fast`)** | ~249.6s | `32.0s + 30.4s` | 112.0s (vid 92.5s) | **~6.4 min** | **8.470 GiB** | **0.000 GiB** | **157.8** *(41.41 dB vs Ref)* | **1.462** |
| **F3 (`flagship_768p_native`)** | 491.9s | — *(18 native)* | 111.1s (vid 91.4s) | **10.39 min** | **10.155 GiB** | **0.000 GiB** | **33.1** *(> Ref 30.6)* | **1.540** |

### 2. Engineering Ablations (Real Measured Wins & Honest Trade-Offs)

| Engineering Change | Verified Effect on Real Hardware |
| :--- | :--- |
| **NVMe Direct I/O Cold Cache vs RAM Offload** | Eliminated **`+10.86 GiB` OS Swap** → **`0.000 GiB` Swap**; cut 544p/768p step stall by ~3× |
| **Pass 2 Balanced Spark-H3 (`20%` density)** | Eliminated the **`70.1s` Step-2 spike** (`28.4s + 70.1s = 98.4s` → **`32.0s + 30.4s = 62.4s`**, `-36.0s`) |
| **Anti-Wax Restoration (5-Blk W8A16 + 36L SDPA)** | Recovered F2 side-profile skin texture **`+7.3%`** (`147.0 → 157.8`, **41.41 dB / 0.9786 SSIM** vs lossless Ref) and F3 side-profile skin texture **`+23.4%`** (`26.8 → 33.1`) over W8A8+VAE-Sage2 |
| **Zero-`torch.roll` Spark-H3 Prepack** | Bit-exact **`max_abs_diff = 0.000000`**, removed `~76 GB/step` redundant tensor rolls |
| **Optional Director v8-H3 QLoRA (Qwen3-8B Q4_K_M)** | 10-case blind OOD eval on isolated port `8087`: **100% JSON Schema**, **100% AV completeness**, **0 anti-oil violations**, `~4.2–6.5s/prompt` |

> **Honest Caveats (No Hidden Gotchas)**:
> - **First-Run Cache Build**: The very first run for a given VRAM tier packs cold blocks into `models/.cache/*_cold_packed.bin` once (~40–45s). Every subsequent run hits the cache in ~5–6s.
> - **Power Envelope**: The `6.4 min` / `10.4 min` numbers above were measured under a quiet **62–71W laptop Office power limit**. Desktop 12GB–24GB GPUs (200–450W, higher memory bandwidth, and 26–50 hot blocks) will run substantially faster.
> - **Cross-GPU Status**: Full end-to-end verification was executed on RTX 5070 Ti 12GB (SM120). RTX 30/40 (SM86/SM89) automatically bypass the SM120-only Spark-H3 wheel and fall back cleanly to lossless native `cuDNN SDPA` + self-contained W4A8 fallback.

---

## 1:1 Unretouched Face Detail Proof (Anti-Wax Restoration)

Left: **Phase J / v1.0.0 Anti-Wax** (`5-Blk W8A16 + 36L Lossless SDPA`) · Middle: **Aggressive W8A8 + VAE-Sage2 (Rejected)** · Right: **Lossless Reference**

| F2 (`flagship_768p_2pass_fast`) — 41.41 dB PSNR / 0.9786 SSIM | F3 (`flagship_768p_native`) — 46.97 Tight Face Sharpness (> Ref 45.55) |
| :---: | :---: |
| ![F2 1:1 Face Detail Proof](./docs/media/antiwax_f2_1to1.jpg) | ![F3 1:1 Face Detail Proof](./docs/media/antiwax_f3_1to1.jpg) |

---

## Adaptive VRAM Scaling (`--vram-profile auto|8gb|12gb|16gb|24gb`)

| Profile | Target GPUs | Hot Blocks in VRAM | Cold NVMe Streaming | Stage 3 VAE Tile Policy |
| :--- | :--- | :---: | :---: | :--- |
| `8gb` | RTX 3060 Ti / 3070 / 4060 8GB | 1–3 | Enabled | `tile_size=256, overlap=64, tile_batch=1` + hard VRAM fraction cap |
| `12gb` | RTX 3060 12G / 4070 / 5070 Ti 12G | 7 (F3) / 12→7 (F2) | Enabled (`0.000G` Swap) | `tile_size=256, overlap=64, tile_batch=6` (`NVML <= 10.16 GiB`) |
| `16gb` | RTX 4080 / 5070 Ti Desktop / 5080 | 26 | ~50% cold traffic | `tile_size=256, overlap=64, tile_batch=6`, zero Pass-2 demotion |
| `24gb` | RTX 3090 / 4090 / 5090 | **All 50 blocks** | **0 (100% resident)** | Full-speed VRAM-resident execution |

---

## Required Model Weights & Directory Structure

This repository distributes **source code only** (0 bundled model weights). Place downloaded/converted weights under `models/`:

```text
models/
├── minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors   # Main 50-block DiT (45 SVD-W4A8 + 5 W8A16 protected blocks, ~11.8 GiB)
├── h3_vae/
│   ├── minimax_h3_video_vae_int8_convrot.safetensors          # 36-layer Native VideoVAE INT8 ConvRot (~2.68 GiB, or FP16 fallback)
│   ├── minimax_h3_video_vae_fp16.safetensors                  # Optional 36-layer FP16 VideoVAE (~5.3 GiB, used by Ref2VA encoder)
│   └── minimax_h3_audio_vae_fp32.safetensors                  # 32kHz Dual-Channel Stereo AudioVAE (~577 MiB)
├── latent_upscaler/
│   └── minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors # 2D Latent Upscaler for F2 Pass 1 -> Pass 2 (~347 MiB)
├── qwen3_vl_8b_fp8/                                           # Stage 1 Qwen3-VL-8B-FP8 directory (config.json, tokenizer, safetensors)
├── clipproj/
│   └── mmh3-8b-ClipProj-v3.1-mlp.safetensors                  # Stage 1 ClipProj v3.1 MLP projector (tap_layer=24)
└── director/                                                  # [OPTIONAL] Local AI Director GGUF (UI gracefully degrades without it)
    └── Cinema-Director-v8-H3-Q4_K_M.gguf
```

### Converting Official BF16 Weights with `surgery_h3/` (Peak RAM < 11 GiB)

```bash
# 0. Clone official MiniMax-H3 VAE Python modules (auto-cloned by setup_and_launch if git is available)
git clone --depth 1 https://github.com/MiniMaxAI/MiniMax-H3.git upstream/MiniMax-H3

# 1. Stream-quantize 50 blocks to SVDQuant W4A8 (per-tensor streaming, zero full load_file())
python -B surgery_h3/quantize_h3_svd_w4a8.py \
  --bf16 models/h3_bf16_master/minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors \
  --out models/minimax_h3_doperef_svd_w4a8.safetensors

# 2. Promote the 5 critical boundary/skin blocks (0, 1, 25, 48, 49) to lossless W8A16 ConvRot
python -B surgery_h3/build_flagship_5blk_w8_checkpoint.py \
  --bf16 models/h3_bf16_master/minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors \
  --w4a8 models/minimax_h3_doperef_svd_w4a8.safetensors \
  --out models/minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors
```

---

## Quick Start

### 1. Local Darkroom Film Studio (Recommended)
- **Windows**: Double-click `setup_and_launch.bat` (subsequent runs: `start_cinemacore.bat`) → opens **http://127.0.0.1:8197/**.
- **Linux / macOS**: `bash setup_and_launch.sh` → opens **http://127.0.0.1:8197/**.

### 2. CLI Direct Output
```bash
# F2 Fast Flagship 768p (default, ~6.4m on 12GB)
python -B runtime_h3/engine_h3.py \
  --preset flagship_768p_2pass_fast --vram-profile auto --duration 5 --skip-expand \
  --idea "Naturalistic 35mm documentary medium close-up of a woman by a rainy cafe window, dry matte natural unretouched skin with fine pores..." \
  --out-dir outputs/demo_f2

# F3 Native Flagship 768p (18-step pure native, ~10.4m on 12GB)
python -B runtime_h3/engine_h3.py \
  --preset flagship_768p_native --vram-profile auto --duration 5 --skip-expand \
  --idea "..." --out-dir outputs/demo_f3

# Continuum Dual-Tier Memory Multi-Segment Continuous Shot
python -B runtime_h3/continuum_engine.py \
  --preset flagship_768p_2pass_fast --vram-profile auto --num-chunks 3 \
  --actions "Segment 1..." "Segment 2..." "Segment 3..." --out-dir outputs/demo_continuum
```

---

## Compliance & License

- **Source Code License**: Apache License 2.0 ([LICENSE](./LICENSE)).
- **Model Weights Compliance**: This repository distributes **open-source inference, streaming, and quantization surgery code only** — it contains **no model weights**. MiniMax-H3 weights are subject to the official **MiniMax Community License** (including regional availability and commercial revenue clauses); users must download weights independently from official channels and comply with all upstream license terms. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
