# CinemaCore H3 Unified v1.0.0

First public open-source release of **CinemaCore H3 Unified** — a standalone, zero-ComfyUI, 0-LoRA 768p + 32kHz Stereo audio-video inference engine, quantization surgery toolkit, and local darkroom film studio for MiniMax-H3.

## Verified Real-Hardware Benchmarks
Measured on **Windows 11 · Intel i7-14650HX · RTX 5070 Ti Laptop (11.94 GiB VRAM, SM120, quiet Office Mode 62–71W) · 16GB Single-Channel RAM**, 5.2s (124f) `1344×768` 24fps + 32kHz Stereo, **0-LoRA**:

| Mode | S2 Denoise | Pass 2 Steps | S3 36L SDPA VAE | Steady-State Total (S2+S3) | Peak NVML | Peak OS Swap | Flicker MAE |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **F2 (`flagship_768p_2pass_fast`)** | ~249.6s | `32.0s + 30.4s` | 112.0s (vid 92.5s) | **~6.4 min** | **8.470 GiB** | **0.000 GiB** | **1.462** |
| **F3 (`flagship_768p_native`)** | 491.9s | — *(18 native)* | 111.1s (vid 91.4s) | **10.39 min** | **10.155 GiB** | **0.000 GiB** | **1.540** |

## What's Inside v1.0.0
- **Dual 0-LoRA 768p Lossless Flagship Pipelines (`F2` & `F3`)**:
  - `flagship_768p_2pass_fast` achieves **41.41 dB PSNR / 0.9786 SSIM** vs lossless reference, with balanced 2-step Spark-H3 Pass 2 eliminating the previous 70.1s Step-2 spike.
  - `flagship_768p_native` runs 18-step pure native 1344×768 with lossless BF16 SDPA final-step polish.
- **Anti-Wax Photorealism Core**:
  - 5 protected DiT blocks (`0, 1, 25, 48, 49`) locked in lossless W8A16 (BF16 activations) + 45 SVDQuant W4A8 blocks.
  - 36-layer native VideoVAE locked in lossless `cuDNN SDPA` (`tile_size=256`, `tile_overlap=64`, `tile_batch=6`).
  - Bit-exact zero-`torch.roll` Spark-H3 (`max_abs_diff = 0.000000` on SM120) + conservative `Δ-Block K=5 (0.185)`.
- **Zero-Swap NVMe Direct I/O Streaming & 8GB–24GB+ Adaptive VRAM Profiles**:
  - Static 448 MiB pinned-RAM ring + dual GPU ping-pong buffers achieve **0.000 GiB OS Swap** on 16GB RAM systems.
  - Supports `--vram-profile auto|8gb|12gb|16gb|24gb` (full 50-block VRAM residency on 24GB+ GPUs).
- **Cross-GPU Hardening (RTX 30 / 40 / 50)**:
  - Automatic `compute_capability < (12, 0)` fallback to lossless native `cuDNN SDPA` + self-contained pure-PyTorch W4A8 fallback.
- **Continuum Dual-Tier Memory Long-Video Engine**:
  - Permanent Tier-1 Ref2VA identity/voiceprint anchors + Tier-2 sliding latent window handoff + 40ms equal-power 32kHz stereo crossfade.
- **Standalone Darkroom Web Studio (`web_h3/`, Port `8197`) + Optional Director v8-H3 (`Port 8087`)**:
  - Collapsible-rail cinema UI, 1Hz GPU/VRAM/RAM/Swap telemetry, Ref2VA uploads, HTTP Range streaming, automatic port-8087 VRAM release before rendering, and zero-crash degradation when no local GGUF is installed.
- **Reproducible Low-RAM Quantization Surgery (`surgery_h3/`)**:
  - Per-tensor streaming conversion from official MiniMax-H3 BF16 weights with `< 11 GiB` peak RAM.

## Compliance Notice
This release contains **source code only** (zero bundled model weights). MiniMax-H3 weights remain governed by the official MiniMax Community License and must be downloaded independently by users.
