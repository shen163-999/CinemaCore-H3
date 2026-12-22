# Third-Party Notices & Attributions

CinemaCore H3 Unified distributes **open-source inference, streaming, quantization surgery, and local web studio code only**. No third-party model weights, proprietary binaries, or upstream checkpoints are bundled in this Git repository; users download weights separately from their official sources and remain bound by the upstream licenses.

## Compliance & Model Weight Notice (MiniMax-H3)
- **MiniMax-H3 (FL2VA / Ref2VA / 36L VideoVAE / 32kHz Stereo AudioVAE)** — MiniMax (`https://huggingface.co/MiniMaxAI`). MiniMax-H3 model weights are governed by the official **MiniMax Community License**, which includes regional availability restrictions and commercial revenue/usage terms. Users must download MiniMax-H3 weights independently from official channels and comply with all upstream license terms.
- **Qwen3-VL-8B & Qwen3-8B** — Qwen Team, Alibaba Cloud (Apache-2.0). Used for Stage 1 conditioning and optional local Director v8-H3 GGUF expansion.
- **ClipProj-MiniMax-H3 (v3.1 MLP)** — Community projection weights (`NicoLab28/ClipProj-MiniMax-H3`). Subject to their upstream repository license.
- **MiniMax-H3 2D Latent Upscaler (`2d_conv_v1`)** — Community latent upscaler (`LBH-123-AI/Minimax_h3_latent_Upscaler`). Subject to its upstream license.

## Runtime Libraries & Optional Accelerators
- **PyTorch / TorchVision / TorchAudio** — BSD-3-Clause (`https://pytorch.org/`).
- **Hugging Face Transformers / Accelerate / Safetensors** — Apache-2.0.
- **comfy-kitchen** — Comfy-Org (`https://github.com/Comfy-Org/comfy-kitchen`). Provides CUDA/Triton W4A8/W8A8 quantized linear kernels.
- **Spark-H3 (Optional RTX 50 SM120 Accelerator)** — `zechengtang/Spark-H3`. Optional sparse attention accelerator for SM120 GPUs; automatically bypassed on RTX 30/40 (SM86/SM89) in favor of lossless PyTorch cuDNN SDPA.
- **SageAttention 2.x (Optional)** — Apache-2.0 (`https://github.com/thu-ml/SageAttention`).
- **llama.cpp (`llama-server`, Optional)** — MIT License (`https://github.com/ggml-org/llama.cpp`). Powers the optional isolated port-8087 Director v8-H3 GGUF bridge.
- **FFmpeg / FFprobe** — LGPL/GPL (`https://ffmpeg.org/`). Used for H.264 video muxing and 32kHz dual-channel stereo AAC audio encoding.
