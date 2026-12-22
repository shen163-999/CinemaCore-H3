<div align="center">

# CinemaCore H3 Unified（中文文档）

**零 ComfyUI · 0-LoRA · 原生 768p + 32kHz 立体声 MiniMax-H3 独立电影工作室引擎**  
*在一台 **RTX 5070 Ti 12GB 笔记本（办公档 62–71W 限功）+ 16GB 单通道内存** 上，以 **`0.000 GiB` 系统 Swap**、**无蜡像磨皮**、**零蒸馏 LoRA 污染** 稳定跑通 20B 级原生音画扩散模型。*

[![License](https://img.shields.io/badge/License-Apache_2.0-d4af6a.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB.svg)](./requirements.txt)
[![Output](https://img.shields.io/badge/输出规格-1344x768%2024fps%20%2B%2032kHz%20立体声-10b981.svg)](#真实硬件实测数据)
[![Swap](https://img.shields.io/badge/16GB%20内存%20Swap-0.000%20GiB-6ee7b7.svg)](#核心工程架构)
[![Hardware](https://img.shields.io/badge/显卡适配-RTX%2030%2F40%2F50%20(8GB--24GB%2B)-76b900.svg)](#多显存档位自适应)

[English README](./README.md) · [版本发布说明 v1.0.0](./RELEASE_NOTES_v1.0.0.md) · [第三方开源与权重合规声明](./THIRD_PARTY_NOTICES.md)

</div>

---

## 为什么做 CinemaCore H3？

在消费级显卡与 16GB 内存笔记本上直接运行 **40 GiB BF16 原生音画 DiT**（50 层 Transformer + 36 层 ViT-3D VideoVAE + 32kHz 立体声 AudioVAE + 8B 多模态文本编码器），传统框架几乎必然撞上三堵硬墙：
1. **16GB 内存狂刷硬盘 Swap**：冷权重滞留内存引发 `+10 GiB` 虚拟内存抖动，单步从十几秒拖垮到 70+ 秒；
2. **Windows WDDM 显存悬崖**：12GB 卡一旦逼近 ~11.3 GiB 即发生隐式共享显存溢出，速度骤降 3 倍；
3. **暴力压缩与蒸馏带来的“蜡像脸”**：4-bit 关键层粗糙底噪、轻量化 VAE 磨皮、以及 8 步 Turbo LoRA 导致毛孔、睫毛与细微表情坍塌。

**CinemaCore H3 Unified** 从底层 PyTorch + CUDA/Triton 内存调度与三段子进程隔离重构整条链路，**彻底脱离 ComfyUI 运行时**：

- **NVMe Direct I/O 零 Swap 流式引擎**：仅常驻 `448 MiB` 静态 CPU 锁页环 + GPU 双乒乓槽，4KB 对齐直读 NVMe 冷权重缓存，在 16GB 单通道内存笔记本上实测 **`0.000 GiB` 系统 Swap**、峰值显存严格锁定 **`<= 10.16 GiB`**。
- **去蜡像无损画质核心（全程 0-LoRA）**：
  - **头尾中枢 5 保护块（`0, 1, 25, 48, 49`）强制无损 `W8A16`**（BF16 激活）+ 其余 45 层 SVDQuant W4A8（成品约 11.8 GiB，配套 `surgery_h3/` 逐张量流式压制，16GB 内存机器峰值 RSS `< 2.5 GiB` 即可复现）。
  - **36 层原版 VideoVAE 强制无损 `cuDNN SDPA`**（`tile_size=256`, `tile_overlap=64`, `tile_batch=6`），拒绝任何轻量化 VAE 或近似注意力磨皮。
  - **零 `torch.roll` Spark-H3 稀疏注意力**：SM120 上与原版位级等价（`max_abs_diff = 0.000000`），省去 `~76 GB/步` 无效搬运；在 RTX 30/40（SM86/SM89）上自动检测 `cap < (12, 0)` 并静默回落原生无损 `cuDNN SDPA`，零架构报错。
  - **保守 `Δ-Block` 冷层跳算（`K=5 / 0.185`）**：仅跳过中段 `12..38` 变化最小的 5 个冷块，死保 `0..11`、`39..49` 与首尾各 2 步全算。
- **双旗舰 0-LoRA 768p 无损直出**：
  - **F2（`flagship_768p_2pass_fast`，默认主力 ~6.4 分钟）**：16 步 544p 0-LoRA Pass 1 + 2D 潜空间放大 + Pass 2 双步均衡 768p 精修（音频无损锁定），相对无损标杆达到 **41.41 dB PSNR / 0.9786 SSIM**。
  - **F3（`flagship_768p_native`，极致原生 ~10.4 分钟）**：18 步全程原生 1344×768 0-LoRA 生成 + 末步无损 BF16 SDPA 收口。
- **Continuum 双层记忆连续长镜头**：Tier-1 永久 Ref2VA 人物/声纹锚点 + Tier-2 原生音画潜空间滑窗接龙 + 40ms 等功率立体声交叉淡化，长视频不换脸、无爆音。
- **极简暗房独立本地电影工作室（`web_h3/`，端口 `8197`）+ 可选本地导演小模型（端口 `8087`）**：零构建纯标准库 HTTP 服务，可折叠双侧栏 + 底部悬浮导演坞，1Hz GPU/VRAM/RAM/Swap 脉搏监控；开拍前自动关闭 `8087` 释放 100% 显存，无本地 GGUF 时自动优雅降级不报错。

---

## 核心工程架构

```mermaid
flowchart LR
    UI["web_h3 极简暗房工作室<br/>127.0.0.1:8197"] --> DIR["可选 Director v8-H3<br/>llama-server :8087<br/>(渲染前强制关闭释放100%显存)"]
    UI --> S1["Stage 1 独立子进程<br/>Qwen3-VL-8B-FP8 + ClipProj MLP<br/>(退出即释放 100% 显存)"]
    S1 -->|cond.pt| S2["Stage 2 独立子进程<br/>50块 DiT (5 W8A16 + 45 SVD-W4A8)<br/>448MiB 锁页环 + GPU 双乒乓<br/>NVMe Direct I/O (0.000G Swap)"]
    S2 -->|latent.pt| S3["Stage 3 独立子进程<br/>36L 原版 VideoVAE (无损 SDPA)<br/>+ 32kHz 立体声 AudioVAE"]
    S3 --> MP4["1344×768 24fps + 32kHz 立体声 MP4<br/>(+ Continuum 多镜滑窗续写)"]
```

---

## 真实硬件实测数据

以下全部数据均来自真实单机连续实测，**零美化、零造假、零超频**：
- **测试平台**：Windows 11 · Intel i7-14650HX · **RTX 5070 Ti Laptop（11.94 GiB 显存，SM120，办公安静档 62–71W 功耗墙）** · **16GB 单通道内存**
- **统一基准**：5.2 秒（124 帧），`1344×768` @ 24fps + 原生 32kHz 双声道立体声，**0-LoRA**，`seed=2026`，同条 35mm 纪实写实人像提示词。

### 1. 双旗舰 0-LoRA 768p 端到端实测

| 旗舰模式 | S2 纯去噪 | Pass 2 步时 | S3 36L 无损解码 | 缓存稳态总耗时 (S2+S3) | NVML 峰值显存 | 峰值系统 Swap | 侧脸 F082 同框锐度 | 闪烁 MAE |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **F2 (`flagship_768p_2pass_fast`)** | ~249.6s | `32.0s + 30.4s` | 112.0s (视频 92.5s) | **~6.4 分钟** | **8.470 GiB** | **0.000 GiB** | **157.8** *(41.41 dB vs 标杆)* | **1.462** |
| **F3 (`flagship_768p_native`)** | 491.9s | — *(18 步全原生)* | 111.1s (视频 91.4s) | **10.39 分钟** | **10.155 GiB** | **0.000 GiB** | **33.1** *(超越标杆 30.6)* | **1.540** |

### 2. 关键工程优化实测收益与坦诚说明

| 优化项 | 真机实测收益 |
| :--- | :--- |
| **NVMe Direct I/O 冷缓存 vs 内存卸载** | 彻底消灭 **`+10.86 GiB` 硬盘 Swap** → **`0.000 GiB` Swap**，消除 3× 掉速 |
| **Pass 2 双步均衡 Spark-H3（20% 密度）** | 彻底根治末步 `70.1s` 毛刺（`28.4s + 70.1s = 98.4s` → **`32.0s + 30.4s = 62.4s`**，立省 36 秒） |
| **去蜡像恢复（5 保护块 W8A16 + 36L SDPA）** | 相对激进 W8A8+VAE-Sage2，F2 侧脸皮肤纹理恢复 **`+7.3%`**（**41.41 dB / 0.9786 SSIM** 逼近无损标杆），F3 侧脸纹理提升 **`+23.4%`**（`26.8 → 33.1`） |
| **零 `torch.roll` Spark-H3 预打包** | **`max_abs_diff = 0.000000`** 绝对位级等价，消除 `~76 GB/步` 无效张量搬运 |
| **可选 Director v8-H3 导演模型（Qwen3-8B Q4_K_M）** | 隔离端口 `8087` 10 条 OOD 盲测：**JSON Schema 100%**、**音画字段完整率 100%**、**反油光违禁词 0**，单次扩写 `4.2–6.5s` |

> **坦诚边界说明（不吹牛、不藏坑）**：
> - **首次运行建缓存**：首次在某一显存档位渲染时，引擎会把冷块一次性打包到 `models/.cache/*_cold_packed.bin`（约 40–45 秒）；此后每次出片均为缓存秒级命中（~5–6 秒）。
> - **功耗前提**：以上 `6.4 分钟` / `10.4 分钟` 实测于安静的**笔记本办公档 62–71W 功耗墙**；桌面端 12GB–24GB 显卡（200–450W 功耗 + 26–50 块热驻留）实测速度会显著更快。
> - **跨卡实测状态**：当前全链路实机验证完成于 RTX 5070 Ti 12GB（SM120）；RTX 30/40（SM86/SM89）代码层已做好 `cap < (12, 0)` 自动静默回落无损 `cuDNN SDPA` 与自包含 W4A8 兜底，不会触发 SM120 内核报错。

---

## 1:1 人脸微细节实拍铁证（去蜡像恢复对比）

左列：**v1.0.0 去蜡像版**（5 保护块 W8A16 + 36L 无损 SDPA）｜中列：**激进 W8A8 + VAE-Sage2（已淘汰）**｜右列：**无损画质标杆**

| F2 (`flagship_768p_2pass_fast`) — PSNR 41.41 dB / SSIM 0.9786 | F3 (`flagship_768p_native`) — 紧致同框锐度 46.97（超越标杆 45.55） |
| :---: | :---: |
| ![F2 1:1 人脸裁切对比](./docs/media/antiwax_f2_1to1.jpg) | ![F3 1:1 人脸裁切对比](./docs/media/antiwax_f3_1to1.jpg) |

---

## 多显存档位自适应（`--vram-profile auto|8gb|12gb|16gb|24gb`）

| 档位 | 适用显卡 | 显存热驻留块数 | NVMe 冷流 | Stage 3 解码策略 |
| :--- | :--- | :---: | :---: | :--- |
| `8gb` | RTX 3060 Ti / 3070 / 4060 8GB | 1–3 块 | 开启 | `tile_size=256, overlap=64, tile_batch=1` + 显存硬上限防爆 |
| `12gb` | RTX 3060 12G / 4070 / 5070 Ti 12G | 7 块 (F3) / 12→7 块 (F2) | 开启（`0.000G` Swap） | `tile_size=256, overlap=64, tile_batch=6`（`NVML <= 10.16 GiB`） |
| `16gb` | RTX 4080 / 5070 Ti 桌面版 / 5080 | 26 块 | 搬运量减半 | `tile_size=256, overlap=64, tile_batch=6`，Pass 2 免降级 |
| `24gb` | RTX 3090 / 4090 / 5090 | **全 50 块常驻** | **0 搬运（100% 驻留）** | 满血显存常驻高速直出 |

---

## 模型权重清单与目录结构

本仓库**仅包含开源推理与权重手术代码，不含任何模型权重文件**。请从官方渠道下载并放入 `models/`：

```text
models/
├── minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors   # 主扩散 DiT（45层 SVD-W4A8 + 5保护块 W8A16，约 11.8 GiB）
├── h3_vae/
│   ├── minimax_h3_video_vae_int8_convrot.safetensors          # 36层原版 VideoVAE INT8 ConvRot（约 2.68 GiB）
│   ├── minimax_h3_video_vae_fp16.safetensors                  # 可选 36层 FP16 原版 VideoVAE（约 5.3 GiB，Ref2VA 编码复用）
│   └── minimax_h3_audio_vae_fp32.safetensors                  # 32kHz 双声道立体声 AudioVAE（约 577 MiB）
├── latent_upscaler/
│   └── minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors # F2 专用 2D 潜空间放大器（约 347 MiB）
├── qwen3_vl_8b_fp8/                                           # Stage 1 Qwen3-VL-8B-FP8 目录
├── clipproj/
│   └── mmh3-8b-ClipProj-v3.1-mlp.safetensors                  # Stage 1 ClipProj v3.1 MLP 映射器（tap_layer=24）
└── director/                                                  # 【可选】本地导演小模型 GGUF（缺失时优雅降级，不影响直出）
    └── Cinema-Director-v8-H3-Q4_K_M.gguf
```

### 使用 `surgery_h3/` 从官方原版 BF16 权重一键转换（峰值内存 `< 11 GiB`）

```bash
# 第零步：拉取官方 MiniMax-H3 VAE 源码（setup_and_launch 会自动拉取）
git clone --depth 1 https://github.com/MiniMaxAI/MiniMax-H3.git upstream/MiniMax-H3

# 第一步：逐张量流式 SVDQuant W4A8 压制（零全量 load_file，不爆 16GB 内存）
python -B surgery_h3/quantize_h3_svd_w4a8.py \
  --bf16 models/h3_bf16_master/minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors \
  --out models/minimax_h3_doperef_svd_w4a8.safetensors

# 第二步：将头尾与中枢 5 个关键块（0, 1, 25, 48, 49）升格为无损 W8A16 ConvRot
python -B surgery_h3/build_flagship_5blk_w8_checkpoint.py \
  --bf16 models/h3_bf16_master/minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors \
  --w4a8 models/minimax_h3_doperef_svd_w4a8.safetensors \
  --out models/minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors
```

---

## 快速上手

- **Windows 一键安装并启动暗房工作室**：双击 `setup_and_launch.bat`（安装后直接双击 `start_cinemacore.bat`）→ 自动打开 **http://127.0.0.1:8197/**。
- **Linux / macOS**：`bash setup_and_launch.sh` → 访问 **http://127.0.0.1:8197/**。
- **跨卡说明**：RTX 30/40（SM86/SM89）无需安装 SM120 专属 Spark-H3 wheel，程序会自动静默回落原生无损 `cuDNN SDPA`。

---

## 开源协议与合规声明

- **代码协议**：Apache License 2.0（[LICENSE](./LICENSE)）。
- **权重合规声明**：本仓库**仅分发开源推理、流式调度与权重手术代码，不含任何模型权重文件**。MiniMax-H3 模型权重受官方 **MiniMax Community License** 约束（包含地域限制与商用营收条款），请由用户自行从官方渠道下载并严格遵守原许可协议。详见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
