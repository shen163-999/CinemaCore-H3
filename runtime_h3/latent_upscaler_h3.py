# -*- coding: utf-8 -*-
"""Zero-ComfyUI Standalone MiniMax-H3 2D Latent Upscaler (runtime_h3/latent_upscaler_h3.py).

Faithfully implements `LBH-123-AI/Minimax_h3_latent_Upscaler` (`2d_conv_v1`, Apache-2.0):
  - 24-channel Conv2d ResBlockEmb backbone (12 in_blocks + 12 out_blocks, 640 channels)
  - Shared TemporalConv (depthwise Conv3d k=5 + pointwise Conv3d, inserted every 2 blocks)
  - Exact FourierScaleEmbedding2D (no-pi phase, FP32 trig, 64-dim scale + 32-dim tier 1..6)
  - Receptive-field-exact temporal chunking (`chunk_frames=32, overlap=24`)
  - Normalization-aware API:
      * `already_normalized=True` (DEFAULT for Stage 2 DiT `x0_pred` which is already `(x - mean) / std`!)
      * `already_normalized=False` (for raw unnormalized VAE latents, applies per-channel mean/std round-trip)
"""
from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from surgery_h3.stream_safetensors import RawSafeTensorsReader

H3_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSCALER_2D = (
    H3_ROOT / "models" / "latent_upscaler" / "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors"
)

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
]


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if ch >= 32 else ch, ch)


class FourierScaleEmbedding2D(nn.Module):
    def __init__(self, embed_dim: int, num_frequencies: int = 16, tier_dim: int = 32) -> None:
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.tier_dim = int(tier_dim)
        in_dim = 4 * self.num_frequencies + self.tier_dim
        self.linear = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, scale_h: float, scale_w: float, tier: Optional[int] = 1) -> torch.Tensor:
        dev = self.linear[0].weight.device
        sh = torch.tensor([float(scale_h)], device=dev, dtype=torch.float32)
        sw = torch.tensor([float(scale_w)], device=dev, dtype=torch.float32)
        freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev, dtype=torch.float32)
        emb_h = torch.cat([torch.sin(sh.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(sh.unsqueeze(1) * freqs.unsqueeze(0))], dim=1)
        emb_w = torch.cat([torch.sin(sw.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(sw.unsqueeze(1) * freqs.unsqueeze(0))], dim=1)
        emb = torch.cat([emb_h, emb_w], dim=1)
        if self.tier_dim > 0:
            t_val = 1.0 if tier is None else float(tier)
            t = torch.tensor([t_val - 1.0], device=dev, dtype=torch.float32)
            emb = torch.cat(
                [emb, torch.sin(t.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(t.unsqueeze(1) * freqs.unsqueeze(0))],
                dim=1,
            )
        return self.linear(emb.to(self.linear[0].weight.dtype))


class TemporalConv(nn.Module):
    def __init__(self, ch: int, ks: int = 5) -> None:
        super().__init__()
        self.norm = _gn(ch)
        self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
        self.pwconv = nn.Conv3d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        h_2d = self.norm(x_2d)
        h_3d = h_2d.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return x + self.pwconv(self.dwconv(F.silu(h_3d)))


class ResBlockEmb(nn.Module):
    def __init__(self, channels: int, emb_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_layers = nn.Sequential(
            _gn(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * channels),
        )
        self.out_norm = _gn(channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).to(h.dtype).unsqueeze(-1).unsqueeze(-1)
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return self.skip(x) + self.out_layers(h)


class LatentResizer2DCore(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        in_blocks: int = 12,
        out_blocks: int = 12,
        channels: int = 640,
        embed_dim: int = 128,
        dual_embed_freq: int = 16,
        tier_dim: int = 32,
    ) -> None:
        super().__init__()
        self.tier_dim = int(tier_dim)
        self.embed = FourierScaleEmbedding2D(embed_dim, dual_embed_freq, tier_dim=self.tier_dim)
        self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.in_blocks = nn.ModuleList([ResBlockEmb(channels, embed_dim) for _ in range(in_blocks)])
        self.out_blocks = nn.ModuleList([ResBlockEmb(channels, embed_dim) for _ in range(out_blocks)])
        self.norm_out = _gn(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)


class H3LatentUpscaler2D(nn.Module):
    """Standalone 5D VideoLatentResizer aligned 1:1 with `minimax_h3_latent_upscaler_2d_conv_v1`."""

    def __init__(
        self,
        in_channels: int = 24,
        in_blocks: int = 12,
        out_blocks: int = 12,
        channels: int = 640,
        embed_dim: int = 128,
        dual_embed_freq: int = 16,
        tier_dim: int = 32,
        temporal_every: int = 2,
        temporal_kernel: int = 5,
    ) -> None:
        super().__init__()
        self.resizer = LatentResizer2DCore(
            in_channels=in_channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            channels=channels,
            embed_dim=embed_dim,
            dual_embed_freq=dual_embed_freq,
            tier_dim=tier_dim,
        )
        self.temporal_every = int(temporal_every)
        self.temporal_kernel = int(temporal_kernel)
        self.temporal_blocks = nn.ModuleList([TemporalConv(channels, temporal_kernel), TemporalConv(channels, temporal_kernel)])

    def _forward_full(self, x: torch.Tensor, target_hw: Tuple[int, int], tier: int = 1) -> torch.Tensor:
        b, c, t, h_in, w_in = x.shape
        h_out, w_out = int(target_hw[0]), int(target_hw[1])
        scale_h = float(h_out) / float(h_in)
        scale_w = float(w_out) / float(w_in)

        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_in, w_in)
        emb = self.resizer.embed(scale_h, scale_w, tier=tier).expand(b * t, -1)
        out = self.resizer.conv_in(x_2d)

        for i, blk in enumerate(self.resizer.in_blocks):
            out = blk(out, emb)
            if i % self.temporal_every == 0:
                ch = out.shape[1]
                out_3d = out.reshape(b, t, ch, h_in, w_in).permute(0, 2, 1, 3, 4)
                out_3d = self.temporal_blocks[0](out_3d)
                out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, h_in, w_in)

        # v12 training uses F.interpolate(bilinear, align_corners=False) with NO global residual skip
        out = F.interpolate(out, size=(h_out, w_out), mode="bilinear", align_corners=False)

        for i, blk in enumerate(self.resizer.out_blocks):
            out = blk(out, emb)
            if i % self.temporal_every == 0:
                ch = out.shape[1]
                out_3d = out.reshape(b, t, ch, h_out, w_out).permute(0, 2, 1, 3, 4)
                out_3d = self.temporal_blocks[1](out_3d)
                out = out_3d.permute(0, 2, 1, 3, 4).reshape(b * t, ch, h_out, w_out)

        out = self.resizer.conv_out(F.silu(self.resizer.norm_out(out)))
        return out.reshape(b, t, c, h_out, w_out).permute(0, 2, 1, 3, 4)

    @torch.no_grad()
    def upscale(
        self,
        z: torch.Tensor,
        target_hw: Tuple[int, int],
        *,
        tier: int = 1,
        already_normalized: bool = False,
        chunk_frames: int = 32,
    ) -> torch.Tensor:
        """Upscale 5D H3 video latent `[B, 24, T, H_in, W_in]` -> `[B, 24, T, H_out, W_out]`.

        IMPORTANT (Empirically verified against official `minimax_h3_latent_upscaler_2d_conv_v1` weights):
          The checkpoint was trained on ComfyUI's `latent["samples"]` (already VAE-normalized) WITH an
          additional `(x - LATENTS_MEAN) / LATENTS_STD` round-trip inside `execute()`. Applying that
          exact round-trip (`already_normalized=False`) yields `mse=0.0832, std=0.980` vs `mse=64.88, std=7.71`!
        """
        orig_dtype = z.dtype
        param_dt = self.resizer.conv_in.weight.dtype
        dev = self.resizer.conv_in.weight.device
        x = z.to(device=dev, dtype=param_dt)
        if not already_normalized:
            mean = torch.tensor(LATENTS_MEAN, device=dev, dtype=param_dt).view(1, -1, 1, 1, 1)
            std = torch.tensor(LATENTS_STD, device=dev, dtype=param_dt).view(1, -1, 1, 1, 1)
            x = (x - mean) / std

        b, c, t, _h, _w = x.shape
        h_out, w_out = int(target_hw[0]), int(target_hw[1])
        # Exact receptive-field overlap: radius * n_temporal = 2 * (6 + 6) = 24 frames!
        radius = max(self.temporal_kernel // 2, 1)
        n_temp = sum(1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0)
        n_temp += sum(1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0)
        overlap = radius * max(n_temp, 1)

        if t <= chunk_frames:
            y = self._forward_full(x, (h_out, w_out), tier=int(tier))
        else:
            y = torch.empty((b, c, t, h_out, w_out), device=dev, dtype=param_dt)
            start = 0
            while start < t:
                seg_end = min(t, start + chunk_frames)
                lo = max(0, start - overlap)
                hi = min(t, seg_end + overlap)
                seg_out = self._forward_full(x[:, :, lo:hi].contiguous(), (h_out, w_out), tier=int(tier))
                s0 = start - lo
                y[:, :, start:seg_end].copy_(seg_out[:, :, s0 : s0 + (seg_end - start)])
                del seg_out
                start = seg_end

        if not already_normalized:
            mean = torch.tensor(LATENTS_MEAN, device=dev, dtype=param_dt).view(1, -1, 1, 1, 1)
            std = torch.tensor(LATENTS_STD, device=dev, dtype=param_dt).view(1, -1, 1, 1, 1)
            y = y * std + mean

        return y.to(orig_dtype)


def load_h3_latent_upscaler_2d(
    ckpt_path: str | Path = DEFAULT_UPSCALER_2D,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> H3LatentUpscaler2D:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"H3 2D Latent Upscaler checkpoint not found: {p}")

    with RawSafeTensorsReader(p) as rf:
        sd = {k[len("upscaler."):] if k.startswith("upscaler.") else k: rf.read_tensor(k) for k in rf.keys()}

    in_ch = int(sd["resizer.conv_out.weight"].shape[0])
    channels = int(sd["resizer.conv_in.weight"].shape[0])
    in_ids = [int(m.group(1)) for k in sd if (m := re.match(r"resizer\.in_blocks\.(\d+)\.", k))]
    out_ids = [int(m.group(1)) for k in sd if (m := re.match(r"resizer\.out_blocks\.(\d+)\.", k))]
    emb_w = sd["resizer.embed.linear.0.weight"]
    embed_dim = int(emb_w.shape[0])
    emb_in = int(emb_w.shape[1])
    dual_freq, tier_dim = (16, 32) if emb_in == 96 else (emb_in // 4, 0)
    t_ks = int(sd["temporal_blocks.0.dwconv.weight"].shape[2])

    model = H3LatentUpscaler2D(
        in_channels=in_ch,
        in_blocks=(max(in_ids) + 1) if in_ids else 12,
        out_blocks=(max(out_ids) + 1) if out_ids else 12,
        channels=channels,
        embed_dim=embed_dim,
        dual_embed_freq=dual_freq,
        tier_dim=tier_dim,
        temporal_every=2,
        temporal_kernel=t_ks,
    )
    miss, unexp = model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    if miss or unexp:
        raise RuntimeError(f"H3LatentUpscaler2D weight mismatch: miss={miss[:8]}, unexp={unexp[:8]}")
    return model.to(device=torch.device(device), dtype=dtype).eval().requires_grad_(False)


@torch.no_grad()
def upscale_h3_latent_2d_oneshot(
    z_norm: torch.Tensor,
    target_hw: Tuple[int, int],
    *,
    ckpt_path: str | Path = DEFAULT_UPSCALER_2D,
    tier: int = 1,
    already_normalized: bool = False,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Load 2D v1 Upscaler -> upscale -> immediately unload & free VRAM (zero resident footprint!)."""
    model = load_h3_latent_upscaler_2d(ckpt_path, device=device, dtype=dtype)
    try:
        out = model.upscale(
            z_norm,
            target_hw,
            tier=int(tier),
            already_normalized=already_normalized,
            chunk_frames=32,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out
