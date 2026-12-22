# -*- coding: utf-8 -*-
"""Zero-ComfyUI Standalone MiniMax-H3 Audio-Video DiT (runtime_h3/h3_model.py).

Strictly aligned 1:1 with official MiniMax-H3 (532 tensors, 50 single-stream blocks, 1025-step
rank-8 AdaLN curve interpolation, partial split-half 3D MM-RoPE, 2-layer TokenRefiner, FL2VA
keyframes & Ref2VA/DopeRef multimodal reference blocks).

Memory & Speed Optimizations for 8GB / 12GB Consumer GPUs:
  - Q-Chunked SageAttention2 (default q_chunk=8192 on 12GB, 4096 on 8GB long clips) with automatic
    PyTorch SDPA fallback — slashes 15s 768p activation peak from 14.5 GiB -> ~4.8-5.6 GiB!
  - Token-Chunked SwiGLU MLP (chunk=8192) — flat MLP activation overhead regardless of duration!
  - Native DualStreamAsyncStreamer(..., block_attr="blocks", install_hook=False) streaming support!
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import spark_h3_kitchen as _shk
    from spark_h3_kitchen.backends import cuda as _shk_cuda
    if getattr(_shk_cuda, "_C", None) is not None:
        ck = _shk
        HAS_CK = True
    else:
        raise ImportError("spark_h3_kitchen._C unavailable")
except Exception:
    try:
        import comfy_kitchen as ck
        HAS_CK = True
    except Exception:
        ck = None
        HAS_CK = False

try:
    from sageattention import sageattn
    HAS_SAGE = True
except Exception:
    sageattn = None
    HAS_SAGE = False

from runtime_h3.triton_kernels_h3 import (
    build_seg_row_ids,
    triton_fused_swiglu,
    triton_mod_gate_add_inplace,
    triton_mod_scale_shift_inplace,
)


FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}
DIFFAID_SPARSE_BLOCKS = frozenset({0, 12, 24, 36, 49})  # 1-based layers: 1, 13, 25, 37, 50
SAGE2_MAX_SAFE_TOKENS = 145000  # Hard SM120 guardrail: avoids >160k FP8 PV snow-noise bug!


def compute_packed_layout_signature(
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    keyframes: Optional[List[Dict[str, Any]]] = None,
    refs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Any, ...]:
    """Full structural fingerprint covering keyframes & refs to prevent multi-chunk RoPE cache collisions."""
    kf_sig = tuple(
        (
            int(kf.get("resolved_frame_index", 0)),
            tuple(int(d) for d in kf["latent"].shape[2:5]) if kf.get("latent") is not None else None,
            int(kf["audio_latent"].shape[-1]) if kf.get("audio_latent") is not None else 0,
        )
        for kf in (keyframes or ())
    )
    ref_sig = tuple(
        (
            str(blk.get("kind", "")),
            int(blk.get("latent_t", 1 if blk.get("kind") == "image" else 0)),
            int(blk.get("latent_h", 0)),
            int(blk.get("latent_w", 0)),
            int(blk.get("ref_audio_t", 0)),
            bool(blk.get("preserve_rope", False)),
        )
        for blk in (refs or ())
    )
    return (int(text_len), int(latent_t), int(latent_h), int(latent_w), int(audio_t), kf_sig, ref_sig)


def build_untwist_rope_scale(
    progress: float,
    device: torch.device,
    dtype: torch.dtype,
    *,
    high_start: float = 0.95,
    high_end: float = 1.00,
    low_start: float = 1.00,
    low_end: float = 1.05,
) -> torch.Tensor:
    """Build [1, 1, 1, 128] Untwisting-RoPE key multiplier for external ref_img rows only.

    Strictly scales spatial h/w channels [16:48] & [64:96] while locking t-axis [0:16],[48:64]
    and unrotated tail [96:128] at exactly 1.0.
    """
    p = max(0.0, min(1.0, float(progress)))
    hi = float(high_start) + (float(high_end) - float(high_start)) * p
    lo = float(low_start) + (float(low_end) - float(low_start)) * p
    vec = torch.ones(128, dtype=torch.float32, device=device)
    ramp = torch.linspace(hi, lo, steps=16, dtype=torch.float32, device=device)
    vec[16:32] = ramp   # h_f (first split half)
    vec[32:48] = ramp   # w_f (first split half)
    vec[64:80] = ramp   # h_f (second split half)
    vec[80:96] = ramp   # w_f (second split half)
    return vec.to(dtype).view(1, 1, 1, 128)


def time_shift_sigma(sigma: float | torch.Tensor, from_shift: float, to_shift: float):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def patchify_video(latent: torch.Tensor, patch_size: Tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows: torch.Tensor, t: int, h: int, w: int, c: int = 24, patch_size: Tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [B, C=32, ch=2, T] -> [ch*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    _, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows: torch.Tensor, ch: int = 2) -> torch.Tensor:
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def pad_to_patch_size(x: torch.Tensor, patch_size: Tuple[int, int, int]) -> torch.Tensor:
    pt, ph, pw = patch_size
    _, _, t, h, w = x.shape
    pad_t = (pt - t % pt) % pt
    pad_h = (ph - h % ph) % ph
    pad_w = (pw - w % pw) % pw
    if pad_t == 0 and pad_h == 0 and pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t))


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    area = math.sqrt(h * w)
    ax_h = _axis_from_sqrt_area(h, 2, area)
    ax_w = _axis_from_sqrt_area(w, 2, area)
    hh, ww = torch.meshgrid(ax_h, ax_w, indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), ax_w


def _video_t_spans(n: int) -> List[float]:
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _ref_t_span(blk: Dict[str, Any]) -> float:
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def _audio_grid(cursor: float, t: int, w_low: float, w_high: float) -> torch.Tensor:
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt: int, frame: torch.Tensor, cursor: float) -> torch.Tensor:
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def rope_rotation_table(angles: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[S, rot_dim] -> [1, S, 1, rot_dim/2, 2, 2] matching comfy_kitchen rms_rope_split_half."""
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


def apply_rms_rope_split_half_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_freqs: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-head RMSNorm + partial split-half RoPE (rot_dim=96 of 128)."""
    rot = rope_freqs.shape[-3] * 2
    if HAS_CK and q.is_cuda and hasattr(ck, "rms_rope_split_half_"):
        ck.rms_rope_split_half_(q, k, rope_freqs, qw.to(q.device), kw.to(q.device), epsilon=eps, rot_dim=rot)
        return q, k
    # Exact PyTorch fallback matching comfy_kitchen.backends.eager.rms_rope_split_half
    def _norm_rot(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        orig_dt = t.dtype
        tf = t.float()
        rms = torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
        t_n = (tf * rms * w.to(device=t.device, dtype=torch.float32)).to(orig_dt)
        half = rot // 2
        x1 = t_n[..., :half]
        x2 = t_n[..., half:rot]
        c = rope_freqs[..., 0, 0].to(t_n.dtype)
        s = rope_freqs[..., 1, 0].to(t_n.dtype)
        r1 = x1 * c - x2 * s
        r2 = x1 * s + x2 * c
        if rot < t_n.shape[-1]:
            return torch.cat([r1, r2, t_n[..., rot:]], dim=-1)
        return torch.cat([r1, r2], dim=-1)

    return _norm_rot(q, qw), _norm_rot(k, kw)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(device=x.device, dtype=x.dtype), self.eps)


def _run_sdpa_bhsd_fast(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor) -> torch.Tensor:
    """Prefer Blackwell cuDNN FlashAttention SDPA (2x faster than PyTorch default Efficient SDPA), with clean fallback."""
    if q_bhsd.is_cuda:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=False)
        except Exception:
            pass
    return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=False)


class H3Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, self.inner * 3, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, eps=eps, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, eps=eps, dtype=dtype)
        self.out_proj = nn.Linear(self.inner, hidden, bias=False, dtype=dtype)

    def _sdpa_or_sage(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        use_sage: bool,
        dense_backend: str = "sdpa",
    ) -> torch.Tensor:
        # q, k, v: [1, S_q/S_kv, H, D]
        seq_kv = int(k.shape[1])
        # Hard Blackwell SM120 guardrail: strictly disable SageAttention2++ at >=145k tokens (avoids FP8 PV snow noise!)
        want_sage = (
            (seq_kv < SAGE2_MAX_SAFE_TOKENS)
            and (str(dense_backend).lower() == "sage2")
            and use_sage
            and HAS_SAGE
            and q.is_cuda
        )
        if want_sage:
            try:
                return sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
            except Exception:
                pass
        return _run_sdpa_bhsd_fast(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
        ).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        rope_freqs: Optional[torch.Tensor] = None,
        q_chunk_tokens: int = 8192,
        use_sage: bool = True,
        dense_backend: str = "sdpa",
        inplace_out: bool = False,
        veda_ctrl: Any = None,
        sol3_ctrl: Any = None,
        spark_ctrl: Any = None,
        block_idx: int = -1,
        untwist_spans: Optional[List[Tuple[int, int]]] = None,
        untwist_vec: Optional[torch.Tensor] = None,
        qkv_workspace: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        s = x.shape[0]
        H, D = self.heads, self.head_dim
        want_spark = spark_ctrl is not None and block_idx >= 0 and spark_ctrl.should_run_sparse(block_idx)
        want_sol3 = (not want_spark) and sol3_ctrl is not None and block_idx >= 0 and sol3_ctrl.should_run_sparse(block_idx)
        want_veda = (not want_spark) and (not want_sol3) and veda_ctrl is not None and block_idx >= 0 and veda_ctrl.should_run_sparse(block_idx)

        # Short sequences (e.g. TokenRefiner or <= q_chunk) when NOT using sparse attention: single fast pass
        if s <= q_chunk_tokens and not want_spark and not want_sol3 and not want_veda:
            if spark_ctrl is not None and block_idx >= 0:
                spark_ctrl.record_dense_call()
            if sol3_ctrl is not None and block_idx >= 0:
                sol3_ctrl.record_dense_call()
            if veda_ctrl is not None and block_idx >= 0:
                veda_ctrl.dense_calls += 1
            qkv = self.qkv_proj(x)
            q, k, v = qkv.split(self.inner, dim=-1)
            q = q.view(1, s, H, D)
            k = k.view(1, s, H, D)
            v = v.view(1, s, H, D)
            if rope_freqs is not None:
                q, k = apply_rms_rope_split_half_inplace(q, k, rope_freqs, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
            else:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if untwist_spans and untwist_vec is not None:
                for a, b in untwist_spans:
                    k[:, a:b].mul_(untwist_vec)
            a = self._sdpa_or_sage(q, k, v, use_sage=use_sage, dense_backend=dense_backend).reshape(s, self.inner)
            del qkv, q, k, v
            return self.out_proj(a)

        # Reuse step-level pre-allocated QKV workspace (eliminates 50x repeated torch.empty churn & fragmentation!)
        if qkv_workspace is not None and qkv_workspace[0].shape == (1, s, H, D):
            q_all, k_all, v_all = qkv_workspace
            owns_ws = False
        else:
            q_all = torch.empty((1, s, H, D), device=x.device, dtype=x.dtype)
            k_all = torch.empty((1, s, H, D), device=x.device, dtype=x.dtype)
            v_all = torch.empty((1, s, H, D), device=x.device, dtype=x.dtype)
            owns_ws = True

        # Self-developed Zero-Roll Video-First prepack for Spark-H3 (eliminates 4x torch.roll = 76 GB/step!)
        use_spark_prepack = False
        sp_vs = 0
        sp_vt = 0
        if want_spark and hasattr(spark_ctrl, "is_trailing_vid_fast_path"):
            ok_pp, sp_vs, sp_vt = spark_ctrl.is_trailing_vid_fast_path(s)
            if ok_pp and ((not untwist_spans) or all(b <= sp_vs for _a, b in untwist_spans)):
                use_spark_prepack = True

        for s0 in range(0, s, q_chunk_tokens):
            s1 = min(s, s0 + q_chunk_tokens)
            qkv_c = self.qkv_proj(x[s0:s1])
            qc, kc, vc = qkv_c.split(self.inner, dim=-1)
            qc = qc.view(1, s1 - s0, H, D)
            kc = kc.view(1, s1 - s0, H, D)
            vc_4d = vc.view(1, s1 - s0, H, D)
            if rope_freqs is not None:
                rf_c = rope_freqs[:, s0:s1]
                qc, kc = apply_rms_rope_split_half_inplace(qc, kc, rf_c, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
            else:
                qc = self.q_norm(qc)
                kc = self.k_norm(kc)
            if use_spark_prepack:
                if s0 < sp_vs:
                    pre_end = min(s1, sp_vs)
                    n_pre = pre_end - s0
                    dst_p0 = sp_vt + s0
                    q_all[:, dst_p0 : dst_p0 + n_pre].copy_(qc[:, :n_pre])
                    k_all[:, dst_p0 : dst_p0 + n_pre].copy_(kc[:, :n_pre])
                    v_all[:, dst_p0 : dst_p0 + n_pre].copy_(vc_4d[:, :n_pre])
                if s1 > sp_vs:
                    v_src0 = max(0, sp_vs - s0)
                    v_dst0 = max(s0, sp_vs) - sp_vs
                    n_vid = s1 - max(s0, sp_vs)
                    q_all[:, v_dst0 : v_dst0 + n_vid].copy_(qc[:, v_src0 : v_src0 + n_vid])
                    k_all[:, v_dst0 : v_dst0 + n_vid].copy_(kc[:, v_src0 : v_src0 + n_vid])
                    v_all[:, v_dst0 : v_dst0 + n_vid].copy_(vc_4d[:, v_src0 : v_src0 + n_vid])
            else:
                q_all[:, s0:s1].copy_(qc)
                k_all[:, s0:s1].copy_(kc)
                v_all[:, s0:s1].copy_(vc_4d)
            del qkv_c, qc, kc, vc, vc_4d

        # Untwisting-RoPE: strictly modulate external static ref_img Key spatial h/w frequencies after 3D MM-RoPE!
        if untwist_spans and untwist_vec is not None:
            for a, b in untwist_spans:
                if use_spark_prepack:
                    k_all[:, sp_vt + a : sp_vt + b].mul_(untwist_vec)
                else:
                    k_all[:, a:b].mul_(untwist_vec)

        out = x if inplace_out else torch.empty((s, x.shape[-1]), device=x.device, dtype=x.dtype)

        # Spark-H3 v0.2.1 SM120 Reblocking + Reweight Sparse Attention (zero-roll prepacked when trailing video!)
        if want_spark:
            if use_spark_prepack:
                a_sparse = spark_ctrl.attend_prepacked(q_all, k_all, v_all, block_idx)
            else:
                a_sparse = spark_ctrl.attend(q_all, k_all, v_all, block_idx)
            if a_sparse is not None:
                if owns_ws:
                    del q_all, k_all, v_all
                a_2d = a_sparse.reshape(s, self.inner)
                del a_sparse
                for s0 in range(0, s, q_chunk_tokens):
                    s1 = min(s, s0 + q_chunk_tokens)
                    out[s0:s1].copy_(self.out_proj(a_2d[s0:s1]))
                del a_2d
                return out
        elif spark_ctrl is not None and block_idx >= 0:
            spark_ctrl.record_dense_call()

        # Sol³ SM120 Native Blackwell Training-Free Sparse Attention (contiguous 4D BF16 [1, s, H, D]!)
        if want_sol3:
            a_sparse = sol3_ctrl.attend(q_all, k_all, v_all, block_idx)
            if a_sparse is not None:
                if owns_ws:
                    del q_all, k_all, v_all
                a_2d = a_sparse.reshape(s, self.inner)
                del a_sparse
                for s0 in range(0, s, q_chunk_tokens):
                    s1 = min(s, s0 + q_chunk_tokens)
                    out[s0:s1].copy_(self.out_proj(a_2d[s0:s1]))
                del a_2d
                return out
        elif sol3_ctrl is not None and block_idx >= 0:
            sol3_ctrl.record_dense_call()

        # Optional Veda Triton-INT8 block-sparse attention
        if want_veda:
            a_sparse = veda_ctrl.attend(q_all[0], k_all[0], v_all[0], block_idx)
            if a_sparse is not None:
                if owns_ws:
                    del q_all, k_all, v_all
                a_2d = a_sparse.reshape(s, self.inner)
                del a_sparse
                for s0 in range(0, s, q_chunk_tokens):
                    s1 = min(s, s0 + q_chunk_tokens)
                    out[s0:s1].copy_(self.out_proj(a_2d[s0:s1]))
                del a_2d
                return out
            else:
                veda_ctrl.dense_calls += 1
        elif veda_ctrl is not None and block_idx >= 0:
            veda_ctrl.dense_calls += 1

        # Dense SageAttention2++ (ZERO transpose().contiguous() copies in NHD layout!) vs cuDNN SDPA fallback
        want_sage = (
            (s < SAGE2_MAX_SAFE_TOKENS)
            and (str(dense_backend).lower() == "sage2")
            and use_sage
            and HAS_SAGE
            and q_all.is_cuda
        )
        if want_sage:
            for s0 in range(0, s, q_chunk_tokens):
                s1 = min(s, s0 + q_chunk_tokens)
                ac = sageattn(q_all[:, s0:s1], k_all, v_all, tensor_layout="NHD", is_causal=False).reshape(s1 - s0, self.inner)
                out[s0:s1].copy_(self.out_proj(ac))
                del ac
            if owns_ws:
                del q_all, k_all, v_all
            return out

        # Dense Q-Chunked cuDNN SDPA (contiguous BHSD)
        k_bhsd = k_all.transpose(1, 2).contiguous()
        v_bhsd = v_all.transpose(1, 2).contiguous()
        if owns_ws:
            del k_all, v_all
        for s0 in range(0, s, q_chunk_tokens):
            s1 = min(s, s0 + q_chunk_tokens)
            qc_bhsd = q_all[:, s0:s1].transpose(1, 2).contiguous()
            ac = _run_sdpa_bhsd_fast(qc_bhsd, k_bhsd, v_bhsd).transpose(1, 2).reshape(s1 - s0, self.inner)
            del qc_bhsd
            out[s0:s1].copy_(self.out_proj(ac))
            del ac
        del k_bhsd, v_bhsd
        if owns_ws:
            del q_all
        return out


class H3MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden, ffn * 2, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(ffn, hidden, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.fc1(x)
        act = triton_fused_swiglu(g)
        del g
        return self.fc2(act)


class AdalnProj(nn.Module):
    def __init__(self, t_dim: int, hidden: int, expand: int, modalities: int, apply_silu: bool = False, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype)

    def forward(self, t_emb: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        w_dt = self.linear.weight.dtype
        inp = F.silu(t_emb) if self.apply_silu else t_emb
        x = self.linear(inp.to(device=self.linear.weight.device, dtype=w_dt))
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


def _mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, segments: List[Tuple[int, int, Any]]) -> torch.Tensor:
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
    return h


def _mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor, segments: List[Tuple[int, int, Any]]) -> torch.Tensor:
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
    return x


def _tag_runs(a: int, b: int, row_base: int, tags: torch.Tensor) -> List[Tuple[int, int, int]]:
    tv = tags.view(-1).tolist()
    runs = []
    start = 0
    for i in range(1, b - a + 1):
        if i == b - a or tv[i] != tv[start]:
            runs.append((a + start, a + i, row_base + int(tv[start])))
            start = i
    return runs


class RefinerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps=eps, dtype=dtype)
        self.norm2 = RMSNorm(hidden, eps=eps, dtype=dtype)
        self.attn = H3Attention(hidden, heads, head_dim, eps=eps, dtype=dtype)
        self.mlp = H3MLP(hidden, ffn, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.norm1(x), rope_freqs=None).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers: int, hidden: int, heads: int, head_dim: int, ffn: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(hidden, heads, head_dim, ffn, eps=eps, dtype=dtype) for _ in range(num_layers)])
        self.final_norm = RMSNorm(hidden, eps=eps, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, t_dim: int = 8, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16, adaln_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps=eps, dtype=dtype)
        self.norm2 = RMSNorm(hidden, eps=eps, dtype=dtype)
        self.attn = H3Attention(hidden, heads, head_dim, eps=eps, dtype=dtype)
        self.mlp = H3MLP(hidden, ffn, dtype=dtype)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=False, dtype=adaln_dtype)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        mod_segments: List[Tuple[int, int, Any]],
        rope_freqs: torch.Tensor,
        q_chunk_tokens: int = 8192,
        mlp_chunk_tokens: int = 8192,
        use_sage: bool = True,
        dense_backend: str = "sdpa",
        seg_ids: Optional[torch.Tensor] = None,
        veda_ctrl: Any = None,
        sol3_ctrl: Any = None,
        spark_ctrl: Any = None,
        block_idx: int = -1,
        diffaid_lang_spans: Optional[List[Tuple[int, int]]] = None,
        diffaid_alpha: float = 0.0,
        untwist_spans: Optional[List[Tuple[int, int]]] = None,
        untwist_vec: Optional[torch.Tensor] = None,
        qkv_workspace: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = self.norm1(x)
        if seg_ids is not None:
            triton_mod_scale_shift_inplace(h, shift_msa, scale_msa, seg_ids)
        else:
            _mod_scale_shift(h, shift_msa, scale_msa, mod_segments)
        # Diff-Aid Sparse Patch: boost pure language token rows (mod_idx % 3 == 1) on 5 sparse blocks (0,12,24,36,49)!
        if diffaid_alpha != 0.0 and diffaid_lang_spans and block_idx in DIFFAID_SPARSE_BLOCKS:
            scale_factor = 1.0 + float(diffaid_alpha)
            for a, b in diffaid_lang_spans:
                h[a:b].mul_(scale_factor)
        a_out = self.attn(
            h,
            rope_freqs=rope_freqs,
            q_chunk_tokens=q_chunk_tokens,
            use_sage=use_sage,
            dense_backend=dense_backend,
            inplace_out=True,
            veda_ctrl=veda_ctrl,
            sol3_ctrl=sol3_ctrl,
            spark_ctrl=spark_ctrl,
            block_idx=block_idx,
            untwist_spans=untwist_spans,
            untwist_vec=untwist_vec,
            qkv_workspace=qkv_workspace,
        )
        if seg_ids is not None:
            triton_mod_gate_add_inplace(x, gate_msa, a_out, seg_ids)
        else:
            x = _mod_gate(x, gate_msa, a_out, mod_segments)
        del h, a_out

        h = self.norm2(x)
        if seg_ids is not None:
            triton_mod_scale_shift_inplace(h, shift_mlp, scale_mlp, seg_ids)
        else:
            _mod_scale_shift(h, shift_mlp, scale_mlp, mod_segments)
        if h.shape[0] <= mlp_chunk_tokens:
            m_out = self.mlp(h)
            del h
            if seg_ids is not None:
                return triton_mod_gate_add_inplace(x, gate_mlp, m_out, seg_ids)
            return _mod_gate(x, gate_mlp, m_out, mod_segments)
        for s0 in range(0, h.shape[0], mlp_chunk_tokens):
            s1 = min(h.shape[0], s0 + mlp_chunk_tokens)
            h[s0:s1].copy_(self.mlp(h[s0:s1]))
        if seg_ids is not None:
            return triton_mod_gate_add_inplace(x, gate_mlp, h, seg_ids)
        return _mod_gate(x, gate_mlp, h, mod_segments)


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, t_dim: int, video_dim: int, audio_dim: int, eps: float = 1e-5, dtype: torch.dtype = torch.bfloat16, adaln_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden, eps=eps, dtype=dtype)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=False, dtype=adaln_dtype)
        self.video_out = nn.Linear(hidden, video_dim, bias=True, dtype=torch.float32)
        self.audio_out = nn.Linear(hidden, audio_dim, bias=True, dtype=torch.float32)

    def _modulate(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, seg: Tuple[int, int, Any]) -> torch.Tensor:
        a, b, row = seg
        return (self.norm(x[a:b]) * (1.0 + scale[row].to(x.dtype)) + shift[row].to(x.dtype)).to(torch.float32)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, video_seg: Tuple[int, int, Any], audio_seg: Tuple[int, int, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        shift, scale = self.adaln_proj(t_emb)
        v = self.video_out(self._modulate(x, shift, scale, video_seg))
        a = self.audio_out(self._modulate(x, shift, scale, audio_seg))
        return v, a


class PackedLayout:
    def __init__(self, text_len: int, latent_t: int, latent_h: int, latent_w: int, audio_t: int, keyframes=None, refs=None) -> None:
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]
        segments: List[Tuple[str, int]] = [("text", text_len)]
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]

        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = text_len
        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))

        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                vl = kf.get("latent")
                if vl is not None:
                    vt = vl.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                al = kf.get("audio_latent")
                if al is not None:
                    rt = al.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        untwist_ref_spans: List[Tuple[int, int]] = []
        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    gr = torch.empty(n, 3, dtype=torch.float64)
                    gr[:, 0] = cursor
                    gr[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(gr)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    # Strict 1:1 Untwisting-RoPE isolation: ONLY external static image refs without preserve_rope!
                    if not bool(blk.get("preserve_rope", False)):
                        untwist_ref_spans.append((row, row + n))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        if audio_t:
            segments.append(("audio", audio_t * 2))
            pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
            audio_pos.append(torch.arange(row, row + audio_t * 2))
            audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
            row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.untwist_ref_spans: List[Tuple[int, int]] = untwist_ref_spans
        self.signature = compute_packed_layout_signature(
            text_len, latent_t, latent_h, latent_w, audio_t, keyframes=keyframes, refs=refs
        )
        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs
        self._rope_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self._seg_ids_cache: Dict[Tuple[Any, ...], torch.Tensor] = {}


class MiniMaxH3DiT(nn.Module):
    """Exact 50-layer MiniMax-H3 Pruned-Curve Audio-Video DiT (matches all 532 safetensors keys)."""

    def __init__(
        self,
        hidden_size: int = 5376,
        num_layers: int = 50,
        token_refiner_num_layers: int = 2,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_hidden_size: int = 14336,
        latents_dim: int = 24,
        audio_latents_dim: int = 32,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        adaln_curve_grid: int = 1025,
        adaln_rank: int = 8,
        rope_inv_freq_len: int = 16,
        norm_eps: float = 1e-5,
        sigma_shift_video: float = 12.0,
        sigma_shift_audio: float = 3.0,
        dtype: torch.dtype = torch.bfloat16,
        adaln_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        video_patch_dim = latents_dim * patch_size[0] * patch_size[1] * patch_size[2]

        self.video_patch_proj = nn.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32)
        self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32)
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True, dtype=dtype)
        self.register_buffer("adaln_t_table", torch.zeros(adaln_curve_grid, adaln_rank, dtype=torch.float32))
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.zeros(rope_inv_freq_len, dtype=torch.float32))

        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, eps=norm_eps, dtype=dtype)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, t_dim=adaln_rank, eps=norm_eps, dtype=dtype, adaln_dtype=adaln_dtype)
            for _ in range(num_layers)
        ])
        self.final_layer = FinalLayer(hidden_size, adaln_rank, video_patch_dim, audio_latents_dim, eps=norm_eps, dtype=dtype, adaln_dtype=adaln_dtype)

    def rope_freqs(self, position_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        pos = position_ids.to(device=device, dtype=torch.float32)
        inv = self.rope.inv_freq.to(device=device, dtype=torch.float32)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def _time_embedding(self, unique_t: List[float], device: torch.device) -> torch.Tensor:
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        table = self.adaln_t_table.to(device=device, dtype=torch.float32)
        pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))

    @torch.no_grad()
    def decode_from_target_hidden(
        self,
        video_h: torch.Tensor,
        audio_h: torch.Tensor,
        sigma_v: float,
        *,
        orig_shape: Tuple[int, int, int],
        latent_shape: Tuple[int, int, int],
        video_dtype: torch.dtype,
        audio_dtype: torch.dtype,
        layout: PackedLayout,
        payload: Optional[Dict[str, Any]] = None,
        sigma_a_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run native FinalLayer + unpatchify directly from Spectrum-forecasted target hidden states (0 DiT blocks!)."""
        payload = payload or {}
        device = video_h.device
        t_v = float(1.0 - max(1e-6, sigma_v))
        if sigma_a_override is not None:
            t_a = float(1.0 - max(0.0, float(sigma_a_override)))
        else:
            t_a = float(1.0 - time_shift_sigma(max(1e-6, sigma_v), self.sigma_shift_video, self.sigma_shift_audio))
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {
            "text": t_v, "video": t_v, "audio": t_a,
            "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
            "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug),
        }
        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments})
        t_row = {t: i for i, t in enumerate(unique_t)}
        t_emb = self._time_embedding(unique_t, device)
        shift, scale = self.final_layer.adaln_proj(t_emb)
        rv = t_row[seg_t["video"]]
        ra = t_row[seg_t["audio"]]
        v_mod = (self.final_layer.norm(video_h) * (1.0 + scale[rv].to(video_h.dtype)) + shift[rv].to(video_h.dtype)).to(torch.float32)
        a_mod = (self.final_layer.norm(audio_h) * (1.0 + scale[ra].to(audio_h.dtype)) + shift[ra].to(audio_h.dtype)).to(torch.float32)
        v_pred = self.final_layer.video_out(v_mod)
        a_pred = self.final_layer.audio_out(a_mod)
        del v_mod, a_mod
        latent_t, lat_h, lat_w = latent_shape
        orig_t, orig_h, orig_w = orig_shape
        video_out = unpatchify_video(v_pred, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a_pred)
        return -video_out.to(video_dtype), -audio_out.to(audio_dtype)

    @torch.no_grad()
    def forward_step(
        self,
        video_x: torch.Tensor,
        audio_x: torch.Tensor,
        context: torch.Tensor,
        sigma_v: float,
        *,
        layout: Optional[PackedLayout] = None,
        payload: Optional[Dict[str, Any]] = None,
        streamer: Any = None,
        q_chunk_tokens: int = 8192,
        mlp_chunk_tokens: int = 8192,
        use_sage: bool = True,
        dense_backend: str = "sdpa",
        skip_set: Optional[set] = None,
        veda_ctrl: Any = None,
        sol3_ctrl: Any = None,
        spark_ctrl: Any = None,
        delta_skipper: Any = None,
        step_idx: int = 0,
        step_cache: Optional[Dict[str, Any]] = None,
        veda_sparsity_override: Optional[str] = None,
        veda_force_dense: bool = False,
        diffaid_alpha: float = 0.0,
        untwist_rope: bool = False,
        return_target_hidden: bool = False,
        sigma_a_override: Optional[float] = None,
    ) -> Any:
        """Single denoising step returning (-video_vel, -audio_vel) matching MiniMax-H3 flow matching."""
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        vx = pad_to_patch_size(video_x, self.patch_size)
        payload = payload or {}
        device = vx.device
        dtype = context.dtype
        latent_t, lat_h, lat_w = vx.shape[2], vx.shape[3], vx.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]

        expected_sig = compute_packed_layout_signature(
            text_len, latent_t, lat_h, lat_w, audio_t, keyframes=payload.get("keyframes"), refs=payload.get("refs")
        )
        if layout is None or layout.signature != expected_sig:
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t, keyframes=payload.get("keyframes"), refs=payload.get("refs"))

        t_v = float(1.0 - max(1e-6, sigma_v))
        if sigma_a_override is not None:
            t_a = float(1.0 - max(0.0, float(sigma_a_override)))
        else:
            t_a = float(1.0 - time_shift_sigma(max(1e-6, sigma_v), self.sigma_shift_video, self.sigma_shift_audio))
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {
            "text": t_v, "video": t_v, "audio": t_a,
            "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
            "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug),
        }
        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments})
        t_row = {t: i for i, t in enumerate(unique_t)}

        text_tags = payload.get("text_token_tags")
        mod_segments: List[Tuple[int, int, Any]] = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        # Diff-Aid: exact pure language token spans (`modulation_index % 3 == 1`)!
        diffaid_lang_spans: Optional[List[Tuple[int, int]]] = None
        if float(diffaid_alpha) != 0.0:
            diffaid_lang_spans = [(a, b) for a, b, row in mod_segments if (int(row) % 3) == 1]

        # Untwisting-RoPE: ONLY external static image ref_img spans (1:1 paired with refs, exempting video/video_audio/preserve_rope!)
        untwist_spans: Optional[List[Tuple[int, int]]] = None
        untwist_vec: Optional[torch.Tensor] = None
        if untwist_rope:
            ref_spans = list(getattr(layout, "untwist_ref_spans", ()))
            if ref_spans:
                untwist_spans = ref_spans
                untwist_vec = build_untwist_rope_scale(t_v, device=device, dtype=dtype)

        # Embed & pack
        video_rows = patchify_video(vx.to(torch.float32), self.patch_size)
        cond_v = payload.get("cond_video_rows")
        if cond_v is not None:
            img_upd = layout.img_update.to(device)
            all_v = torch.empty(img_upd.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_v[~img_upd] = cond_v.to(device=device, dtype=torch.float32)
            all_v[img_upd] = video_rows
        else:
            all_v = video_rows
        video_embed = self.video_patch_proj(all_v).to(dtype)

        audio_rows = pack_audio(audio_x.to(torch.float32))
        cond_a = payload.get("cond_audio_rows")
        if cond_a is not None:
            aud_upd = layout.audio_update.to(device)
            all_a = torch.empty(aud_upd.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
            all_a[~aud_upd] = cond_a.to(device=device, dtype=torch.float32)
            all_a[aud_upd] = audio_rows
        else:
            all_a = audio_rows
        audio_embed = self.audio_patch_proj(all_a).to(dtype)

        text_states = context[0]
        if text_states.shape[-1] != self.hidden_size:
            text_states = self.token_refiner(self.condition_proj(text_states))

        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff : voff + n]
                voff += n
            else:
                h[a:b] = audio_embed[aoff : aoff + n]
                aoff += n
        del video_embed, audio_embed, text_states

        t_emb = self._time_embedding(unique_t, device)
        # Cache rope_freqs & seg_ids on layout by (layout.signature, device, dtype) -> zero per-step recompute!
        rope_key = (layout.signature, str(device), dtype)
        rope_freqs = layout._rope_cache.get(rope_key)
        if rope_freqs is None:
            angles = self.rope_freqs(layout.position_ids, device)
            rope_freqs = rope_rotation_table(angles, dtype)
            del angles
            layout._rope_cache[rope_key] = rope_freqs

        seg_key = (layout.signature, str(device), tuple(mod_segments))
        seg_ids = layout._seg_ids_cache.get(seg_key)
        if seg_ids is None:
            seg_ids = build_seg_row_ids(layout.seq_len, mod_segments, device)
            if len(layout._seg_ids_cache) > 8:
                layout._seg_ids_cache.clear()
            layout._seg_ids_cache[seg_key] = seg_ids

        if spark_ctrl is not None:
            spark_ctrl.prepare_step(layout, step_idx, force_dense=veda_force_dense)
        if sol3_ctrl is not None:
            sol3_ctrl.prepare_step(layout, step_idx, force_dense=veda_force_dense)
        if veda_ctrl is not None:
            veda_ctrl.prepare_step(
                layout,
                step_idx,
                sparsity_override=veda_sparsity_override,
                force_dense=veda_force_dense,
            )

        # Pre-allocate ONE reusable QKV workspace per step (eliminates 50x repeated torch.empty fragmentation!)
        qkv_ws: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if layout.seq_len > q_chunk_tokens or spark_ctrl is not None or sol3_ctrl is not None or veda_ctrl is not None:
            attn0 = self.blocks[0].attn
            qkv_ws = (
                torch.empty((1, layout.seq_len, attn0.heads, attn0.head_dim), device=device, dtype=dtype),
                torch.empty((1, layout.seq_len, attn0.heads, attn0.head_dim), device=device, dtype=dtype),
                torch.empty((1, layout.seq_len, attn0.heads, attn0.head_dim), device=device, dtype=dtype),
            )

        def _run_block(b_idx: int, blk: nn.Module) -> None:
            nonlocal h
            h_before_sub = None
            h_before_full = None
            if delta_skipper is not None and delta_skipper.enabled:
                need_probe, need_rec = delta_skipper.needs_pre_snapshot(b_idx)
                if need_probe:
                    h_before_sub = h[::16].detach().float().clone()
                if need_rec:
                    h_before_full = h.detach().clone()
            h = blk(
                h,
                t_emb,
                mod_segments,
                rope_freqs,
                q_chunk_tokens=q_chunk_tokens,
                mlp_chunk_tokens=mlp_chunk_tokens,
                use_sage=use_sage,
                dense_backend=dense_backend,
                seg_ids=seg_ids,
                veda_ctrl=veda_ctrl,
                sol3_ctrl=sol3_ctrl,
                spark_ctrl=spark_ctrl,
                block_idx=b_idx,
                diffaid_lang_spans=diffaid_lang_spans,
                diffaid_alpha=float(diffaid_alpha),
                untwist_spans=untwist_spans,
                untwist_vec=untwist_vec,
                qkv_workspace=qkv_ws,
            )
            if delta_skipper is not None and delta_skipper.enabled and (h_before_sub is not None or h_before_full is not None):
                delta_skipper.record_after_block(
                    b_idx,
                    h,
                    h_before_sub=h_before_sub,
                    h_before_full=h_before_full,
                )
                del h_before_sub, h_before_full

        def _on_skip_block(b_idx: int) -> None:
            if delta_skipper is not None and delta_skipper.enabled:
                delta_skipper.apply_skipped_block_inplace(b_idx, h)

        # Conservative cross-step middle-block residual caching (Blocks 0..1 probe -> decide skip 2..45 -> Blocks 46..49 tail!)
        # Guardrails enforced by caller (`step_cache['allow_skip']` is False on first 2 and last 2 steps!).
        if step_cache is not None and step_cache.get("enabled", False):
            probe_end = int(step_cache.get("probe_end", 2))
            tail_start = int(step_cache.get("tail_start", 46))
            # Subsampled 1/4th probe fingerprint on CPU in BF16 (ZERO GPU FP32 spike, <100 MiB RAM even at 15s!)
            h_before_probe = h[::4].detach().cpu()
            probe_skip = set(range(probe_end, self.num_layers))
            if streamer is not None:
                streamer.run_blocks_streaming(_run_block, skip_set=probe_skip)
            else:
                for bi in range(probe_end):
                    _run_block(bi, self.blocks[bi])
            probe_delta = h[::4].detach().cpu().float().sub_(h_before_probe.float())
            del h_before_probe

            did_skip = False
            prev_pd = step_cache.get("prev_probe_delta")
            mid_delta = step_cache.get("mid_delta")
            rel_change = 1.0
            if prev_pd is not None and mid_delta is not None:
                rel_change = float((probe_delta - prev_pd).norm() / (prev_pd.norm() + 1e-8))
                step_cache["last_rel_change"] = round(rel_change, 5)
                can_skip = (
                    bool(step_cache.get("allow_skip", False))
                    and step_cache.get("consec_skips", 0) < int(step_cache.get("max_consec_skip", 1))
                    and (step_cache.get("accum_rel", 0.0) + rel_change) < float(step_cache.get("threshold", 0.09))
                )
                if can_skip:
                    # Skip ALL middle blocks 2..45 (ZERO PCIe cold-block transfer, ZERO compute!)
                    h.add_(mid_delta.to(device=h.device, dtype=h.dtype))
                    step_cache["accum_rel"] = step_cache.get("accum_rel", 0.0) + rel_change
                    step_cache["consec_skips"] = step_cache.get("consec_skips", 0) + 1
                    step_cache["skipped_steps"] = step_cache.get("skipped_steps", 0) + 1
                    step_cache["last_step_skipped"] = True
                    did_skip = True

            if not did_skip:
                h_pre_mid = h.detach().cpu()
                # Stream ONLY middle blocks 2..45 (skip_set skips probe 0..1 & tail 46..49 which run separately!)
                mid_skip = set(range(0, probe_end)) | set(range(tail_start, self.num_layers))
                if skip_set:
                    mid_skip |= set(skip_set)
                if streamer is not None:
                    streamer.run_blocks_streaming(_run_block, skip_set=mid_skip)
                else:
                    for bi in range(probe_end, tail_start):
                        if not skip_set or bi not in skip_set:
                            _run_block(bi, self.blocks[bi])
                # In-place subtraction on CPU avoids extra 400-1100 MiB allocation!
                mid_d = h.detach().cpu()
                mid_d.sub_(h_pre_mid)
                del h_pre_mid
                step_cache["mid_delta"] = mid_d
                step_cache["prev_probe_delta"] = probe_delta
                step_cache["accum_rel"] = 0.0
                step_cache["consec_skips"] = 0
                step_cache["last_step_skipped"] = False

            # Always execute tail blocks 46..49 (hot on GPU when budget allows, streamed seamlessly on 10s/15s!)
            tail_skip = set(range(0, tail_start))
            if streamer is not None:
                streamer.run_blocks_streaming(_run_block, skip_set=tail_skip)
            else:
                for bi in range(tail_start, self.num_layers):
                    _run_block(bi, self.blocks[bi])
        elif streamer is not None:
            streamer.run_blocks_streaming(
                _run_block,
                skip_set=skip_set,
                on_skip_fn=_on_skip_block if (delta_skipper is not None and delta_skipper.enabled) else None,
            )
        else:
            for b_idx, blk in enumerate(self.blocks):
                if skip_set and b_idx in skip_set:
                    if delta_skipper is not None and delta_skipper.enabled:
                        _on_skip_block(b_idx)
                    continue
                _run_block(b_idx, blk)
        if delta_skipper is not None and delta_skipper.enabled:
            delta_skipper.finish_step()

        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        target_hidden = (h[va:vb].detach().clone(), h[aa:ab].detach().clone()) if return_target_hidden else None
        v_pred, a_pred = self.final_layer(h, t_emb, (va, vb, t_row[seg_t["video"]]), (aa, ab, t_row[seg_t["audio"]]))
        del h, qkv_ws

        video_out = unpatchify_video(v_pred, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a_pred)
        v_vel = -video_out.to(video_x.dtype)
        a_vel = -audio_out.to(audio_x.dtype)
        if return_target_hidden:
            return v_vel, a_vel, target_hidden
        return v_vel, a_vel
