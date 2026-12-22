# -*- coding: utf-8 -*-
"""Lossless Native Windows SM120 Triton Fused Kernels for MiniMax-H3 (runtime_h3/triton_kernels_h3.py).

Strictly pure Triton (ZERO CuTe DSL, 100% native Windows + Triton 3.6.0 compatible):
  1. `triton_mod_scale_shift_inplace`: Fuses per-modality AdaLN scale+shift across all segments
     in ONE kernel launch (eliminates 50x Python segment loops and intermediate casts).
  2. `triton_mod_gate_add_inplace`: Fuses per-modality AdaLN gated residual addition in ONE launch.
  3. `triton_fused_swiglu`: Reads `[M, 2*FFN]` directly in SRAM registers, computes `silu(g1) * g2`,
     and writes contiguous `[M, FFN]` BF16 (eliminates 224+ MiB temp tensor & non-contiguous copies).
"""
from __future__ import annotations

from typing import Any, List, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def build_seg_row_ids(seq_len: int, mod_segments: List[Tuple[int, int, Any]], device: torch.device) -> torch.Tensor:
    """Precompute dense `[seq_len]` int32 row-index map once per step for fused AdaLN Triton kernels."""
    seg_ids = torch.empty((seq_len,), dtype=torch.int32, device=device)
    for a, b, row in mod_segments:
        if torch.is_tensor(row):
            seg_ids[a:b] = row.to(device=device, dtype=torch.int32)
        else:
            seg_ids[a:b] = int(row)
    return seg_ids


if HAS_TRITON:

    @triton.jit
    def _mod_scale_shift_kernel(
        h_ptr,
        shift_ptr,
        scale_ptr,
        seg_ptr,
        stride_h: tl.constexpr,
        stride_m: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        seg = tl.load(seg_ptr + row)
        col_base = tl.program_id(1) * BLOCK_D
        offs = col_base + tl.arange(0, BLOCK_D)
        mask = offs < D

        h_off = row * stride_h + offs
        m_off = seg * stride_m + offs

        h_val = tl.load(h_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
        sh_val = tl.load(shift_ptr + m_off, mask=mask, other=0.0).to(tl.float32)
        sc_val = tl.load(scale_ptr + m_off, mask=mask, other=0.0).to(tl.float32)

        out = h_val * (1.0 + sc_val) + sh_val
        tl.store(h_ptr + h_off, out.to(h_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mod_gate_add_kernel(
        x_ptr,
        gate_ptr,
        other_ptr,
        seg_ptr,
        stride_x: tl.constexpr,
        stride_g: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        seg = tl.load(seg_ptr + row)
        col_base = tl.program_id(1) * BLOCK_D
        offs = col_base + tl.arange(0, BLOCK_D)
        mask = offs < D

        x_off = row * stride_x + offs
        g_off = seg * stride_g + offs

        x_val = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        o_val = tl.load(other_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        g_val = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)

        out = x_val + o_val * g_val
        tl.store(x_ptr + x_off, out.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_swiglu_kernel(
        g_ptr,
        out_ptr,
        stride_g: tl.constexpr,
        stride_o: tl.constexpr,
        FFN: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_base = tl.program_id(1) * BLOCK_F
        offs = col_base + tl.arange(0, BLOCK_F)
        mask = offs < FFN

        g1 = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(g_ptr + row * stride_g + FFN + offs, mask=mask, other=0.0).to(tl.float32)
        silu_g1 = g1 * tl.sigmoid(g1)
        out = silu_g1 * g2
        tl.store(out_ptr + row * stride_o + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def triton_mod_scale_shift_inplace(
    h: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    seg_ids: torch.Tensor,
) -> torch.Tensor:
    if not (HAS_TRITON and h.is_cuda and h.is_contiguous()):
        for r in range(shift.shape[0]):
            m = seg_ids == r
            if m.any():
                h[m] = h[m] * (1.0 + scale[r].to(h.dtype)) + shift[r].to(h.dtype)
        return h
    S, D = h.shape
    sh = shift.contiguous()
    sc = scale.contiguous()
    BLOCK_D = 1024
    grid = (S, triton.cdiv(D, BLOCK_D))
    _mod_scale_shift_kernel[grid](
        h, sh, sc, seg_ids,
        stride_h=h.stride(0),
        stride_m=sh.stride(0),
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return h


def triton_mod_gate_add_inplace(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    seg_ids: torch.Tensor,
) -> torch.Tensor:
    if not (HAS_TRITON and x.is_cuda and x.is_contiguous() and other.is_contiguous()):
        for r in range(gate.shape[0]):
            m = seg_ids == r
            if m.any():
                x[m] = x[m] + other[m] * gate[r].to(x.dtype)
        return x
    S, D = x.shape
    gt = gate.contiguous()
    BLOCK_D = 1024
    grid = (S, triton.cdiv(D, BLOCK_D))
    _mod_gate_add_kernel[grid](
        x, gt, other, seg_ids,
        stride_x=x.stride(0),
        stride_g=gt.stride(0),
        D=D,
        BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    return x


def triton_fused_swiglu(g: torch.Tensor) -> torch.Tensor:
    """Fused `[M, 2*FFN] -> [M, FFN]` SwiGLU (`silu(g[:, :FFN]) * g[:, FFN:]`)."""
    if not (HAS_TRITON and g.is_cuda and g.is_contiguous()):
        g1, g2 = g.chunk(2, dim=-1)
        return (F.silu(g1) * g2).contiguous()
    M, two_f = g.shape
    ffn = two_f // 2
    out = torch.empty((M, ffn), device=g.device, dtype=g.dtype)
    BLOCK_F = 1024
    grid = (M, triton.cdiv(ffn, BLOCK_F))
    _fused_swiglu_kernel[grid](
        g, out,
        stride_g=g.stride(0),
        stride_o=out.stride(0),
        FFN=ffn,
        BLOCK_F=BLOCK_F,
        num_warps=4,
    )
    return out
