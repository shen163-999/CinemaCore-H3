# -*- coding: utf-8 -*-
"""100% Dynamic quant_map Streaming Weight Loader (Zero ComfyUI, Zero Persistent Mmap).

Key engineering invariants:
1. ZERO hardcoded 384/396 layer lists: dynamically inspects per-layer `.weight_s_rel` (W4A8)
   vs `.weight_scale` (INT8 ConvRot) vs `.comfy_quant` metadata.
2. ZERO persistent mmap double-RAM: streams every tensor once via RawSafeTensorsReader
   into ONE single compact CPU tensor and closes the file handle immediately!
3. Direct native SM>=80 CUDA kernels (`comfy_kitchen.w4a8_int8_linear` and
   `comfy_kitchen.backends.cuda.int8_linear(..., convrot=True)`) with flat leaf tensors
   for zero-allocation flat-arena Ping-Pong GPU streaming.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import spark_h3_kitchen as _shk
    from spark_h3_kitchen.backends import cuda as _shk_cuda
    if getattr(_shk_cuda, "_C", None) is not None:
        ck = _shk
        _CK_CUDA = _shk_cuda
    else:
        raise ImportError("spark_h3_kitchen._C unavailable")
except Exception:
    import comfy_kitchen as ck
    from comfy_kitchen.backends import cuda as _CK_CUDA
import torch
import torch.nn as nn
import torch.nn.functional as F

from surgery_h3.stream_safetensors import RawSafeTensorsReader

BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.")
_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
_CK_W4A8_FALLBACK_ACTIVE = False
_CK_W4A8_FALLBACK_LOGGED = False


def _regular_hadamard(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(size), str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype,
        device=device,
    )
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h = h.mul(size ** -0.5).contiguous()
    _HADAMARD_CACHE[key] = h
    return h


def _rotate_activation(x: torch.Tensor, group_size: int) -> torch.Tensor:
    gs = int(group_size or 0)
    if gs <= 0:
        return x
    feat = int(x.shape[-1])
    h = _regular_hadamard(gs, x.device, x.dtype)
    return torch.matmul(x.reshape(-1, feat // gs, gs), h).reshape(x.shape)


class V2W4A8Linear(nn.Module):
    """Flat-tensor W4A8 ConvRot Linear executing directly on comfy_kitchen.w4a8_int8_linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        has_bias: bool = False,
        out_dtype: torch.dtype = torch.bfloat16,
        has_svd: bool = False,
        svd_on_rotated: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_dtype = out_dtype
        self.svd_on_rotated = bool(svd_on_rotated)

        # Flat leaf buffers (bound directly to GPU Ping-Pong arena views for cold blocks!)
        self.register_buffer("qdata", torch.empty(0, dtype=torch.int8), persistent=True)
        self.register_buffer("s_rel", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=True)
        self.register_buffer("s_channel", torch.empty(0, dtype=torch.float32), persistent=True)
        self.register_buffer("codebook", torch.empty(0, dtype=torch.float32), persistent=True)
        if has_bias:
            self.register_buffer("bias", torch.empty(0, dtype=out_dtype), persistent=True)
        else:
            self.bias = None
        # Optional SVDQuant low-rank residual branches (packed as flat buffers into cold Ping-Pong slots)
        if has_svd:
            self.register_buffer("svd_down", torch.empty(0, dtype=out_dtype), persistent=True)
            self.register_buffer("svd_up", torch.empty(0, dtype=out_dtype), persistent=True)
        else:
            self.svd_down = None
            self.svd_up = None
        # Optional runtime bypass LoRA (flat buffers auto-packed into Ping-Pong; zero cost when lora_scale == 0.0!)
        self.register_buffer("lora_down", torch.empty(0, dtype=out_dtype), persistent=False)
        self.register_buffer("lora_up", torch.empty(0, dtype=out_dtype), persistent=False)
        self.lora_base_scale: float = 0.0
        self.lora_scale: float = 0.0

    def _forward_chunked_fallback(self, x_in: torch.Tensor) -> torch.Tensor:
        """Self-contained universal W4A8 fallback (zero external `shared` dependency) if native ck kernel rejects a GPU arch."""
        x_rot = _rotate_activation(x_in, self.convrot_groupsize)
        orig_shape = x_rot.shape
        x_2d = x_rot.reshape(-1, orig_shape[-1])
        cb = self.codebook.to(device=x_rot.device, dtype=torch.float32) if self.codebook.numel() > 0 else None
        out = torch.empty((x_2d.shape[0], self.out_features), dtype=self.out_dtype, device=x_rot.device)
        row_chunk = 2048
        gs = int(self.group_size)
        for r0 in range(0, self.out_features, row_chunk):
            r1 = min(self.out_features, r0 + row_chunk)
            qd = self.qdata[r0:r1].to(torch.uint8)
            lo = (qd & 0x0F).to(torch.long)
            hi = ((qd >> 4) & 0x0F).to(torch.long)
            idx = torch.stack((lo, hi), dim=-1).reshape(r1 - r0, -1)
            vals = cb[idx] if cb is not None else (idx.to(torch.float32) - 8.0)
            sr = self.s_rel[r0:r1].to(torch.float32).repeat_interleave(gs, dim=-1)
            sc = self.s_channel[r0:r1].to(torch.float32).unsqueeze(1)
            w_bf16 = (vals * sr * sc).to(self.out_dtype)
            b_c = self.bias[r0:r1] if self.bias is not None else None
            out[:, r0:r1] = F.linear(x_2d, w_bf16, b_c)
        return out.reshape(*orig_shape[:-1], self.out_features)

    def _apply_svd_residual(self, x_in: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.svd_down is not None and self.svd_up is not None and self.svd_down.numel() > 0:
            x_svd = _rotate_activation(x_in, self.convrot_groupsize) if self.svd_on_rotated else x_in
            # Always compute SVD residual in x_svd's wide-range dtype (BF16) to prevent FP16 >65504 overflow!
            w_dn = self.svd_down if self.svd_down.dtype == x_svd.dtype else self.svd_down.to(x_svd.dtype)
            w_up = self.svd_up if self.svd_up.dtype == x_svd.dtype else self.svd_up.to(x_svd.dtype)
            res = F.linear(F.linear(x_svd, w_dn), w_up)
            out.add_(res if res.dtype == out.dtype else res.to(out.dtype))
        if self.lora_scale != 0.0 and self.lora_down.numel() > 0 and self.lora_up.numel() > 0:
            ld = self.lora_down if self.lora_down.dtype == x_in.dtype else self.lora_down.to(x_in.dtype)
            lu = self.lora_up if self.lora_up.dtype == x_in.dtype else self.lora_up.to(x_in.dtype)
            lres = F.linear(F.linear(x_in, ld), lu)
            eff = float(self.lora_scale) * float(self.lora_base_scale)
            out.add_(lres if lres.dtype == out.dtype else lres.to(out.dtype), alpha=eff)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global _CK_W4A8_FALLBACK_ACTIVE, _CK_W4A8_FALLBACK_LOGGED
        x_in = x if x.dtype == self.out_dtype else x.to(self.out_dtype)
        if not _CK_W4A8_FALLBACK_ACTIVE:
            try:
                out = ck.w4a8_int8_linear(
                    x_in,
                    self.qdata,
                    self.s_rel,
                    self.s_channel,
                    codebook=self.codebook if self.codebook.numel() > 0 else None,
                    correction=None,
                    bias=self.bias,
                    group_size=self.group_size,
                    convrot_groupsize=self.convrot_groupsize,
                    out_dtype=self.out_dtype,
                )
                return self._apply_svd_residual(x_in, out)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("no kernel image", "unsupported", "not implemented", "arch", "cuda error")):
                    _CK_W4A8_FALLBACK_ACTIVE = True
                    if not _CK_W4A8_FALLBACK_LOGGED:
                        print(f"[V2W4A8Linear] Native ck.w4a8_int8_linear unavailable on this GPU ({exc}); falling back to universal chunked W4A8.", flush=True)
                        _CK_W4A8_FALLBACK_LOGGED = True
                else:
                    raise
        out = self._forward_chunked_fallback(x_in)
        return self._apply_svd_residual(x_in, out)


class V2Int8ConvRotLinear(nn.Module):
    """INT8 ConvRot Linear supporting both exact W8A16 (DiT protected layers) and fast W8A8 CUDA TC (Stage 3 VAE).

    - `use_fast_w8a8=False` (default, DiT Block 25 & protected layers): exact W8A16 BF16 activations x INT8
      row-scaled weights with <=32 MiB chunked temp VRAM.
    - `use_fast_w8a8=True` (Stage 3 36L native VideoVAE): direct `comfy_kitchen.backends.cuda.int8_linear(..., convrot=True)`
      true W8A8 INT8 Tensor Core kernel (~14x faster on SM120 for 2048->8192 FFN!), with automatic fallback to W8A16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        convrot_groupsize: int = 256,
        has_bias: bool = False,
        out_dtype: torch.dtype = torch.bfloat16,
        use_fast_w8a8: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_dtype = out_dtype
        self.use_fast_w8a8 = bool(use_fast_w8a8)
        self._fast_w8a8_failed = False

        self.register_buffer("qdata", torch.empty(0, dtype=torch.int8), persistent=True)
        self.register_buffer("w_scale", torch.empty(0, dtype=torch.float32), persistent=True)
        if has_bias:
            self.register_buffer("bias", torch.empty(0, dtype=out_dtype), persistent=True)
        else:
            self.bias = None
        self.register_buffer("lora_down", torch.empty(0, dtype=out_dtype), persistent=False)
        self.register_buffer("lora_up", torch.empty(0, dtype=out_dtype), persistent=False)
        self.lora_base_scale: float = 0.0
        self.lora_scale: float = 0.0

    def _apply_lora_inplace(self, x_in: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.lora_scale != 0.0 and self.lora_down.numel() > 0 and self.lora_up.numel() > 0:
            ld = self.lora_down if self.lora_down.dtype == x_in.dtype else self.lora_down.to(x_in.dtype)
            lu = self.lora_up if self.lora_up.dtype == x_in.dtype else self.lora_up.to(x_in.dtype)
            lres = F.linear(F.linear(x_in, ld), lu)
            eff = float(self.lora_scale) * float(self.lora_base_scale)
            out.add_(lres if lres.dtype == out.dtype else lres.to(out.dtype), alpha=eff)
        return out

    def _row_scale_1d(self) -> torch.Tensor:
        ws = self.w_scale.reshape(-1)
        if ws.numel() == 1 and self.out_features > 1:
            ws = ws.expand(self.out_features).contiguous()
        return ws

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x if x.dtype == self.out_dtype else x.to(self.out_dtype)

        # Fast true W8A8 INT8 Tensor Core kernel path (Stage 3 36L native VideoVAE only!)
        if self.use_fast_w8a8 and not self._fast_w8a8_failed and x_in.is_cuda:
            try:
                orig_shape = x_in.shape
                x_2d = x_in.reshape(-1, orig_shape[-1])
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                ws = self._row_scale_1d()
                out_2d = _CK_CUDA.int8_linear(
                    x_2d,
                    self.qdata,
                    ws,
                    bias=self.bias,
                    out_dtype=self.out_dtype,
                    convrot=(self.convrot_groupsize > 0),
                    convrot_groupsize=max(64, self.convrot_groupsize) if self.convrot_groupsize > 0 else 256,
                )
                return self._apply_lora_inplace(x_in, out_2d.reshape(*orig_shape[:-1], self.out_features))
            except Exception as exc:
                self._fast_w8a8_failed = True
                print(
                    f"[V2Int8ConvRotLinear WARN] Fast W8A8 CUDA kernel failed ({type(exc).__name__}: {exc}); "
                    f"falling back safely to exact W8A16.",
                    flush=True,
                )

        x_rot = _rotate_activation(x_in, self.convrot_groupsize)
        ws = self._row_scale_1d()
        # Chunked row dequantization keeps temporary BF16/FP16 weight footprint <= 32 MiB (safe on 8GB!)
        row_chunk = 4096
        if self.out_features <= row_chunk:
            w_bf16 = self.qdata.to(self.out_dtype) * ws.to(self.out_dtype).unsqueeze(1)
            out = F.linear(x_rot, w_bf16, self.bias)
            return self._apply_lora_inplace(x_in, out)

        orig_shape = x_rot.shape
        x_2d = x_rot.reshape(-1, orig_shape[-1])
        out = torch.empty((x_2d.shape[0], self.out_features), dtype=self.out_dtype, device=x_rot.device)
        for r0 in range(0, self.out_features, row_chunk):
            r1 = min(self.out_features, r0 + row_chunk)
            w_c = self.qdata[r0:r1].to(self.out_dtype) * ws[r0:r1].to(self.out_dtype).unsqueeze(1)
            b_c = self.bias[r0:r1] if self.bias is not None else None
            out[:, r0:r1] = F.linear(x_2d, w_c, b_c)
        return self._apply_lora_inplace(x_in, out.reshape(*orig_shape[:-1], self.out_features))


def _normalize_key(raw_key: str, *, allow_unprefixed: bool = False) -> Optional[str]:
    if raw_key.startswith("model.diffusion_model."):
        return raw_key[len("model.diffusion_model.") :]
    if raw_key.startswith("diffusion_model."):
        return raw_key[len("diffusion_model.") :]
    if allow_unprefixed:
        return raw_key
    return None


def _decode_comfy_quant(raw_bytes: bytes) -> Dict[str, Any]:
    try:
        return json.loads(raw_bytes.decode("utf-8").rstrip("\x00 \t\r\n"))
    except Exception:
        return {}


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for p in dotted_name.split("."):
        cur = getattr(cur, p)
    return cur


def _assign_leaf_tensor(root: nn.Module, dotted_param: str, tensor: torch.Tensor) -> None:
    parts = dotted_param.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))


def inspect_ltx_v2_header(
    ckpt_path: str | Path,
    *,
    block_prefix: str = "transformer_blocks",
    allow_unprefixed: bool = False,
) -> Dict[str, Any]:
    """Zero-RAM header-only scan returning exact per-block and non-block runtime byte budgets.

    Allows Stage 2 to compute Hot/Cold VRAM partition BEFORE reading a single weight byte,
    so Hot blocks stream directly to GPU without ever occupying CPU RAM (zero pagefile bloat!).
    """
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    blk_re = BLOCK_RE if block_prefix == "transformer_blocks" else re.compile(rf"^{re.escape(block_prefix)}\.(\d+)\.")
    block_bytes: Dict[int, int] = defaultdict(int)
    non_block_bytes = 0
    with RawSafeTensorsReader(ckpt_p) as rf:
        for rk, info in rf.index.items():
            nk = _normalize_key(rk, allow_unprefixed=allow_unprefixed)
            if nk is None or nk.endswith(".comfy_quant") or nk.endswith(".weight_correction"):
                continue
            shape = info["shape"]
            numel = 1
            for d in shape:
                numel *= int(d)
            # Runtime dtypes match load_ltx_v2_dynamic exact conversions:
            if nk.endswith(".weight_s_channel") or nk.endswith(".weight_scale") or nk.endswith(".weight_codebook"):
                nb = numel * 4
            elif nk.endswith(".bias"):
                nb = numel * 2
            else:
                s0, s1 = info["data_offsets"]
                nb = int(s1 - s0)
            m = blk_re.match(nk)
            if m:
                block_bytes[int(m.group(1))] += nb
            else:
                non_block_bytes += nb

    return {
        "block_bytes": {int(k): int(v) for k, v in sorted(block_bytes.items())},
        "non_block_mib": round(non_block_bytes / (1024 ** 2), 2),
        "total_weight_gib": round((non_block_bytes + sum(block_bytes.values())) / (1024 ** 3), 3),
    }


def _target_device_for_key(
    nk: str,
    hot_blocks: Optional[set[int]],
    hot_device: Optional[torch.device],
) -> Optional[torch.device]:
    if hot_device is None or hot_blocks is None:
        return None
    m = BLOCK_RE.match(nk)
    if m is None:
        return hot_device  # Non-block weights always go directly to Hot GPU!
    return hot_device if int(m.group(1)) in hot_blocks else None


def load_ltx_v2_dynamic(
    ckpt_path: str | Path,
    fallback_config_path: str | Path,
    *,
    default_dtype: torch.dtype = torch.bfloat16,
    hot_blocks: Optional[set[int]] = None,
    hot_device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Stream-load LTX-2.5 AVTransformer with 100% dynamic quant_map and direct-to-GPU Hot placement.

    When `hot_blocks` and `hot_device` are provided, Hot blocks + non-block modules stream directly
    onto GPU one tensor at a time (peak CPU RAM = only the Cold pool -> ~0 MB Windows pagefile!).
    """
    from accelerate import init_empty_weights
    from models.ltx2.ltx_core.model.transformer import LTXModelConfigurator, X0Model

    t0 = time.perf_counter()
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    # Pass 1: Read header ONLY (zero mmap) -> build dynamic quant_map & model skeleton
    with RawSafeTensorsReader(ckpt_p) as rf:
        meta = dict(rf.metadata or {})
        if "config" in meta:
            model_cfg = json.loads(meta["config"])
        else:
            model_cfg = json.loads(Path(fallback_config_path).read_text(encoding="utf-8"))

        # Map normalized model keys -> raw checkpoint keys
        norm_to_raw: Dict[str, str] = {}
        for rk in rf.keys():
            nk = _normalize_key(rk)
            if nk is not None:
                norm_to_raw[nk] = rk

        w4a8_bases: List[str] = []
        int8_bases: List[str] = []
        owned_keys = set()

        for nk in norm_to_raw:
            if nk.endswith(".weight_s_rel"):
                base = nk[: -len(".weight_s_rel")]
                w4a8_bases.append(base)
                owned_keys.update(
                    (
                        base + ".weight",
                        base + ".weight_s_rel",
                        base + ".weight_s_channel",
                        base + ".weight_codebook",
                        base + ".weight_correction",
                        base + ".comfy_quant",
                        base + ".bias",
                    )
                )
            elif nk.endswith(".weight_scale"):
                base = nk[: -len(".weight_scale")]
                int8_bases.append(base)
                owned_keys.update(
                    (
                        base + ".weight",
                        base + ".weight_scale",
                        base + ".comfy_quant",
                        base + ".bias",
                    )
                )

        # Instantiate empty model structure (0 RAM!)
        with init_empty_weights():
            velocity_model = LTXModelConfigurator.from_config(model_cfg)

        # Dynamically replace quantized nn.Linear modules and stream weights sequentially!
        quant_map: Dict[str, str] = {}
        block_bytes: Dict[int, int] = defaultdict(int)
        non_block_bytes = 0

        def _account_bytes(nk_name: str, t: torch.Tensor) -> None:
            nonlocal non_block_bytes
            nb = int(t.numel() * t.element_size())
            m = BLOCK_RE.match(nk_name)
            if m:
                block_bytes[int(m.group(1))] += nb
            else:
                non_block_bytes += nb

        def _place(t: torch.Tensor, dst: Optional[torch.device]) -> torch.Tensor:
            t_c = t.contiguous()
            return t_c.to(dst) if dst is not None else t_c

        # 1. Load all W4A8 layers (dynamically discovered!)
        for base in w4a8_bases:
            dst = _target_device_for_key(base, hot_blocks, hot_device)
            qcfg = {}
            if (base + ".comfy_quant") in norm_to_raw:
                raw_q, _, _ = rf.read_raw(norm_to_raw[base + ".comfy_quant"])
                qcfg = _decode_comfy_quant(raw_q)
            gs = int(qcfg.get("group_size", 16))
            cgs = int(qcfg.get("convrot_groupsize", 256))
            qdata = rf.read_tensor(norm_to_raw[base + ".weight"])
            out_f, packed_k = int(qdata.shape[0]), int(qdata.shape[1])
            qdata = _place(qdata, dst)
            s_rel = _place(rf.read_tensor(norm_to_raw[base + ".weight_s_rel"]), dst)
            s_ch = _place(rf.read_tensor(norm_to_raw[base + ".weight_s_channel"]).to(torch.float32), dst)
            cb = _place(
                rf.read_tensor(norm_to_raw[base + ".weight_codebook"]).to(torch.float32)
                if (base + ".weight_codebook") in norm_to_raw
                else torch.empty(0, dtype=torch.float32),
                dst,
            )
            has_bias = (base + ".bias") in norm_to_raw
            bias_t = _place(rf.read_tensor(norm_to_raw[base + ".bias"]).to(default_dtype), dst) if has_bias else None

            mod = V2W4A8Linear(packed_k * 2, out_f, group_size=gs, convrot_groupsize=cgs, has_bias=has_bias, out_dtype=default_dtype)
            mod.qdata = qdata
            mod.s_rel = s_rel
            mod.s_channel = s_ch
            mod.codebook = cb
            if has_bias and bias_t is not None:
                mod.bias = bias_t
            _set_submodule(velocity_model, base, mod)
            quant_map[base] = "asym_w4a8_int8"
            for t in (mod.qdata, mod.s_rel, mod.s_channel, mod.codebook):
                _account_bytes(base, t)
            if bias_t is not None:
                _account_bytes(base, mod.bias)

        # 2. Load all INT8 ConvRot layers (dynamically discovered!)
        for base in int8_bases:
            dst = _target_device_for_key(base, hot_blocks, hot_device)
            qcfg = {}
            if (base + ".comfy_quant") in norm_to_raw:
                raw_q, _, _ = rf.read_raw(norm_to_raw[base + ".comfy_quant"])
                qcfg = _decode_comfy_quant(raw_q)
            cgs = int(qcfg.get("convrot_groupsize", 256)) if bool(qcfg.get("convrot", True)) else 0
            qdata = rf.read_tensor(norm_to_raw[base + ".weight"])
            out_f, in_f = int(qdata.shape[0]), int(qdata.shape[1])
            qdata = _place(qdata, dst)
            w_sc = _place(rf.read_tensor(norm_to_raw[base + ".weight_scale"]).to(torch.float32).reshape(-1), dst)
            has_bias = (base + ".bias") in norm_to_raw
            bias_t = _place(rf.read_tensor(norm_to_raw[base + ".bias"]).to(default_dtype), dst) if has_bias else None

            mod = V2Int8ConvRotLinear(
                in_f,
                out_f,
                convrot_groupsize=cgs,
                has_bias=has_bias,
                out_dtype=default_dtype,
                use_fast_w8a8=bool(use_fast_w8a8_int8),
            )
            mod.qdata = qdata
            mod.w_scale = w_sc
            if has_bias and bias_t is not None:
                mod.bias = bias_t
            _set_submodule(velocity_model, base, mod)
            quant_map[base] = "int8_convrot"
            _account_bytes(base, mod.qdata)
            _account_bytes(base, mod.w_scale)
            if bias_t is not None:
                _account_bytes(base, mod.bias)

        # 3. Load all remaining non-quantized whitelist tensors (AdaLN, norms, head/tail, scale_shift_table)
        other_count = 0
        for nk, rk in norm_to_raw.items():
            if nk in owned_keys or nk.endswith(".comfy_quant"):
                continue
            dst = _target_device_for_key(nk, hot_blocks, hot_device)
            t = rf.read_tensor(rk)
            # Keep float32 tensors that require fp32 precision or convert bf16 cleanly
            if t.dtype in (torch.float16, torch.bfloat16):
                t = t.to(default_dtype)
            t = _place(t, dst)
            _assign_leaf_tensor(velocity_model, nk, t)
            _account_bytes(nk, t)
            other_count += 1

    # File handle is NOW CLOSED — zero persistent mmap handle in Windows RAM!
    # Verify NO meta tensors remain anywhere in the model
    meta_left = [n for n, p in velocity_model.named_parameters() if p.is_meta] + [
        n for n, b in velocity_model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Dynamic loader left {len(meta_left)} uninitialized meta tensors: {meta_left[:8]}")

    velocity_model.eval().requires_grad_(False)
    x0_model = X0Model(velocity_model)
    x0_model.eval().requires_grad_(False)
    gc.collect()

    total_bytes = non_block_bytes + sum(block_bytes.values())
    summary = {
        "checkpoint": str(ckpt_p),
        "dit_int8_fast_w8a8": bool(use_fast_w8a8_int8),
        "dynamic_w4a8_layers": len(w4a8_bases),
        "dynamic_int8_layers": len(int8_bases),
        "other_whitelist_tensors": other_count,
        "total_weight_gib": round(total_bytes / (1024 ** 3), 3),
        "non_block_mib": round(non_block_bytes / (1024 ** 2), 2),
        "block_bytes": {int(k): int(v) for k, v in sorted(block_bytes.items())},
        "load_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return x0_model, summary


H3_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")
_COLD_ALIGN_BYTES = 16
_COLD_SECTOR_BYTES = 4096
_COLD_CACHE_VERSION = 1


def _block_idx_for_h3_key(nk: str) -> Optional[int]:
    m = H3_BLOCK_RE.match(nk)
    return int(m.group(1)) if m is not None else None


def _align_up_bytes(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _dtype_to_str(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def _str_to_dtype(name: str) -> torch.dtype:
    dt = getattr(torch, str(name), None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"Unknown torch dtype in cold cache metadata: {name}")
    return dt


def _pack_h3_block_and_free(blk: nn.Module) -> Tuple[bytes, int, int, List[Dict[str, Any]]]:
    """Pack one cold block's leaves into 16B-aligned contiguous bytes padded to 4096B NVMe sector & free CPU RAM."""
    leaves: List[Tuple[str, nn.Module, str, bool, torch.Tensor]] = []
    for rel_name, sub_mod in blk.named_modules():
        for pname, p in list(sub_mod._parameters.items()):
            if p is not None and p.numel() > 0:
                leaves.append((rel_name, sub_mod, pname, True, p.detach()))
        for bname, b in list(sub_mod._buffers.items()):
            if b is not None and b.numel() > 0:
                leaves.append((rel_name, sub_mod, bname, False, b.detach()))

    offset = 0
    leaf_meta: List[Dict[str, Any]] = []
    for rel_name, _sub_mod, attr, is_p, t in leaves:
        nbytes = int(t.numel() * t.element_size())
        off = _align_up_bytes(offset, _COLD_ALIGN_BYTES)
        leaf_meta.append(
            {
                "mod": rel_name,
                "attr": attr,
                "is_param": bool(is_p),
                "offset": int(off),
                "nbytes": int(nbytes),
                "dtype": _dtype_to_str(t.dtype),
                "shape": [int(d) for d in t.shape],
            }
        )
        offset = off + nbytes

    raw_bytes = _align_up_bytes(offset, _COLD_ALIGN_BYTES)
    aligned_bytes = _align_up_bytes(raw_bytes, _COLD_SECTOR_BYTES)
    buf = torch.zeros(aligned_bytes, dtype=torch.uint8, pin_memory=False)
    for (_rel_name, sub_mod, attr, is_p, t), lm in zip(leaves, leaf_meta):
        tc = t.contiguous()
        raw_u8 = tc.view(torch.uint8).reshape(-1)
        buf[lm["offset"] : lm["offset"] + lm["nbytes"]].copy_(raw_u8)
        empty_ph = torch.empty(0, dtype=t.dtype)
        if is_p:
            sub_mod._parameters[attr] = nn.Parameter(empty_ph, requires_grad=False)
        else:
            sub_mod._buffers[attr] = empty_ph
    raw_bytes_obj = bytes(memoryview(buf.numpy()))
    del buf, leaves
    return raw_bytes_obj, raw_bytes, aligned_bytes, leaf_meta


def _target_device_for_h3_key(
    nk: str,
    hot_blocks: Optional[set[int]],
    hot_device: Optional[torch.device],
) -> Optional[torch.device]:
    if hot_device is None or hot_blocks is None:
        return None
    m = H3_BLOCK_RE.match(nk)
    if m is None:
        return hot_device
    return hot_device if int(m.group(1)) in hot_blocks else None


def load_h3_dynamic(
    ckpt_path: str | Path,
    *,
    default_dtype: torch.dtype = torch.bfloat16,
    hot_blocks: Optional[set[int]] = None,
    hot_device: Optional[torch.device] = None,
    cold_cache_path: Optional[str | Path] = None,
    use_fast_w8a8_int8: bool = False,
    lora_path: Optional[str | Path] = None,
    lora_fp8_compact: bool = True,
    lora_initial_scale: float = 0.0,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Stream-load MiniMax-H3 DiT (SVDQuant W4A8 + FP32 AdaLN) with 100% dynamic quant_map & zero persistent mmap.

    When `cold_cache_path` is provided and `hot_blocks` leaves cold blocks:
      - Cache HIT: cold block weights are NEVER read into CPU RAM at all (empty placeholders + NVMe manifest).
      - Cache MISS: cold blocks are read, packed, written sequentially (4KB-aligned) to `cold_cache_path`, and freed
        ONE BLOCK AT A TIME (<= 250 MiB peak CPU RAM, ZERO Windows 16GB Swap!).
    """
    from accelerate import init_empty_weights
    from runtime_h3.h3_model import MiniMaxH3DiT

    t0 = time.perf_counter()
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    st_ckpt = ckpt_p.stat()
    lora_p = Path(lora_path) if lora_path is not None else None
    st_lora = lora_p.stat() if (lora_p is not None and lora_p.is_file()) else None
    use_nvme_cache = cold_cache_path is not None and hot_blocks is not None and hot_device is not None
    cache_bin_p = Path(cold_cache_path) if use_nvme_cache else None
    cache_meta_p = Path(str(cache_bin_p) + ".meta.json") if cache_bin_p is not None else None
    expected_sig = (
        {
            "version": _COLD_CACHE_VERSION,
            "ckpt_name": ckpt_p.name,
            "ckpt_size": int(st_ckpt.st_size),
            "ckpt_mtime_ns": int(st_ckpt.st_mtime_ns),
            "default_dtype": _dtype_to_str(default_dtype),
            "hot_blocks": sorted(int(b) for b in hot_blocks),
            "lora_name": lora_p.name if (lora_p is not None and st_lora is not None) else None,
            "lora_size": int(st_lora.st_size) if st_lora is not None else 0,
            "lora_mtime_ns": int(st_lora.st_mtime_ns) if st_lora is not None else 0,
            "lora_fp8_compact": bool(lora_fp8_compact) if st_lora is not None else False,
        }
        if use_nvme_cache and hot_blocks is not None
        else None
    )

    cached_manifest: Optional[Dict[str, Any]] = None
    cache_hit = False
    if use_nvme_cache and cache_bin_p is not None and cache_meta_p is not None:
        if cache_bin_p.is_file() and cache_meta_p.is_file():
            try:
                m_doc = json.loads(cache_meta_p.read_text(encoding="utf-8"))
                if (
                    m_doc.get("signature") == expected_sig
                    and int(m_doc.get("file_size", -1)) == int(cache_bin_p.stat().st_size)
                    and isinstance(m_doc.get("blocks"), dict)
                ):
                    cached_manifest = m_doc
                    cache_hit = True
            except Exception:
                cached_manifest = None
                cache_hit = False

    with RawSafeTensorsReader(ckpt_p) as rf:
        all_keys = list(rf.keys())
        key_set = set(all_keys)
        w4a8_bases: List[str] = []
        int8_bases: List[str] = []
        owned_keys = set()

        for nk in all_keys:
            if nk.endswith(".weight_s_rel"):
                base = nk[: -len(".weight_s_rel")]
                w4a8_bases.append(base)
                owned_keys.update(
                    (
                        base + ".weight",
                        base + ".weight_s_rel",
                        base + ".weight_s_channel",
                        base + ".weight_codebook",
                        base + ".weight_correction",
                        base + ".svd_down",
                        base + ".svd_up",
                        base + ".comfy_quant",
                        base + ".bias",
                    )
                )
            elif nk.endswith(".weight_scale"):
                base = nk[: -len(".weight_scale")]
                int8_bases.append(base)
                owned_keys.update(
                    (
                        base + ".weight",
                        base + ".weight_scale",
                        base + ".comfy_quant",
                        base + ".bias",
                    )
                )

        other_keys = [nk for nk in all_keys if nk not in owned_keys and not nk.endswith(".comfy_quant")]

        with init_empty_weights():
            model = MiniMaxH3DiT(dtype=default_dtype)

        block_bytes: Dict[int, int] = defaultdict(int)
        non_block_bytes = 0
        svd_count = 0

        def _account_size(nk_name: str, nbytes: int) -> None:
            nonlocal non_block_bytes
            m = H3_BLOCK_RE.match(nk_name)
            if m:
                block_bytes[int(m.group(1))] += int(nbytes)
            else:
                non_block_bytes += int(nbytes)

        def _account(nk_name: str, t: torch.Tensor) -> None:
            _account_size(nk_name, int(t.numel() * t.element_size()))

        def _place(t: torch.Tensor, dst: Optional[torch.device]) -> torch.Tensor:
            t_c = t.contiguous()
            return t_c.to(dst) if dst is not None else t_c

        def _mount_w4a8(base: str, dst: Optional[torch.device], *, placeholder_only: bool = False) -> None:
            nonlocal svd_count
            qcfg = {}
            if (base + ".comfy_quant") in key_set:
                raw_q, _, _ = rf.read_raw(base + ".comfy_quant")
                qcfg = _decode_comfy_quant(raw_q)
            gs = int(qcfg.get("group_size", 16))
            cgs = int(qcfg.get("convrot_groupsize", 256))
            svd_on_rot = bool(qcfg.get("svd_on_rotated", False))
            has_svd = (base + ".svd_down") in key_set and (base + ".svd_up") in key_set
            has_bias = (base + ".bias") in key_set

            w_shp = rf.index[base + ".weight"]["shape"]
            out_f, packed_k = int(w_shp[0]), int(w_shp[1])
            mod = V2W4A8Linear(
                packed_k * 2,
                out_f,
                group_size=gs,
                convrot_groupsize=cgs,
                has_bias=has_bias,
                out_dtype=default_dtype,
                has_svd=has_svd,
                svd_on_rotated=svd_on_rot,
            )
            if placeholder_only:
                mod.qdata = torch.empty(0, dtype=torch.int8)
                mod.s_rel = torch.empty(0, dtype=torch.float8_e4m3fn)
                mod.s_channel = torch.empty(0, dtype=torch.float32)
                mod.codebook = torch.empty(0, dtype=torch.float32)
                if has_bias:
                    mod.bias = torch.empty(0, dtype=default_dtype)
                if has_svd:
                    mod.svd_down = torch.empty(0, dtype=default_dtype)
                    mod.svd_up = torch.empty(0, dtype=default_dtype)
                    svd_count += 1
                _set_submodule(model, base, mod)
                return

            qdata = _place(rf.read_tensor(base + ".weight"), dst)
            s_rel = _place(rf.read_tensor(base + ".weight_s_rel"), dst)
            s_ch = _place(rf.read_tensor(base + ".weight_s_channel").to(torch.float32), dst)
            cb = _place(
                rf.read_tensor(base + ".weight_codebook").to(torch.float32)
                if (base + ".weight_codebook") in key_set
                else torch.empty(0, dtype=torch.float32),
                dst,
            )
            bias_t = _place(rf.read_tensor(base + ".bias").to(default_dtype), dst) if has_bias else None
            svd_down = _place(rf.read_tensor(base + ".svd_down").to(default_dtype), dst) if has_svd else None
            svd_up = _place(rf.read_tensor(base + ".svd_up").to(default_dtype), dst) if has_svd else None

            mod.qdata = qdata
            mod.s_rel = s_rel
            mod.s_channel = s_ch
            mod.codebook = cb
            if has_bias and bias_t is not None:
                mod.bias = bias_t
            if has_svd and svd_down is not None and svd_up is not None:
                mod.svd_down = svd_down
                mod.svd_up = svd_up
                svd_count += 1
            _set_submodule(model, base, mod)
            for t in (mod.qdata, mod.s_rel, mod.s_channel, mod.codebook):
                _account(base, t)
            if bias_t is not None:
                _account(base, mod.bias)
            if has_svd:
                _account(base, mod.svd_down)
                _account(base, mod.svd_up)

        def _mount_int8(base: str, dst: Optional[torch.device], *, placeholder_only: bool = False) -> None:
            qcfg = {}
            if (base + ".comfy_quant") in key_set:
                raw_q, _, _ = rf.read_raw(base + ".comfy_quant")
                qcfg = _decode_comfy_quant(raw_q)
            cgs = int(qcfg.get("convrot_groupsize", 256)) if bool(qcfg.get("convrot", True)) else 0
            w_shp = rf.index[base + ".weight"]["shape"]
            out_f, in_f = int(w_shp[0]), int(w_shp[1])
            has_bias = (base + ".bias") in key_set
            mod = V2Int8ConvRotLinear(
                in_f,
                out_f,
                convrot_groupsize=cgs,
                has_bias=has_bias,
                out_dtype=default_dtype,
                use_fast_w8a8=bool(use_fast_w8a8_int8),
            )
            if placeholder_only:
                mod.qdata = torch.empty(0, dtype=torch.int8)
                mod.w_scale = torch.empty(0, dtype=torch.float32)
                if has_bias:
                    mod.bias = torch.empty(0, dtype=default_dtype)
                _set_submodule(model, base, mod)
                return

            qdata = _place(rf.read_tensor(base + ".weight"), dst)
            w_sc = _place(rf.read_tensor(base + ".weight_scale").to(torch.float32).reshape(-1), dst)
            bias_t = _place(rf.read_tensor(base + ".bias").to(default_dtype), dst) if has_bias else None
            mod.qdata = qdata
            mod.w_scale = w_sc
            if has_bias and bias_t is not None:
                mod.bias = bias_t
            _set_submodule(model, base, mod)
            _account(base, mod.qdata)
            _account(base, mod.w_scale)
            if bias_t is not None:
                _account(base, mod.bias)

        def _mount_other(nk: str, dst: Optional[torch.device], *, placeholder_only: bool = False) -> None:
            if placeholder_only:
                raw_dt = rf.index[nk]["dtype"]
                dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
                dt = dt_map.get(raw_dt, default_dtype)
                if "adaln_proj" not in nk and dt in (torch.float16, torch.bfloat16):
                    dt = default_dtype
                _assign_leaf_tensor(model, nk, torch.empty(0, dtype=dt))
                return
            t = rf.read_tensor(nk)
            if "adaln_proj" not in nk and t.dtype in (torch.float16, torch.bfloat16):
                t = t.to(default_dtype)
            t = _place(t, dst)
            _assign_leaf_tensor(model, nk, t)
            _account(nk, t)

        lora_attached_count = 0
        lora_total_bytes = 0
        lora_base_scales_map: Dict[str, float] = {}
        lora_rf: Optional[RawSafeTensorsReader] = None
        lora_keys_by_blk: Dict[Optional[int], List[Tuple[str, str]]] = defaultdict(list)
        lora_key_set: set[str] = set()
        if lora_p is not None and st_lora is not None:
            lora_rf = RawSafeTensorsReader(lora_p)
            lora_rf.__enter__()
            all_lk = list(lora_rf.keys())
            lora_key_set = set(all_lk)
            for ak in all_lk:
                if not ak.endswith(".lora_A.weight"):
                    continue
                raw_base = ak[: -len(".lora_A.weight")]
                nk = _normalize_key(raw_base, allow_unprefixed=True) or raw_base
                lora_keys_by_blk[_block_idx_for_h3_key(nk)].append((raw_base, nk))

        def _attach_lora_blk(bi: Optional[int], dst: Optional[torch.device], *, placeholder_only: bool = False) -> None:
            nonlocal lora_attached_count, lora_total_bytes
            if lora_rf is None:
                return
            for raw_base, nk in lora_keys_by_blk.get(bi, ()):
                mod = _get_submodule(model, nk)
                if not isinstance(mod, (V2W4A8Linear, V2Int8ConvRotLinear)):
                    continue
                if placeholder_only:
                    dt_l = torch.float8_e4m3fn if (lora_fp8_compact and hasattr(torch, "float8_e4m3fn")) else mod.out_dtype
                    mod.lora_down = torch.empty(0, dtype=dt_l)
                    mod.lora_up = torch.empty(0, dtype=dt_l)
                    if cached_manifest is not None and isinstance(cached_manifest.get("lora_base_scales"), dict):
                        mod.lora_base_scale = float(cached_manifest["lora_base_scales"].get(nk, 1.0))
                    mod.lora_scale = float(lora_initial_scale)
                    lora_attached_count += 1
                    continue
                ak = raw_base + ".lora_A.weight"
                bk = raw_base + ".lora_B.weight"
                alk = raw_base + ".alpha"
                if bk not in lora_key_set:
                    raise KeyError(f"Missing lora_B for {ak}")
                a_f = lora_rf.read_tensor(ak).float()
                b_f = lora_rf.read_tensor(bk).float()
                rank = int(a_f.shape[0])
                alpha = float(lora_rf.read_tensor(alk).item()) if alk in lora_key_set else float(rank)
                eff_scale = alpha / float(rank)
                if lora_fp8_compact and hasattr(torch, "float8_e4m3fn"):
                    sa = float(a_f.abs().max().clamp(min=1e-8).item()) / 448.0
                    sb = float(b_f.abs().max().clamp(min=1e-8).item()) / 448.0
                    a_t = (a_f / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                    b_t = (b_f / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                    base_sc = eff_scale * sa * sb
                else:
                    a_t = a_f.to(mod.out_dtype).contiguous()
                    b_t = b_f.to(mod.out_dtype).contiguous()
                    base_sc = eff_scale
                if dst is not None:
                    a_t = a_t.to(dst)
                    b_t = b_t.to(dst)
                mod.lora_down = a_t
                mod.lora_up = b_t
                mod.lora_base_scale = float(base_sc)
                mod.lora_scale = float(lora_initial_scale)
                lora_base_scales_map[nk] = float(base_sc)
                nb = int(a_t.numel() * a_t.element_size() + b_t.numel() * b_t.element_size())
                lora_total_bytes += nb
                _account_size(nk, nb)
                lora_attached_count += 1

        try:
            cold_cache_out: Optional[Dict[str, Any]] = None
            if not use_nvme_cache:
                for base in w4a8_bases:
                    _mount_w4a8(base, _target_device_for_h3_key(base, hot_blocks, hot_device))
                for base in int8_bases:
                    _mount_int8(base, _target_device_for_h3_key(base, hot_blocks, hot_device))
                for nk in other_keys:
                    _mount_other(nk, _target_device_for_h3_key(nk, hot_blocks, hot_device))
                if lora_rf is not None:
                    for bi in list(lora_keys_by_blk.keys()):
                        dst_b = hot_device if (bi is None or (hot_blocks is not None and bi in hot_blocks)) else None
                        _attach_lora_blk(bi, dst_b)
            else:
                assert hot_blocks is not None and hot_device is not None and cache_bin_p is not None and cache_meta_p is not None
                # Group keys by block index so HOT blocks load directly to GPU and COLD blocks process ONE AT A TIME!
                w4a8_by_blk: Dict[Optional[int], List[str]] = defaultdict(list)
                int8_by_blk: Dict[Optional[int], List[str]] = defaultdict(list)
                other_by_blk: Dict[Optional[int], List[str]] = defaultdict(list)
                all_blk_ids: set[int] = set()
                for base in w4a8_bases:
                    bi = _block_idx_for_h3_key(base)
                    w4a8_by_blk[bi].append(base)
                    if bi is not None:
                        all_blk_ids.add(bi)
                for base in int8_bases:
                    bi = _block_idx_for_h3_key(base)
                    int8_by_blk[bi].append(base)
                    if bi is not None:
                        all_blk_ids.add(bi)
                for nk in other_keys:
                    bi = _block_idx_for_h3_key(nk)
                    other_by_blk[bi].append(nk)
                    if bi is not None:
                        all_blk_ids.add(bi)

                # 1. Load all non-block and HOT block tensors (+ optional hot LoRA) straight to GPU
                for bi in [None] + sorted(b for b in all_blk_ids if b in hot_blocks):
                    for base in w4a8_by_blk.get(bi, ()):
                        _mount_w4a8(base, hot_device)
                    for base in int8_by_blk.get(bi, ()):
                        _mount_int8(base, hot_device)
                    for nk in other_by_blk.get(bi, ()):
                        _mount_other(nk, hot_device)
                    _attach_lora_blk(bi, hot_device)

                cold_blk_ids = sorted(b for b in all_blk_ids if b not in hot_blocks)
                if not cold_blk_ids:
                    cold_cache_out = None
                elif cache_hit and cached_manifest is not None:
                    # 2A. Fast NVMe Cache HIT: mount cold block shells with empty placeholders (ZERO cold tensor reads!)
                    for bi in cold_blk_ids:
                        for base in w4a8_by_blk.get(bi, ()):
                            _mount_w4a8(base, None, placeholder_only=True)
                        for base in int8_by_blk.get(bi, ()):
                            _mount_int8(base, None, placeholder_only=True)
                        for nk in other_by_blk.get(bi, ()):
                            _mount_other(nk, None, placeholder_only=True)
                        _attach_lora_blk(bi, None, placeholder_only=True)
                        binfo = cached_manifest["blocks"][str(bi)]
                        block_bytes[bi] = int(binfo["raw_bytes"])
                    cold_cache_out = {
                        "enabled": True,
                        "cache_hit": True,
                        "bin_path": str(cache_bin_p),
                        "sector_bytes": int(cached_manifest.get("sector_bytes", _COLD_SECTOR_BYTES)),
                        "file_size": int(cached_manifest["file_size"]),
                        "blocks": cached_manifest["blocks"],
                    }
                else:
                    # 2B. Streaming NVMe Cache MISS: read -> attach optional LoRA -> pack -> write 4KB-aligned -> free ONE BLOCK AT A TIME!
                    cache_bin_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_bin_p = Path(str(cache_bin_p) + ".tmp")
                    blocks_manifest: Dict[str, Any] = {}
                    file_offset = 0
                    t_pack = time.perf_counter()
                    with open(tmp_bin_p, "wb") as fw:
                        for bi in cold_blk_ids:
                            for base in w4a8_by_blk.get(bi, ()):
                                _mount_w4a8(base, None)
                            for base in int8_by_blk.get(bi, ()):
                                _mount_int8(base, None)
                            for nk in other_by_blk.get(bi, ()):
                                _mount_other(nk, None)
                            _attach_lora_blk(bi, None)
                            raw_blob, raw_b, aligned_b, leaf_meta = _pack_h3_block_and_free(model.blocks[bi])
                            fw.write(raw_blob)
                            del raw_blob
                            blocks_manifest[str(bi)] = {
                                "file_offset": int(file_offset),
                                "raw_bytes": int(raw_b),
                                "aligned_bytes": int(aligned_b),
                                "leaves": leaf_meta,
                            }
                            file_offset += aligned_b
                            gc.collect()
                        fw.flush()
                        os.fsync(fw.fileno())
                    os.replace(tmp_bin_p, cache_bin_p)
                    meta_doc = {
                        "signature": expected_sig,
                        "sector_bytes": _COLD_SECTOR_BYTES,
                        "file_size": int(file_offset),
                        "build_elapsed_s": round(time.perf_counter() - t_pack, 2),
                        "blocks": blocks_manifest,
                        "lora_base_scales": lora_base_scales_map,
                    }
                    cache_meta_p.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
                    cold_cache_out = {
                        "enabled": True,
                        "cache_hit": False,
                        "bin_path": str(cache_bin_p),
                        "sector_bytes": _COLD_SECTOR_BYTES,
                        "file_size": int(file_offset),
                        "build_elapsed_s": meta_doc["build_elapsed_s"],
                        "blocks": blocks_manifest,
                    }
        finally:
            if lora_rf is not None:
                lora_rf.__exit__(None, None, None)

        other_count = len(other_keys)

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"H3 dynamic loader left {len(meta_left)} meta tensors: {meta_left[:8]}")

    model.eval().requires_grad_(False)
    gc.collect()
    total_bytes = non_block_bytes + sum(block_bytes.values())
    summary = {
        "checkpoint": str(ckpt_p),
        "dit_int8_fast_w8a8": bool(use_fast_w8a8_int8),
        "dynamic_w4a8_layers": len(w4a8_bases),
        "dynamic_w4a8_with_svd": svd_count,
        "dynamic_int8_layers": len(int8_bases),
        "other_whitelist_tensors": other_count,
        "total_weight_gib": round(total_bytes / (1024 ** 3), 3),
        "non_block_mib": round(non_block_bytes / (1024 ** 2), 2),
        "block_bytes": {int(k): int(v) for k, v in sorted(block_bytes.items())},
        "load_elapsed_s": round(time.perf_counter() - t0, 2),
        "cold_cache": cold_cache_out,
        "lora_inline": {
            "enabled": bool(lora_p is not None and st_lora is not None),
            "lora_file": lora_p.name if (lora_p is not None and st_lora is not None) else None,
            "attached_layers": int(lora_attached_count),
            "fp8_compact": bool(lora_fp8_compact),
            "total_mib": round(lora_total_bytes / (1024 ** 2), 1),
        },
    }
    return model, summary


def adjust_block_bytes_for_lora(
    block_bytes: Dict[int, int],
    non_block_mib: float,
    lora_path: str | Path,
    *,
    fp8_compact: bool = True,
) -> Tuple[Dict[int, int], float]:
    """Add exact LoRA footprint to per-block & non-block bytes BEFORE Hot/Cold VRAM partitioning."""
    out_bb = {int(k): int(v) for k, v in block_bytes.items()}
    extra_non_block = 0
    bytes_per_elem = 1 if fp8_compact else 2
    with RawSafeTensorsReader(Path(lora_path)) as rf:
        for k in rf.keys():
            if not (k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight")):
                continue
            nk = _normalize_key(k, allow_unprefixed=True) or k
            shp = rf.index[k]["shape"]
            numel = 1
            for d in shp:
                numel *= int(d)
            nb = numel * bytes_per_elem
            m = H3_BLOCK_RE.match(nk)
            if m:
                bi = int(m.group(1))
                out_bb[bi] = out_bb.get(bi, 0) + nb
            else:
                extra_non_block += nb
    return out_bb, round(float(non_block_mib) + extra_non_block / (1024 ** 2), 2)


def attach_h3_lora_dynamic(
    model: nn.Module,
    lora_path: str | Path,
    *,
    hot_blocks: Optional[set[int]] = None,
    hot_device: Optional[torch.device] = None,
    fp8_compact: bool = True,
    initial_scale: float = 1.0,
) -> Dict[str, Any]:
    """Stream-attach a ComfyUI MiniMax-H3 LoRA onto V2W4A8Linear/V2Int8ConvRotLinear modules.

    Supports FP8 E4M3 compact storage (~0.91 GiB instead of 1.82 GiB!) with exact scalar folding,
    zero-copy Ping-Pong streaming for cold blocks, and instant runtime `lora_scale` switching (`1.0 -> 0.0`)!
    """
    t0 = time.perf_counter()
    lp = Path(lora_path)
    if not lp.is_file():
        raise FileNotFoundError(f"LoRA file not found: {lp}")

    attached = 0
    total_bytes = 0
    with RawSafeTensorsReader(lp) as rf:
        all_keys = list(rf.keys())
        key_set = set(all_keys)
        a_keys = [k for k in all_keys if k.endswith(".lora_A.weight")]
        for ak in a_keys:
            raw_base = ak[: -len(".lora_A.weight")]
            bk = raw_base + ".lora_B.weight"
            alk = raw_base + ".alpha"
            if bk not in key_set:
                raise KeyError(f"Missing lora_B for {ak}")
            nk = _normalize_key(raw_base, allow_unprefixed=True) or raw_base
            mod = _get_submodule(model, nk)
            if not isinstance(mod, (V2W4A8Linear, V2Int8ConvRotLinear)):
                raise TypeError(f"LoRA target {nk} is {type(mod).__name__}, expected quantized H3 linear")

            a_f = rf.read_tensor(ak).float()
            b_f = rf.read_tensor(bk).float()
            rank = int(a_f.shape[0])
            alpha = float(rf.read_tensor(alk).item()) if alk in key_set else float(rank)
            eff_scale = alpha / float(rank)

            dst = _target_device_for_h3_key(nk, hot_blocks, hot_device)
            if fp8_compact and hasattr(torch, "float8_e4m3fn"):
                sa = float(a_f.abs().max().clamp(min=1e-8).item()) / 448.0
                sb = float(b_f.abs().max().clamp(min=1e-8).item()) / 448.0
                a_t = (a_f / sa).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                b_t = (b_f / sb).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                base_sc = eff_scale * sa * sb
            else:
                a_t = a_f.to(mod.out_dtype).contiguous()
                b_t = b_f.to(mod.out_dtype).contiguous()
                base_sc = eff_scale

            if dst is not None:
                a_t = a_t.to(dst)
                b_t = b_t.to(dst)
            mod.lora_down = a_t
            mod.lora_up = b_t
            mod.lora_base_scale = float(base_sc)
            mod.lora_scale = float(initial_scale)
            total_bytes += int(a_t.numel() * a_t.element_size() + b_t.numel() * b_t.element_size())
            attached += 1

    gc.collect()
    return {
        "lora_file": lp.name,
        "attached_layers": attached,
        "fp8_compact": bool(fp8_compact),
        "total_mib": round(total_bytes / (1024 ** 2), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def set_h3_lora_scale(model: nn.Module, scale: float) -> int:
    """Instantly update runtime LoRA multiplier across all quantized linear layers (0.0 = pure Base!)."""
    s = float(scale)
    n = 0
    for mod in model.modules():
        if isinstance(mod, (V2W4A8Linear, V2Int8ConvRotLinear)) and float(getattr(mod, "lora_base_scale", 0.0)) != 0.0:
            mod.lora_scale = s
            n += 1
    return n
