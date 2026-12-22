# -*- coding: utf-8 -*-
"""Zero-ComfyUI Standalone ClipProj v3.1 Loader & Projector for MiniMax-H3 (runtime_h3/clipproj_loader.py).

Implements the exact NicoLab28/ComfyUI-ClipProj v3.1 mathematics with ZERO silent key drops:
  xn = (h.float() - mean_in) / std_in
  yn = (xn @ W if W present) + (mlp(xn.to(mlp_dtype)).float() if mlp present)
  cond = yn * std_out + mean_out
  if sink_out present: cond[:, 0] = sink_out
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file


_META_CAST = {
    "tap": int,
    "d_in": int,
    "d_out": int,
    "n_train_prompts": int,
    "n_train_tokens": int,
    "lambda": float,
    "cos_test": float,
    "r2_test": float,
    "cos_prompt_reference": float,
}


class ClipProjProjector(nn.Module):
    """Exact Linear / MLP / Hybrid ClipProj module with strict zero-silent-drop auditing."""

    def __init__(self, safetensors_path: str | Path, device: str | torch.device = "cuda") -> None:
        super().__init__()
        self.path = Path(safetensors_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"ClipProj file not found: {self.path}")

        raw_tensors = load_file(str(self.path), device="cpu")
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}

        self.meta: Dict[str, Any] = {}
        for k, v in raw_meta.items():
            fn = _META_CAST.get(k)
            try:
                self.meta[k] = fn(v) if fn else v
            except Exception:
                self.meta[k] = v

        self.tap: int = int(self.meta.get("tap", 24))
        for req in ("mean_in", "std_in", "mean_out", "std_out"):
            if req not in raw_tensors:
                raise KeyError(f"Required ClipProj tensor '{req}' missing from {self.path.name}")

        consumed = {"mean_in", "std_in", "mean_out", "std_out"}
        dev = torch.device(device)
        self.register_buffer("mean_in", raw_tensors["mean_in"].float().to(dev), persistent=False)
        self.register_buffer("std_in", raw_tensors["std_in"].float().to(dev), persistent=False)
        self.register_buffer("mean_out", raw_tensors["mean_out"].float().to(dev), persistent=False)
        self.register_buffer("std_out", raw_tensors["std_out"].float().to(dev), persistent=False)

        self.d_in = int(self.mean_in.shape[0])
        self.d_out = int(self.mean_out.shape[0])

        if "W" in raw_tensors:
            self.register_buffer("W", raw_tensors["W"].float().to(dev), persistent=False)
            consumed.add("W")
            self.has_linear = True
        else:
            self.W = None
            self.has_linear = False

        if "sink_out" in raw_tensors:
            self.register_buffer("sink_out", raw_tensors["sink_out"].float().to(dev), persistent=False)
            consumed.add("sink_out")
            self.has_sink_out = True
        else:
            self.sink_out = None
            self.has_sink_out = False

        # Rebuild MLP residual/direct network keeping stored dtype (e.g. FP16) for VRAM savings
        mlp_indices = sorted({int(k.split(".")[1]) for k in raw_tensors if k.startswith("mlp.")})
        if mlp_indices:
            mlp_dtype = raw_tensors[f"mlp.{mlp_indices[0]}.weight"].dtype
            layers: List[nn.Module] = []
            for pos, idx in enumerate(mlp_indices):
                wk = f"mlp.{idx}.weight"
                bk = f"mlp.{idx}.bias"
                w = raw_tensors[wk]
                has_b = bk in raw_tensors
                lin = nn.Linear(w.shape[1], w.shape[0], bias=has_b)
                lin.weight.data = w.to(device=dev, dtype=mlp_dtype)
                consumed.add(wk)
                if has_b:
                    lin.bias.data = raw_tensors[bk].to(device=dev, dtype=mlp_dtype)
                    consumed.add(bk)
                layers.append(lin)
                if pos < len(mlp_indices) - 1:
                    layers.append(nn.GELU())
            self.mlp: Optional[nn.Sequential] = nn.Sequential(*layers).to(device=dev, dtype=mlp_dtype).eval()
            for p in self.mlp.parameters():
                p.requires_grad_(False)
            self.has_mlp = True
            self.mlp_dtype = str(mlp_dtype)
        else:
            self.mlp = None
            self.has_mlp = False
            self.mlp_dtype = "none"

        if not self.has_linear and not self.has_mlp:
            raise ValueError(f"ClipProj file {self.path.name} has neither linear W nor mlp.* weights!")

        # Strict zero-silent-drop audit!
        unconsumed = sorted(set(raw_tensors.keys()) - consumed)
        if unconsumed:
            raise RuntimeError(f"STRICT AUDIT FAIL: Unconsumed keys in {self.path.name}: {unconsumed}")

        self.loaded_keys = sorted(consumed)
        self.mode = "hybrid" if (self.has_linear and self.has_mlp) else ("mlp" if self.has_mlp else "linear")

    def audit_info(self) -> Dict[str, Any]:
        return {
            "file": self.path.name,
            "mode": self.mode,
            "tap_layer": self.tap,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "has_linear": self.has_linear,
            "has_mlp": self.has_mlp,
            "mlp_dtype": self.mlp_dtype,
            "has_sink_out": self.has_sink_out,
            "loaded_keys_count": len(self.loaded_keys),
            "silent_dropped_keys": 0,
            "meta": self.meta,
        }

    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Project Qwen3-VL-8B tap hidden states [B, S, 4096] -> MiniMax-H3 [B, S, 5120] float32."""
        if h.shape[-1] != self.d_in:
            raise ValueError(f"Hidden dim mismatch: got {h.shape[-1]}, expected {self.d_in}")
        dev = self.mean_in.device
        hf = h.to(device=dev, dtype=torch.float32)
        xn = (hf - self.mean_in) / self.std_in

        yn: Optional[torch.Tensor] = None
        if self.W is not None:
            yn = torch.matmul(xn, self.W)
        if self.mlp is not None:
            td = next(self.mlp.parameters()).dtype
            out_m = self.mlp(xn.to(td)).float()
            yn = out_m if yn is None else (yn + out_m)
        assert yn is not None

        cond = yn * self.std_out + self.mean_out
        if self.sink_out is not None and cond.shape[1] > 0:
            cond[:, 0] = self.sink_out
        return cond
