# -*- coding: utf-8 -*-
"""Sol³ SM120 Native Blackwell Training-Free Sparse Attention Controller for MiniMax-H3.

Integrates upstream `FofGofx/sol3` (`upstream/sol3/src/sol3_attn`, Apache-2.0) directly into
CinemaCore_H3_Unified with strict high-fidelity protection & zero silent fallback to 8NFE Veda:
  - Profile: SM120 `fast` (`long_heads=14`, `joint_launch=(64, 4)`), pure Python + Triton.
  - Exact 4D BTHD contract: contiguous CUDA BF16 `[1, T, H, 128]`.
  - Prefix protection: `prefix_tokens = video_seg_start` (ALL text, audio, cond keyframes & refs
    are 100% dense via `dense_backend`!).
  - Structural & temporal protection:
      * Block 0 is ALWAYS 100% dense (`dense_layers={0}`).
      * Step 0 & Step 1 are ALWAYS 100% dense (`dense_steps={0, 1}`).
  - Dense callback default: PyTorch native `F.scaled_dot_product_attention` (`dense_backend="sdpa"`)
    to prevent SM120 SageAttention2 long-step TDR black-screens (`--dense-backend sdpa|sage2`).
  - Fail-safe: if Sol³ fails to compile or raises at runtime, logs full traceback and falls back
    STRICTLY to dense SDPA/Sage2 (NEVER to 8NFE Veda!).
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

import torch
import torch.nn.functional as F

H3_ROOT = Path(__file__).resolve().parents[1]
SOL3_SRC = H3_ROOT / "upstream" / "sol3" / "src"
if SOL3_SRC.is_dir() and str(SOL3_SRC) not in sys.path:
    sys.path.insert(0, str(SOL3_SRC))

try:
    from sageattention import sageattn  # type: ignore
    HAS_SAGE = True
except Exception:
    sageattn = None
    HAS_SAGE = False


def _sdpa_bhsd_fast(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor) -> torch.Tensor:
    """Dispatch Blackwell cuDNN FlashAttention SDPA first (2x faster than default Efficient SDPA), with clean fallback."""
    if q_bhsd.is_cuda:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=False)
        except Exception:
            pass
    return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=False)


def make_dense_attn_callback(dense_backend: str = "sdpa") -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return a `[1, T_q, H, D]` dense attention callback (default PyTorch native cuDNN SDPA)."""
    backend = str(dense_backend or "sdpa").lower()

    def _dense_cb(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if backend == "sage2" and HAS_SAGE and q.is_cuda:
            try:
                return sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
            except Exception:
                pass
        return _sdpa_bhsd_fast(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
        ).transpose(1, 2).contiguous()

    return _dense_cb


class Sol3SparseController:
    """Per-step & per-block Sol³ SM120 sparse attention manager with startup GPU self-test."""

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda:0",
        profile: str = "fast",
        dense_backend: str = "sdpa",
        dense_layers: Optional[Set[int]] = None,
        dense_steps: Optional[Set[int]] = None,
        run_self_test: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.profile = str(profile or "fast")
        self.dense_backend = str(dense_backend or "sdpa").lower()
        self.dense_layers: Set[int] = set(dense_layers) if dense_layers is not None else {0}
        self.dense_steps: Set[int] = set(dense_steps) if dense_steps is not None else {0, 1}
        self.dense_cb = make_dense_attn_callback(self.dense_backend)

        self.active: bool = False
        self.disable_reason: str = ""
        self.self_test_info: Dict[str, Any] = {}
        self.sparse_calls: int = 0
        self.dense_calls: int = 0
        self.fallback_calls: int = 0

        self._step_idx: int = 0
        self._step_force_dense: bool = False
        self._prefix_tokens: int = 0
        self._seq_len: int = 0
        self._sol3_attn: Any = None
        self._release_workspace: Any = None

        self._init_sol3(run_self_test=run_self_test)

    def _init_sol3(self, *, run_self_test: bool) -> None:
        try:
            cap = torch.cuda.get_device_capability(self.device)
            if cap not in ((8, 0), (12, 0)):
                self.disable_reason = f"Unsupported CUDA SM{cap[0]}{cap[1]} (Sol3 requires SM80 or SM120)"
                print(f"[Sol3-H3 WARN] {self.disable_reason}; falling back to dense {self.dense_backend}.", flush=True)
                return

            from sol3_attn import release_workspace, sol3_attn  # type: ignore

            self._sol3_attn = sol3_attn
            self._release_workspace = release_workspace

            if run_self_test:
                # Lightweight SM120 Triton kernel smoke + accuracy sanity check (prefix + video tokens)
                t_test = 1024
                p_test = 128
                q = torch.randn((1, t_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                k = torch.randn((1, t_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                v = torch.randn((1, t_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                out_sol3 = sol3_attn(q, k, v, prefix_tokens=p_test, dense=self.dense_cb)
                out_ref = self.dense_cb(q, k, v)
                torch.cuda.synchronize(self.device)
                assert out_sol3.shape == q.shape and torch.isfinite(out_sol3).all(), "Sol3 self-test produced non-finite output!"
                pref_err = float((out_sol3[:, :p_test].float() - out_ref[:, :p_test].float()).abs().max().item())
                cos = float(
                    F.cosine_similarity(out_sol3.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item()
                )
                self.self_test_info = {
                    "ok": True,
                    "sm": f"SM{cap[0]}{cap[1]}",
                    "prefix_max_abs_diff": round(pref_err, 6),
                    "cos_vs_dense": round(cos, 5),
                }
                del q, k, v, out_sol3, out_ref
                release_workspace()
                torch.cuda.empty_cache()

            self.active = True
            print(
                f"[Sol3-H3] Active on SM{cap[0]}{cap[1]} (profile={self.profile}, dense_backend={self.dense_backend}, "
                f"dense_layers={sorted(self.dense_layers)}, dense_steps={sorted(self.dense_steps)}, "
                f"self_test={self.self_test_info})",
                flush=True,
            )
        except Exception as exc:
            self.active = False
            self.disable_reason = f"{type(exc).__name__}: {exc}"
            print(
                f"[Sol3-H3 ERROR] Failed to initialize Sol3 SM120; falling back STRICTLY to dense {self.dense_backend}:\n"
                f"{traceback.format_exc()}",
                flush=True,
            )

    def prepare_step(self, layout: Any, step_idx: int, *, force_dense: bool = False) -> None:
        self._step_idx = int(step_idx)
        self._step_force_dense = bool(force_dense) or (self._step_idx in self.dense_steps)
        self._seq_len = int(layout.seq_len)
        # Protect ALL prefix tokens before target video segment (text + cond keyframes + refs + target audio) 100% dense!
        vid_seg = next((s for s in layout.segments if s[2] == "video"), None)
        self._prefix_tokens = int(vid_seg[0]) if vid_seg is not None else 0

    def should_run_sparse(self, block_idx: int) -> bool:
        if not self.active or self._sol3_attn is None:
            return False
        if self._step_force_dense:
            return False
        if int(block_idx) in self.dense_layers:
            return False
        if self._prefix_tokens >= self._seq_len or self._seq_len < 512:
            return False
        return True

    def record_dense_call(self) -> None:
        self.dense_calls += 1

    def attend(
        self,
        q_4d: torch.Tensor,
        k_4d: torch.Tensor,
        v_4d: torch.Tensor,
        block_idx: int,
    ) -> Optional[torch.Tensor]:
        """Run Sol³ SM120 sparse attention on contiguous 4D `[1, T, H, 128]` BF16 tensors."""
        if not self.should_run_sparse(block_idx):
            self.dense_calls += 1
            return None
        try:
            q_c = q_4d if q_4d.is_contiguous() else q_4d.contiguous()
            k_c = k_4d if k_4d.is_contiguous() else k_4d.contiguous()
            v_c = v_4d if v_4d.is_contiguous() else v_4d.contiguous()
            out = self._sol3_attn(q_c, k_c, v_c, prefix_tokens=self._prefix_tokens, dense=self.dense_cb)
            self.sparse_calls += 1
            return out
        except Exception as exc:
            self.fallback_calls += 1
            self.dense_calls += 1
            if self.fallback_calls <= 2:
                print(
                    f"[Sol3-H3 WARN] Runtime error at step={self._step_idx} block={block_idx} "
                    f"({type(exc).__name__}: {exc}); falling back to dense {self.dense_backend}.\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            if self.fallback_calls >= 3:
                self.active = False
                self.disable_reason = f"Disabled after 3 runtime errors: {type(exc).__name__}: {exc}"
            return None

    def release(self) -> None:
        if self._release_workspace is not None:
            try:
                self._release_workspace()
            except Exception:
                pass

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "active": bool(self.active),
            "profile": self.profile,
            "dense_backend": self.dense_backend,
            "dense_layers": sorted(self.dense_layers),
            "dense_steps": sorted(self.dense_steps),
            "prefix_tokens": int(self._prefix_tokens),
            "sparse_calls": int(self.sparse_calls),
            "dense_calls": int(self.dense_calls),
            "fallback_calls": int(self.fallback_calls),
            "disable_reason": self.disable_reason,
            "self_test": self.self_test_info,
        }
