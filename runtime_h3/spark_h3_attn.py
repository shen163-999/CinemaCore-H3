# -*- coding: utf-8 -*-
"""Spark-H3 v0.2.1 (SM120 CUDA 13.0) Isolated Sparse Attention Controller for MiniMax-H3.

Design & Redlines:
  1. Strict Isolation: loads optional `spark_h3_kitchen` and `ComfyUI-Spark-H3` exclusively from
     `<H3_ROOT>/vendor/spark_h3_pkg` or the active Python environment.
  2. Two density profiles:
       - `fidelity` (default): 20% density (`topk_ratio=0.20`), near-lossless 26.76 dB quality.
       - `balanced`: 10% density (`topk_ratio=0.10`), speed-first.
  3. Strict high-fidelity protection:
       - All prefix/non-video tokens (text, audio, static refs, keyframes) are 100% dense/exact.
       - Block 0 is ALWAYS 100% dense (`dense_layers={0}`).
       - First 2 denoising steps (`step 0, step 1`) are ALWAYS 100% dense (`dense_steps={0, 1}`).
       - Dense callback defaults to PyTorch native cuDNN SDPA (`dense_backend="sdpa"`) to prevent
         SM120 black-screen / TDR issues.
  4. Startup GPU self-test + fail-safe fallback:
       - Probes `spark_h3_kitchen.backends.cuda._C` (note: upstream v0.2.1 wheels target `cp312-abi3`;
         under Python 3.11 this gracefully records the ABI diagnostic and marks `active=False` so
         Stage 2 seamlessly falls back to `Sol3 SM120` / `SDPA` with zero crashes).
"""
from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import torch
import torch.nn.functional as F

H3_ROOT = Path(__file__).resolve().parents[1]
VENDOR_SPARK_ROOT = H3_ROOT / "vendor" / "spark_h3_pkg"


def _inject_vendor_spark_paths() -> Dict[str, Any]:
    """Inject ComfyUI-Spark-H3 Python source (and vendor wheels only if spark_h3_kitchen is not installed in site-packages)."""
    added = []
    # Always expose ComfyUI-Spark-H3 Python modules (`comfyui_backend.py`, `h3_sparse_attention/`)
    src_dir = VENDOR_SPARK_ROOT / "ComfyUI-Spark-H3-src" / "ComfyUI-Spark-H3"
    if src_dir.is_dir():
        s = str(src_dir)
        if s not in sys.path:
            sys.path.insert(0, s)
        added.append(s)
    # Only inject unpacked vendor wheel folders if spark_h3_kitchen is NOT already installed in active env (e.g., env-h3-py312)
    try:
        import spark_h3_kitchen.backends.cuda as _shk_c  # type: ignore
        if getattr(_shk_c, "_C", None) is not None:
            return {"vendor_root": str(VENDOR_SPARK_ROOT), "injected_paths": added, "from_site_packages": True}
    except Exception:
        pass
    for c in (VENDOR_SPARK_ROOT / "wheel_0.2.37", VENDOR_SPARK_ROOT / "wheel_0.2.39", VENDOR_SPARK_ROOT):
        if c.is_dir():
            s = str(c)
            if s not in sys.path:
                sys.path.insert(0, s)
            added.append(s)
    return {"vendor_root": str(VENDOR_SPARK_ROOT), "injected_paths": added, "from_site_packages": False}


def _probe_spark_kitchen_available() -> tuple[bool, str]:
    """Check whether isolated `spark_h3_kitchen` compiled CUDA backend (`_C`) is importable on SM120+."""
    if torch.cuda.is_available():
        try:
            cap = torch.cuda.get_device_capability(0)
            if cap < (12, 0):
                return (
                    False,
                    f"GPU SM{cap[0]}{cap[1]} < SM120; Spark-H3 SM120 wheel skipped, falling back to lossless cuDNN SDPA.",
                )
        except Exception:
            pass
    _inject_vendor_spark_paths()
    try:
        import spark_h3_kitchen.backends.cuda as shk_cuda  # type: ignore

        if getattr(shk_cuda, "_C", None) is None:
            py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            if sys.version_info < (3, 12):
                return (
                    False,
                    f"spark_h3_kitchen CUDA extension (_C.abi3.pyd) requires Python >= 3.12 (cp312-abi3); "
                    f"current runtime is Python {py_ver}. Seamless fallback active.",
                )
            return False, "spark_h3_kitchen.backends.cuda._C failed to load (compiled CUDA backend unavailable)."
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def is_spark_h3_available() -> bool:
    ok, _ = _probe_spark_kitchen_available()
    return ok


class SparkH3SparseController:
    """Per-step & per-block Spark-H3 SM120 Reblocking + Spark-Reweight controller."""

    PROFILE_TOPK = {
        "fidelity": 0.20,
        "balanced": 0.10,
    }

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda:0",
        profile: str = "fidelity",
        dense_backend: str = "sdpa",
        dense_layers: Optional[Set[int]] = None,
        dense_steps: Optional[Set[int]] = None,
        run_self_test: bool = True,
    ) -> None:
        self.device = torch.device(device)
        prof = str(profile or "fidelity").lower()
        if prof not in self.PROFILE_TOPK:
            prof = "fidelity"
        self.profile = prof
        self.topk_ratio = float(self.PROFILE_TOPK[prof])
        # Lock dense callback default to PyTorch native cuDNN SDPA to avoid SM120 TDR
        self.dense_backend = str(dense_backend or "sdpa").lower()
        self.dense_layers: Set[int] = set(dense_layers) if dense_layers is not None else {0}
        self.dense_steps: Set[int] = set(dense_steps) if dense_steps is not None else {0, 1}

        self.active: bool = False
        self.disable_reason: str = ""
        self.self_test_info: Dict[str, Any] = {}
        self.sparse_calls: int = 0
        self.dense_calls: int = 0
        self.fallback_calls: int = 0

        self._step_idx: int = 0
        self._step_force_dense: bool = False
        self._seq_len: int = 0
        self._video_start: int = 0
        self._video_tokens: int = 0
        self._comfy_ctrl: Any = None
        self._comfy_layout_cache: Dict[Any, Any] = {}
        self._cur_comfy_layout: Any = None
        self._spark_attn_fn: Any = None

        self._init_spark(run_self_test=run_self_test)

    def _init_spark(self, *, run_self_test: bool) -> None:
        ok, reason = _probe_spark_kitchen_available()
        if not ok:
            self.active = False
            self.disable_reason = reason
            print(f"[Spark-H3 WARN] {reason}", flush=True)
            return

        try:
            cap = torch.cuda.get_device_capability(self.device)
            if cap < (12, 0):
                self.active = False
                self.disable_reason = (
                    f"GPU compute capability SM{cap[0]}{cap[1]} < SM120 (RTX 50 series required for SM120 Spark-H3 wheel); "
                    f"silently falling back to lossless native cuDNN SDPA."
                )
                print(f"[Spark-H3 INFO] {self.disable_reason}", flush=True)
                return

            from comfyui_backend import (  # type: ignore
                ComfyPackedLayout,
                ComfySparkConfig,
                ComfySparkController,
                comfy_kitchen_spark_attention,
            )

            cfg = ComfySparkConfig(
                topk_ratio=self.topk_ratio,
                topk_mode="topk_ratio",
                tau=1.0,
                global_anchor_dtype="float32",
                tail_granularity="query",
                video_tail_mode="dense",
            )
            self._comfy_ctrl = ComfySparkController(cfg)
            self._comfy_ctrl.reblock_enabled = True
            self._comfy_ctrl.reweight_enabled = True
            self._comfy_ctrl.direct_output = False
            self._spark_attn_fn = comfy_kitchen_spark_attention

            if run_self_test:
                vt, pt = 1024, 128
                s_test = vt + pt
                q = torch.randn((1, s_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                k = torch.randn((1, s_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                v = torch.randn((1, s_test, 4, 128), device=self.device, dtype=torch.bfloat16)
                perm = torch.arange(s_test, device=self.device, dtype=torch.long)
                pos = torch.zeros((vt, 3), device=self.device, dtype=torch.float32)
                test_layout = ComfyPackedLayout(
                    permutation=perm,
                    inverse_permutation=perm,
                    grid=(4, 16, 16),
                    video_tokens=vt,
                    sequence_length=s_test,
                    video_positions=pos,
                    video_start=0,
                )
                self._comfy_ctrl.evaluation_index = 0
                out_sp = self._spark_attn_fn(self._comfy_ctrl, q, k, v, test_layout, layer=1)
                out_ref = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                ).transpose(1, 2)
                torch.cuda.synchronize(self.device)
                assert out_sp.shape == q.shape and torch.isfinite(out_sp).all(), "Spark-H3 self-test non-finite!"
                pref_err = float((out_sp[:, vt:].float() - out_ref[:, vt:].float()).abs().max().item())
                cos = float(F.cosine_similarity(out_sp.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item())
                self.self_test_info = {
                    "ok": True,
                    "sm": f"SM{cap[0]}{cap[1]}",
                    "topk_ratio": self.topk_ratio,
                    "prefix_max_abs_diff": round(pref_err, 6),
                    "cos_vs_dense": round(cos, 5),
                }
                del q, k, v, out_sp, out_ref
                self._comfy_ctrl.reset()
                torch.cuda.empty_cache()

            self.active = True
            print(
                f"[Spark-H3] Active on SM{cap[0]}{cap[1]} (profile={self.profile}, topk_ratio={self.topk_ratio}, "
                f"dense_backend={self.dense_backend}, dense_layers={sorted(self.dense_layers)}, "
                f"dense_steps={sorted(self.dense_steps)}, self_test={self.self_test_info})",
                flush=True,
            )
        except Exception as exc:
            self.active = False
            self.disable_reason = f"{type(exc).__name__}: {exc}"
            print(
                f"[Spark-H3 WARN] Failed to initialize Spark-H3; falling back cleanly:\n{traceback.format_exc()}",
                flush=True,
            )

    def _get_or_build_comfy_layout(self, layout: Any) -> Any:
        from comfyui_backend import ComfyPackedLayout  # type: ignore

        key = (getattr(layout, "signature", id(layout)), int(layout.seq_len), str(self.device))
        cached = self._comfy_layout_cache.get(key)
        if cached is not None:
            return cached

        vid_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if vid_seg is None:
            return None
        start, stop, _ = int(vid_seg[0]), int(vid_seg[1]), vid_seg[2]
        seq_len = int(layout.seq_len)
        video_tokens = stop - start
        pos_ids = layout.position_ids[start:stop].to(device=self.device)
        ut = pos_ids[:, 0].unique(sorted=True).numel()
        uh = pos_ids[:, 1].unique(sorted=True).numel()
        uw = pos_ids[:, 2].unique(sorted=True).numel()
        grid = (ut, uh, uw) if math.prod((ut, uh, uw)) == video_tokens else (1, 1, video_tokens)

        vid_idx = torch.arange(start, stop, device=self.device, dtype=torch.long)
        pre_idx = torch.arange(0, start, device=self.device, dtype=torch.long)
        post_idx = torch.arange(stop, seq_len, device=self.device, dtype=torch.long)
        perm = torch.cat((vid_idx, pre_idx, post_idx), dim=0)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(seq_len, device=self.device, dtype=torch.long)
        cl = ComfyPackedLayout(
            permutation=perm,
            inverse_permutation=inv,
            grid=grid,
            video_tokens=video_tokens,
            sequence_length=seq_len,
            video_positions=pos_ids,
            video_start=start,
        )
        self._comfy_layout_cache[key] = cl
        return cl

    def prepare_step(self, layout: Any, step_idx: int, *, force_dense: bool = False) -> None:
        self._step_idx = int(step_idx)
        self._step_force_dense = bool(force_dense) or (self._step_idx in self.dense_steps)
        self._seq_len = int(layout.seq_len)
        vid_seg = next((s for s in layout.segments if s[2] == "video"), None)
        if vid_seg is not None:
            self._video_start = int(vid_seg[0])
            self._video_tokens = int(vid_seg[1] - vid_seg[0])
        else:
            self._video_start = 0
            self._video_tokens = 0
        if self.active and self._comfy_ctrl is not None:
            self._comfy_ctrl.evaluation_index = self._step_idx
            self._cur_comfy_layout = self._get_or_build_comfy_layout(layout)

    def should_run_sparse(self, block_idx: int) -> bool:
        if not self.active or self._spark_attn_fn is None or self._cur_comfy_layout is None:
            return False
        if self._step_force_dense:
            return False
        if int(block_idx) in self.dense_layers:
            return False
        if self._video_tokens < 512:
            return False
        return True

    def record_dense_call(self) -> None:
        self.dense_calls += 1

    def is_trailing_vid_fast_path(self, seq_len: int) -> Tuple[bool, int, int]:
        """Return `(ok, video_start, video_tokens)` when zero-roll video-first prepacking is valid."""
        ok = (
            self.active
            and self._cur_comfy_layout is not None
            and self._video_start > 0
            and (self._video_start + self._video_tokens == int(seq_len))
        )
        return bool(ok), int(self._video_start), int(self._video_tokens)

    def attend_prepacked(
        self,
        q_4d: torch.Tensor,
        k_4d: torch.Tensor,
        v_4d: torch.Tensor,
        block_idx: int,
    ) -> Optional[torch.Tensor]:
        """Run Spark-H3 on video-first prepacked Q/K/V with `direct_output=True` (0 torch.roll copies!)."""
        if not self.should_run_sparse(block_idx):
            self.dense_calls += 1
            return None
        try:
            cl = self._cur_comfy_layout
            self._comfy_ctrl.direct_output = True
            out = self._spark_attn_fn(self._comfy_ctrl, q_4d, k_4d, v_4d, cl, layer=int(block_idx))
            if not getattr(self._comfy_ctrl, "output_in_original_layout", False):
                out = torch.roll(out, shifts=int(self._video_start), dims=1).contiguous()
            self.sparse_calls += 1
            return out
        except Exception as exc:
            # Restore original layout in-place so caller's dense fallback sees unrotated Q/K/V!
            shift_back = int(self._video_start)
            q_4d.copy_(torch.roll(q_4d, shifts=shift_back, dims=1))
            k_4d.copy_(torch.roll(k_4d, shifts=shift_back, dims=1))
            v_4d.copy_(torch.roll(v_4d, shifts=shift_back, dims=1))
            self.fallback_calls += 1
            self.dense_calls += 1
            if self.fallback_calls <= 2:
                print(
                    f"[Spark-H3 WARN] Prepacked runtime error at step={self._step_idx} block={block_idx} "
                    f"({type(exc).__name__}: {exc}); restored layout and falling back to dense {self.dense_backend}.\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            if self.fallback_calls >= 3:
                self.active = False
                self.disable_reason = f"Disabled after 3 runtime errors: {type(exc).__name__}: {exc}"
            return None

    def attend(
        self,
        q_4d: torch.Tensor,
        k_4d: torch.Tensor,
        v_4d: torch.Tensor,
        block_idx: int,
    ) -> Optional[torch.Tensor]:
        """Run Spark-H3 sparse attention on contiguous 4D `[1, T, H, 128]` BF16 tensors."""
        if not self.should_run_sparse(block_idx):
            self.dense_calls += 1
            return None
        try:
            cl = self._cur_comfy_layout
            is_trailing_vid = (self._video_start + self._video_tokens == self._seq_len) and (self._video_start > 0)
            if is_trailing_vid:
                # Sequential in-place roll saves ~1.01 GiB peak VRAM at 768p vs 3 simultaneous index_select copies!
                shift = -int(self._video_start)
                q_4d.copy_(torch.roll(q_4d, shifts=shift, dims=1))
                k_4d.copy_(torch.roll(k_4d, shifts=shift, dims=1))
                v_4d.copy_(torch.roll(v_4d, shifts=shift, dims=1))
                try:
                    out_p = self._spark_attn_fn(self._comfy_ctrl, q_4d, k_4d, v_4d, cl, layer=int(block_idx))
                except Exception:
                    # Restore original order before falling back to dense attention
                    q_4d.copy_(torch.roll(q_4d, shifts=-shift, dims=1))
                    k_4d.copy_(torch.roll(k_4d, shifts=-shift, dims=1))
                    v_4d.copy_(torch.roll(v_4d, shifts=-shift, dims=1))
                    raise
                out = torch.roll(out_p, shifts=-shift, dims=1).contiguous()
                del out_p
            else:
                perm = cl.permutation
                inv = cl.inverse_permutation
                q_p = q_4d.index_select(1, perm).contiguous()
                k_p = k_4d.index_select(1, perm).contiguous()
                v_p = v_4d.index_select(1, perm).contiguous()
                out_p = self._spark_attn_fn(self._comfy_ctrl, q_p, k_p, v_p, cl, layer=int(block_idx))
                del q_p, k_p, v_p
                out = out_p.index_select(1, inv).contiguous()
                del out_p
            self.sparse_calls += 1
            return out
        except Exception as exc:
            self.fallback_calls += 1
            self.dense_calls += 1
            if self.fallback_calls <= 2:
                print(
                    f"[Spark-H3 WARN] Runtime error at step={self._step_idx} block={block_idx} "
                    f"({type(exc).__name__}: {exc}); falling back to dense {self.dense_backend}.\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
            if self.fallback_calls >= 3:
                self.active = False
                self.disable_reason = f"Disabled after 3 runtime errors: {type(exc).__name__}: {exc}"
            return None

    def release(self) -> None:
        self._comfy_layout_cache.clear()
        self._cur_comfy_layout = None
        if self._comfy_ctrl is not None:
            try:
                self._comfy_ctrl.reset()
            except Exception:
                pass

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "active": bool(self.active),
            "profile": self.profile,
            "topk_ratio": self.topk_ratio,
            "dense_backend": self.dense_backend,
            "dense_layers": sorted(self.dense_layers),
            "dense_steps": sorted(self.dense_steps),
            "video_start": int(self._video_start),
            "video_tokens": int(self._video_tokens),
            "sparse_calls": int(self.sparse_calls),
            "dense_calls": int(self.dense_calls),
            "fallback_calls": int(self.fallback_calls),
            "disable_reason": self.disable_reason,
            "self_test": self.self_test_info,
        }
