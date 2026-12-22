# -*- coding: utf-8 -*-
"""Zero-ComfyUI Standalone Veda Sparse Attention Adapter for MiniMax-H3 (runtime_h3/veda_sparse_h3.py).

Wraps `upstream/Veda-on-ComfyUI/veda_comfy/{core,backends,kernels}` directly (MIT licensed,
zero ComfyUI imports!) for native Windows + SM120 Triton INT8 block-sparse attention:
  - Auto-selects T2VA vs R2VA predictor (`models/veda/`) based on whether refs/multishot are active.
  - Runs Veda's built-in GPU kernel self-test at startup (NEVER silently fails!).
  - Supports `--attn-mode veda|sage2`; when disabled, dense SageAttention2 runs bit-identically.
  - Automatically falls back with an explicit logged warning if a sequence layout is unsupported.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Set

import torch

H3_ROOT = Path(__file__).resolve().parents[1]
VEDA_REPO = H3_ROOT / "upstream" / "Veda-on-ComfyUI"
VEDA_MODEL_DIR = H3_ROOT / "models" / "veda"

T2VA_PRED_FILE = "minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"
R2VA_PRED_FILE = "minimax_h3_r2va_veda_preview_fp8.safetensors"


def _ensure_veda_on_path() -> None:
    if not (VEDA_REPO / "veda_comfy").is_dir():
        raise FileNotFoundError(f"Veda-on-ComfyUI repo not found at {VEDA_REPO}")
    s = str(VEDA_REPO)
    if s not in sys.path:
        sys.path.insert(0, s)


def resolve_predictor_path(has_refs: bool = False, explicit_path: str = "") -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit Veda predictor not found: {p}")
        return p
    # Prefer R2VA predictor when DopeRef reference images/audio are active; else T2VA predictor
    candidates = [R2VA_PRED_FILE, T2VA_PRED_FILE] if has_refs else [T2VA_PRED_FILE, R2VA_PRED_FILE]
    for fname in candidates:
        p = VEDA_MODEL_DIR / fname
        if p.is_file() and p.stat().st_size > 10 * 1024 * 1024:
            return p
    # Fallback: pick any safetensors inside models/veda/
    found = sorted(VEDA_MODEL_DIR.glob("*.safetensors")) if VEDA_MODEL_DIR.is_dir() else []
    if found:
        return found[0]
    raise FileNotFoundError(f"No Veda predictor safetensors found in {VEDA_MODEL_DIR}")


class VedaSparseController:
    """Manages Veda predictor bundle, Triton-INT8 backend self-test, and per-step tile plans."""

    def __init__(
        self,
        predictor_path: Path,
        device: torch.device,
        *,
        dense_layers: Optional[Set[int]] = None,
        dense_steps: Optional[Set[int]] = None,
        sparsity_override: str = "trained",
        ref_sparsity_override: str = "0%",
    ) -> None:
        _ensure_veda_on_path()
        from veda_comfy import backends as veda_backends
        from veda_comfy import settings as veda_settings
        from veda_comfy.core import bundle as veda_bundle
        from veda_comfy.core import engine as veda_engine

        self._veda_settings = veda_settings
        self.predictor_path = Path(predictor_path)
        self.device = device
        # Keep block 0 (initial feature alignment) dense by default for ultra-clean martial-arts/medical edges
        self.dense_layers: Set[int] = set(dense_layers) if dense_layers is not None else {0}
        self.dense_steps: Set[int] = set(dense_steps) if dense_steps is not None else {0}
        self.fallback_reasons: list[str] = []
        self.sparse_calls = 0
        self.dense_calls = 0

        print(f"[VedaSparse] Loading predictor: {self.predictor_path.name} ...", flush=True)
        self.bundle = veda_bundle.load_bundle(str(self.predictor_path))
        print(f"[VedaSparse] Bundle: {self.bundle.describe()}", flush=True)

        print(f"[VedaSparse] Resolving & self-testing Triton INT8 kernel on {device} ...", flush=True)
        res = veda_backends.resolve(device, notify=lambda msg: print(f"  [VedaKernel] {msg}", flush=True))
        if res.backend is None:
            raise RuntimeError(
                f"Veda Triton-INT8 backend failed GPU self-test ({res.report()}). "
                f"Hints: {res.hints}"
            )
        self.backend = res.backend
        print(f"[VedaSparse] Backend ACTIVE: {self.backend.display} ({res.report()})", flush=True)

        gen_budget = veda_settings.parse_sparsity(sparsity_override, "generated", trained=self.bundle.generated)
        # Keep reference images/keyframes at 0% sparsity (100% dense attention!) for rock-solid DopeRef identity!
        ref_budget = veda_settings.parse_sparsity(ref_sparsity_override, "reference", trained=self.bundle.reference)
        self._default_gen_budget = gen_budget
        self.engine = veda_engine.VedaEngine(
            self.bundle,
            generated=gen_budget,
            reference=ref_budget,
            backend=self.backend,
            device=device,
        )
        self._cur_spec = None
        self._cur_plan = None
        self._cur_plan_desc = ""
        self._cur_step_idx = 0

    def prepare_step(self, layout: Any, step_idx: int, *, sparsity_override: Optional[str] = None, force_dense: bool = False) -> bool:
        """Bind PackedLayout to Veda tile plan for this denoising step. Supports per-step budget relaxation."""
        self._cur_step_idx = int(step_idx)
        if force_dense or self._cur_step_idx in self.dense_steps:
            self._cur_spec = None
            self._cur_plan = None
            return False
        if sparsity_override is not None:
            self.engine.generated = self._veda_settings.parse_sparsity(
                sparsity_override, "generated", trained=self.bundle.generated
            )
        else:
            self.engine.generated = self._default_gen_budget
        try:
            spec = self.engine.layout_spec(layout)
            choice = self.engine.plan_for(spec)
            self._cur_spec = spec
            self._cur_plan = choice.plan
            desc = f"grid={spec.target.grid}, plan={choice.plan.name}, exact={choice.exact}"
            if desc != self._cur_plan_desc:
                self._cur_plan_desc = desc
                print(f"[VedaSparse] Active plan: {desc}", flush=True)
            return True
        except Exception as exc:
            msg = f"step {step_idx} layout fallback to SageAttention2: {type(exc).__name__}: {exc}"
            if msg not in self.fallback_reasons:
                self.fallback_reasons.append(msg)
                print(f"[VedaSparse WARN] {msg}", flush=True)
            self._cur_spec = None
            self._cur_plan = None
            return False

    def should_run_sparse(self, block_idx: int) -> bool:
        if self._cur_spec is None or self._cur_plan is None:
            return False
        if block_idx in self.dense_layers:
            return False
        if block_idx >= self.bundle.num_layers:
            return False
        return True

    @torch.no_grad()
    def attend(self, q_nhd: torch.Tensor, k_nhd: torch.Tensor, v_nhd: torch.Tensor, block_idx: int) -> Optional[torch.Tensor]:
        """Run Veda sparse attention on `[S, H, D]` Q/K/V. Returns `[S, H, D]` or None to trigger explicit dense fallback."""
        if not self.should_run_sparse(block_idx):
            self.dense_calls += 1
            return None
        try:
            out = self.engine.attention(
                q_nhd,
                k_nhd,
                v_nhd,
                layer=int(block_idx),
                spec=self._cur_spec,
                plan=self._cur_plan,
                head_chunks=4,
            )
            self.sparse_calls += 1
            return out
        except Exception as exc:
            msg = f"block {block_idx} runtime fallback to SageAttention2: {type(exc).__name__}: {exc}"
            if len(self.fallback_reasons) < 10 and msg not in self.fallback_reasons:
                self.fallback_reasons.append(msg)
                print(f"[VedaSparse WARN] {msg}", flush=True)
            self.dense_calls += 1
            return None

    def summary(self) -> Dict[str, Any]:
        kept = self.engine.stats.kept_fraction()
        comp = self.engine.stats.compute_fraction()
        return {
            "predictor": self.predictor_path.name,
            "backend": self.backend.name,
            "plan": self._cur_plan_desc,
            "sparse_calls": self.sparse_calls,
            "dense_calls": self.dense_calls,
            "video_kept_fraction": round(kept, 4) if kept is not None else None,
            "effective_compute_fraction": round(comp, 4) if comp is not None else None,
            "fallback_warnings": self.fallback_reasons,
        }
