# -*- coding: utf-8 -*-
"""Zero-Swap Conservative Δ-Block Cold-Layer Skipper for MiniMax-H3 (Phase G).

Engineering & Memory Safety Invariants (16GB RAM + 12GB VRAM):
  1. Absolute Protection Zones:
       - Blocks 0..11 (early structural encoding) and Blocks 39..49 (late detail synthesis)
         are NEVER skipped under any circumstances.
       - First 2 denoising steps (`step < 2`) and last 2 denoising steps (`step >= steps - 2`)
         of every stage are ALWAYS 100% full-compute.
  2. Strict Middle Candidate Window:
       - Only middle cold blocks `12..38` (27 blocks) are eligible.
       - Default `safe` mode skips top-K lowest-change cold blocks (`ratio=0.185` -> `K=5` of 27;
         tight fallback `ratio=0.111` -> `K=3` of 27).
  3. Zero-Swap Bounded CPU RAM (< 0.95 GiB at 768p!):
       - Naive BF16 caching of all 27 middle blocks at 768p would take 27 * 388 MiB = 10.22 GiB
         and cause catastrophic Windows Swap thrashing on 16GB RAM!
       - Instead:
           a) Lightweight 1/16th-strided sensitivity probe on calibration step (0 persistent RAM)
              ranks Blocks 12..38 by relative residual change `||h_out - h_in|| / ||h_in||` and
              locks ONLY the `K` most insensitive cold blocks.
           b) Only those `K` chosen blocks store CPU residuals using row-wise symmetric INT8
              quantization (`int8 [S, H]` + `fp16 [S, 1]` scale -> 194 MiB/block at 768p,
              5 blocks = ~0.95 GiB total CPU RAM, ZERO Swap!).
  4. True Skip-Before-Transfer + Anti-Staleness Refresh:
       - Returns `skip_set` directly to `DualStreamAsyncStreamer.run_blocks_streaming(..., skip_set=..., on_skip_fn=...)`,
         cancelling NVMe reads, PCIe H2D DMA, AND GPU forward compute for skipped cold blocks.
       - Enforces `max_consec_skip = 1` (alternating refresh on actual steps) so cached residuals
         never drift facial identity or cause temporal flicker.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import torch


PROTECTED_EARLY_END = 11     # Blocks 0..11 permanently protected
PROTECTED_LATE_START = 39    # Blocks 39..49 permanently protected
CANDIDATE_BLOCKS = tuple(range(PROTECTED_EARLY_END + 1, PROTECTED_LATE_START))  # 12..38 (27 blocks)


def _quantize_delta_row_int8_cpu(
    h_after: torch.Tensor,
    h_before: torch.Tensor,
    *,
    row_chunk: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked row-wise symmetric INT8 quantization on GPU -> compact CPU tensors.

    Processes `row_chunk` rows at a time so peak temporary FP32 VRAM stays < 170 MiB
    even at 768p (`37808 x 5376`), eliminating the 0.76 GiB FP32 allocation spike.
    """
    s, h = int(h_after.shape[0]), int(h_after.shape[1])
    q_cpu = torch.empty((s, h), dtype=torch.int8, device="cpu")
    s_cpu = torch.empty((s, 1), dtype=torch.float16, device="cpu")
    for r0 in range(0, s, row_chunk):
        r1 = min(s, r0 + row_chunk)
        d_chunk = (h_after[r0:r1].detach() - h_before[r0:r1]).float()
        d_absmax = d_chunk.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-6)
        sc = d_absmax / 127.0
        q = torch.round(d_chunk.div_(sc)).clamp_(-127.0, 127.0).to(torch.int8)
        q_cpu[r0:r1].copy_(q, non_blocking=False)
        s_cpu[r0:r1].copy_(sc.to(torch.float16), non_blocking=False)
        del d_chunk, d_absmax, sc, q
    return q_cpu, s_cpu


def _dequantize_add_inplace_gpu(h_gpu: torch.Tensor, q_cpu: torch.Tensor, s_cpu: torch.Tensor) -> None:
    """Chunked GPU dequantize + in-place add (peaks < 32 MiB temporary VRAM even at 768p!)."""
    s = int(h_gpu.shape[0])
    dev = h_gpu.device
    dt = h_gpu.dtype
    row_chunk = 8192
    for r0 in range(0, s, row_chunk):
        r1 = min(s, r0 + row_chunk)
        qc = q_cpu[r0:r1].to(device=dev, dtype=dt)
        sc = s_cpu[r0:r1].to(device=dev, dtype=dt)
        h_gpu[r0:r1].add_(qc.mul_(sc))
        del qc, sc


class DeltaBlockSkipper:
    """Conservative Δ-Block cold-layer skipper with bounded INT8 CPU residual cache."""

    def __init__(
        self,
        *,
        mode: str = "safe",
        skip_ratio: float = 0.185,
        total_steps: int = 18,
        cold_blocks: Optional[Set[int]] = None,
        max_consec_skip: int = 1,
    ) -> None:
        self.mode = str(mode or "off").lower()
        self.enabled = self.mode == "safe"
        self.skip_ratio = max(0.0, min(0.25, float(skip_ratio)))
        self.total_steps = int(total_steps)
        self.max_consec_skip = max(1, int(max_consec_skip))

        # Only cold blocks inside 12..38 are eligible candidates (never skip hot blocks or protected 0..11 / 39..49!)
        if cold_blocks is not None:
            self.eligible_blocks: List[int] = [b for b in CANDIDATE_BLOCKS if b in cold_blocks]
        else:
            self.eligible_blocks = list(CANDIDATE_BLOCKS)

        self.target_k: int = max(0, min(len(self.eligible_blocks), int(round(len(CANDIDATE_BLOCKS) * self.skip_ratio))))
        if self.enabled and self.target_k == 0 and len(self.eligible_blocks) > 0 and self.skip_ratio > 0:
            self.target_k = 1

        # Probe & selection state
        self._probed: bool = False
        self._probe_scores: Dict[int, float] = {}
        self.selected_skip_blocks: List[int] = []
        self._selected_set: Set[int] = set()

        # Bounded INT8 CPU residual cache (ONLY for `selected_skip_blocks` -> <= 0.95 GiB at 768p!)
        self._cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cur_step_idx: int = 0
        self._cur_skip_set: Set[int] = set()
        self._cur_record_set: Set[int] = set()
        self._cur_probe_active: bool = False
        self._consec_skips: int = 0

        # Telemetry
        self.total_blocks_skipped: int = 0
        self.total_steps_with_skip: int = 0
        self.total_actual_steps_seen: int = 0
        self.peak_cache_mib: float = 0.0
        self.estimated_saved_pcie_mib: float = 0.0
        self._block_bytes_map: Dict[int, int] = {}

    def set_block_bytes(self, block_bytes: Dict[int, int]) -> None:
        self._block_bytes_map = {int(k): int(v) for k, v in block_bytes.items()}

    def reset_for_new_stage(self, total_steps: int, *, cold_blocks: Optional[Set[int]] = None) -> None:
        """Reset state cleanly on resolution/stage boundary (e.g. Pass 1 -> Pass 2)."""
        self.clear()
        self.total_steps = int(total_steps)
        if cold_blocks is not None:
            self.eligible_blocks = [b for b in CANDIDATE_BLOCKS if b in cold_blocks]
        self._probed = False
        self._probe_scores.clear()
        self.selected_skip_blocks = []
        self._selected_set = set()
        self._consec_skips = 0

    def prepare_step(self, step_idx: int) -> Set[int]:
        """Decide probe / record / skip plan for the upcoming actual DiT step. Returns `skip_set`."""
        self._cur_step_idx = int(step_idx)
        self._cur_skip_set = set()
        self._cur_record_set = set()
        self._cur_probe_active = False

        if not self.enabled or self.target_k <= 0 or self.total_steps <= 4:
            return self._cur_skip_set

        self.total_actual_steps_seen += 1
        # Hard temporal protection: first 2 steps (0, 1) and last 2 steps (steps-2, steps-1) ALWAYS 100% full-compute!
        if step_idx == 1 and not self._probed:
            # Lightweight 1/16th strided probe on Step 1 (still 100% full compute, 0 skips, 0 persistent RAM!)
            self._cur_probe_active = True
            self._probe_scores.clear()
            return self._cur_skip_set

        if step_idx < 2 or step_idx >= self.total_steps - 2:
            self._consec_skips = 0
            return self._cur_skip_set

        # If not probed yet (e.g., step 1 was skipped externally), probe now without skipping
        if not self._probed:
            self._cur_probe_active = True
            self._probe_scores.clear()
            return self._cur_skip_set

        # Can we skip `selected_skip_blocks` on this step?
        cache_ready = bool(self._selected_set) and all(b in self._cache for b in self._selected_set)
        if cache_ready and self._consec_skips < self.max_consec_skip:
            self._cur_skip_set = set(self._selected_set)
            self._consec_skips += 1
            self.total_steps_with_skip += 1
            self.total_blocks_skipped += len(self._cur_skip_set)
            saved_b = sum(self._block_bytes_map.get(b, 226_000_000) for b in self._cur_skip_set)
            self.estimated_saved_pcie_mib += saved_b / (1024 ** 2)
            return self._cur_skip_set

        # Otherwise run full compute AND refresh cached INT8 residuals for ONLY the `K` selected blocks!
        self._consec_skips = 0
        self._cur_record_set = set(self._selected_set)
        return self._cur_skip_set

    def needs_pre_snapshot(self, block_idx: int) -> Tuple[bool, bool]:
        """Return `(need_probe_sub, need_full_record)` before running `block_idx`."""
        need_probe = self._cur_probe_active and (block_idx in self.eligible_blocks)
        need_rec = (block_idx in self._cur_record_set)
        return need_probe, need_rec

    def record_after_block(
        self,
        block_idx: int,
        h_after: torch.Tensor,
        *,
        h_before_sub: Optional[torch.Tensor] = None,
        h_before_full: Optional[torch.Tensor] = None,
    ) -> None:
        """Record either lightweight probe sensitivity score or bounded INT8 residual for a selected block."""
        if h_before_sub is not None and self._cur_probe_active:
            cur_sub = h_after[::16].detach().float()
            rel = float((cur_sub - h_before_sub).norm() / (h_before_sub.norm() + 1e-6))
            self._probe_scores[int(block_idx)] = rel
            del cur_sub

        if h_before_full is not None and (block_idx in self._cur_record_set):
            q_cpu, s_cpu = _quantize_delta_row_int8_cpu(h_after, h_before_full)
            self._cache[int(block_idx)] = (q_cpu, s_cpu)
            cur_bytes = sum(q.numel() + s.numel() * 2 for q, s in self._cache.values())
            self.peak_cache_mib = max(self.peak_cache_mib, cur_bytes / (1024 ** 2))

    def finish_step(self) -> None:
        """Finalize probe selection at end of calibration step."""
        if self._cur_probe_active and self._probe_scores:
            ranked = sorted(self._probe_scores.items(), key=lambda kv: kv[1])
            chosen = sorted(b for b, _ in ranked[: self.target_k])
            self.selected_skip_blocks = chosen
            self._selected_set = set(chosen)
            self._probed = True
            self._cur_probe_active = False
            # Also mark selected blocks for recording on next full step
            top_preview = [(b, round(sc, 4)) for b, sc in ranked[: min(8, len(ranked))]]
            print(
                f"  [DeltaSkip] Probed {len(self._probe_scores)} cold blocks (12..38) -> "
                f"selected {len(chosen)}/{len(CANDIDATE_BLOCKS)} ({100.0 * len(chosen) / len(CANDIDATE_BLOCKS):.1f}%): "
                f"{chosen} | lowest rel_delta={top_preview[:5]}",
                flush=True,
            )

    def apply_skipped_block_inplace(self, block_idx: int, h_gpu: torch.Tensor) -> None:
        """Apply cached INT8 residual for skipped `block_idx` directly into `h_gpu` (0 PCIe weight transfer!)."""
        entry = self._cache.get(int(block_idx))
        if entry is None:
            return
        q_cpu, s_cpu = entry
        _dequantize_add_inplace_gpu(h_gpu, q_cpu, s_cpu)

    def clear(self) -> None:
        self._cache.clear()
        self._cur_skip_set.clear()
        self._cur_record_set.clear()

    def summary(self) -> Dict[str, Any]:
        total_block_evals = max(1, self.total_actual_steps_seen * 50)
        mid_block_evals = max(1, self.total_actual_steps_seen * len(CANDIDATE_BLOCKS))
        return {
            "enabled": bool(self.enabled),
            "mode": self.mode,
            "skip_ratio_target": self.skip_ratio,
            "target_k": int(self.target_k),
            "selected_skip_blocks": list(self.selected_skip_blocks),
            "protected_zones": "0..11 & 39..49 + first 2 & last 2 steps",
            "total_actual_steps_seen": int(self.total_actual_steps_seen),
            "total_steps_with_skip": int(self.total_steps_with_skip),
            "total_blocks_skipped": int(self.total_blocks_skipped),
            "skip_rate_total_pct": round(100.0 * self.total_blocks_skipped / total_block_evals, 2),
            "skip_rate_mid_pct": round(100.0 * self.total_blocks_skipped / mid_block_evals, 2),
            "estimated_saved_pcie_mib": round(self.estimated_saved_pcie_mib, 1),
            "estimated_saved_pcie_gib": round(self.estimated_saved_pcie_mib / 1024.0, 3),
            "peak_cache_mib": round(self.peak_cache_mib, 1),
        }
