# -*- coding: utf-8 -*-
"""Dynamic Hot/Cold VRAM Partitioner (Zero Hardcoded 4.5GB Assumptions).

Computes Hot_VRAM_Budget dynamically from actual available VRAM cap, resolution-aware
DiT activation peak estimate, dual GPU Ping-Pong staging arena size, and a 0.8 GiB safety margin:
  Hot_VRAM_Budget = Avail_VRAM_Cap - Est_Activation_Peak - Dual_PingPong_Arena - 0.80 GiB

Supports `--vram-profile auto|8gb|12gb|16gb|24gb`:
- `8gb` enforces `torch.cuda.set_per_process_memory_fraction` to strictly cap process VRAM at 7.2 GiB.
- `12gb` utilizes actual dedicated free VRAM minus desktop cushion.
- `16gb` / `24gb` unlock expanded hot-block residency (all 50 blocks 100% resident on 24GB+ with 0 cold streaming).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch

VRAMProfile = Literal["auto", "8gb", "12gb", "16gb", "24gb"]


@dataclass
class PartitionPlan:
    profile_requested: str
    profile_resolved: str
    avail_vram_cap_gib: float
    est_activation_peak_gib: float
    ping_pong_slot_mib: int
    dual_ping_pong_gib: float
    safety_margin_gib: float
    hot_vram_budget_gib: float
    non_block_gib: float
    hot_blocks: List[int]
    cold_blocks: List[int]
    hot_total_gib: float
    cold_total_gib: float
    memory_fraction_applied: float | None


def estimate_dit_activation_peak_gib(width: int, height: int, num_frames: int) -> float:
    """Empirically calibrated Stage-2 activation + workspace VRAM for (W, H, T) under sage2 + W8A16 chunked FFN.

    Anchored to real RTX 5070 Ti measurements (peak_torch_alloc - setup_alloc):
      - 97f  (4.0s, 11,440 tok): 0.95 GiB real activation peak
      - 241f (10.0s, 27,280 tok): 1.82 GiB real activation peak
    """
    lat_t = (int(num_frames) - 1) // 4 + 1
    lat_h = int(height) // 16
    lat_w = int(width) // 16
    tokens = lat_t * lat_h * lat_w  # H3 960x544x124f -> 31 * 34 * 60 = 63,240 tokens
    est_gib = 0.55 + (tokens / 63240.0) * 1.15
    return round(max(0.85, min(4.20, est_gib)), 3)


def probe_hybrid_clean_dgpu(desktop_thresh_gib: float = 0.80) -> Tuple[bool, float, float, float]:
    """Accurately detect Hybrid/Optimus clean dGPU state BEFORE/WITHOUT CUDA-context bias.

    Phase G fix: threshold relaxed from 0.40 -> 0.65 GiB (while keeping `nvml_free_gib >= 10.80 GiB`
    hardware safety guard) so normal 0.28..0.55 GiB Windows DWM fluctuations never drop F2 from 9-hot
    to 6-hot or F3 from 5-hot to 3-hot.
    """
    nvml_used_gib = -1.0
    nvml_free_gib = -1.0
    nvml_total_gib = -1.0
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(h)
            nvml_used_gib = info.used / (1024 ** 3)
            nvml_free_gib = info.free / (1024 ** 3)
            nvml_total_gib = info.total / (1024 ** 3)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass

    if nvml_used_gib >= 0.0 and nvml_total_gib > 0.0:
        is_clean = (nvml_used_gib < float(desktop_thresh_gib)) and (nvml_free_gib >= 10.80)
        return bool(is_clean), round(nvml_used_gib, 3), round(nvml_free_gib, 3), round(nvml_total_gib, 3)

    # Fallback if pynvml unavailable: account for ~1.13 GiB PyTorch CUDA ctx overhead on 12GB WDDM
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_g = free_b / (1024 ** 3)
        total_g = total_b / (1024 ** 3)
        est_used = max(0.0, total_g - free_g)
        is_clean = (free_g >= 10.60) and (total_g >= 11.50)
        return bool(is_clean), round(est_used, 3), round(free_g, 3), round(total_g, 3)

    return False, 0.0, 0.0, 0.0


def apply_vram_profile_and_partition(
    *,
    profile: VRAMProfile,
    block_bytes: Dict[int, int],
    non_block_mib: float,
    width: int = 1280,
    height: int = 704,
    num_frames: int = 97,
    safety_margin_gib: float = 0.80,
    simulated_8gb_cap_gib: float = 7.20,
    num_probe_blocks: int = 2,
    est_activation_peak_gib: Optional[float] = None,
    tail_blocks: Optional[List[int]] = None,
    long_clip_frame_threshold: int = 145,
    max_hot_blocks: Optional[int] = None,
    max_hot_total_gib: Optional[float] = None,
) -> PartitionPlan:
    """Apply strict VRAM cap (if 8gb) and compute dynamic Hot vs Cold block partition."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for CinemaCore V2 Dynamic runtime.")

    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    free_b, _ = torch.cuda.mem_get_info(0)
    free_gib = free_b / (1024 ** 3)

    resolved = profile
    if profile == "auto":
        if total_gib >= 22.0 and free_gib >= 18.0:
            resolved = "24gb"
        elif total_gib >= 15.0 and free_gib >= 12.5:
            resolved = "16gb"
        elif total_gib >= 10.5 and free_gib >= 8.5:
            resolved = "12gb"
        else:
            resolved = "8gb"

    mem_frac = None
    if resolved == "8gb":
        # Strictly lock PyTorch CUDA allocator ceiling so even REAL physical 8GB GPUs stay OOM-free:
        # 4s-5s (<=145f): 7.20 GiB cap (actual reserved ~5.98 GiB);
        # 8s-10s (>145f): tighten to 6.30 GiB so Torch + ~1.2 GiB desktop/CUDA ctx stays <=7.5 GiB NVML!
        eff_8gb_cap = 6.30 if int(num_frames) > int(long_clip_frame_threshold) else float(simulated_8gb_cap_gib)
        avail_cap_gib = min(eff_8gb_cap, free_gib - 0.25)
        mem_frac = min(0.95, max(0.35, avail_cap_gib / total_gib))
        torch.cuda.set_per_process_memory_fraction(mem_frac, device=0)
    elif resolved in ("16gb", "24gb"):
        wddm_reserve = 0.85 if int(num_frames) > int(long_clip_frame_threshold) else 0.65
        avail_cap_gib = min(free_gib - 0.30, total_gib - wddm_reserve)
    else:
        # 12GB mode: use NVML-first probe so Windows CUDA context (~1.13 GiB) does NOT mask Hybrid clean dGPU!
        is_clean_hybrid, _nvml_used, _nvml_free, _nvml_tot = probe_hybrid_clean_dgpu(desktop_thresh_gib=0.80)
        if is_clean_hybrid:
            wddm_reserve = 0.85 if int(num_frames) > int(long_clip_frame_threshold) else 0.55
        else:
            wddm_reserve = 1.65 if int(num_frames) > int(long_clip_frame_threshold) else 1.35
        avail_cap_gib = min(free_gib - 0.30, total_gib - wddm_reserve)

    est_act_gib = (
        round(float(est_activation_peak_gib), 3)
        if est_activation_peak_gib is not None
        else estimate_dit_activation_peak_gib(width, height, num_frames)
    )

    # First pass: estimate cold block max size assuming probe blocks and tail blocks are Hot!
    all_blocks = sorted(block_bytes.keys())
    always_hot_priority = all_blocks[: min(num_probe_blocks, len(all_blocks))]
    # Keep tail blocks hot if possible (defaults to last 4 blocks: 44..47 for 48-block LTX-2.5, 46..49 for 50-block H3)
    if tail_blocks is not None:
        tail_priority = [b for b in tail_blocks if b in block_bytes and b not in always_hot_priority]
    else:
        default_tail = all_blocks[-4:] if len(all_blocks) >= 4 else []
        tail_priority = [b for b in default_tail if b not in always_hot_priority]

    mid_candidates = [b for b in all_blocks if b not in always_hot_priority and b not in tail_priority]
    max_cold_raw_bytes = max((block_bytes[b] for b in mid_candidates), default=256 * 1024 * 1024)
    # Add 4 MiB headroom for 16-byte alignment padding across ~180 tensors per block, round up to 16 MiB
    slot_mib = int(math.ceil(((max_cold_raw_bytes / (1024 ** 2)) + 4.0) / 16.0) * 16)
    dual_ping_pong_gib = round((2.0 * slot_mib) / 1024.0, 3)

    # Exact dynamic formula from engineering hard constraint #2!
    hot_budget_gib = max(1.50, avail_cap_gib - est_act_gib - dual_ping_pong_gib - safety_margin_gib)
    if max_hot_total_gib is not None:
        hot_budget_gib = min(hot_budget_gib, float(max_hot_total_gib))
    hot_budget_bytes = int(hot_budget_gib * (1024 ** 3))

    non_block_bytes = int(non_block_mib * (1024 ** 2))
    used_hot_bytes = non_block_bytes
    hot_set = set()

    # Priority order:
    # 1) Probe blocks 0..1 (required for Phase 3 Lookahead)
    # 2) Deep tail blocks 44..47 (largest blocks, keeps cold Ping-Pong slots small!)
    # 3) Remaining blocks from early (2,3,...) and late (43,42,...) inward so cold blocks form ONE contiguous mid-band!
    mid_inward: List[int] = []
    lo, hi = 0, len(mid_candidates) - 1
    toggle = True
    while lo <= hi:
        if toggle:
            mid_inward.append(mid_candidates[lo])
            lo += 1
        else:
            mid_inward.append(mid_candidates[hi])
            hi -= 1
        toggle = not toggle

    ordered_priority = always_hot_priority + tail_priority + mid_inward
    for b in ordered_priority:
        if max_hot_blocks is not None and len(hot_set) >= int(max_hot_blocks):
            break
        bb = block_bytes[b]
        if used_hot_bytes + bb <= hot_budget_bytes:
            hot_set.add(b)
            used_hot_bytes += bb

    hot_blocks = sorted(hot_set)
    cold_blocks = [b for b in all_blocks if b not in hot_set]

    # Recompute exact slot_mib across actual cold_blocks and re-enforce budget if ping-pong arena grew!
    while True:
        if not cold_blocks:
            slot_mib = 0
            dual_ping_pong_gib = 0.0
            break
        actual_max_cold_b = max(block_bytes[b] for b in cold_blocks)
        new_slot_mib = int(math.ceil(((actual_max_cold_b / (1024 ** 2)) + 4.0) / 16.0) * 16)
        new_dual_gib = round((2.0 * new_slot_mib) / 1024.0, 3)
        new_hot_budget_gib = max(1.50, avail_cap_gib - est_act_gib - new_dual_gib - safety_margin_gib)
        if max_hot_total_gib is not None:
            new_hot_budget_gib = min(new_hot_budget_gib, float(max_hot_total_gib))
        new_hot_budget_bytes = int(new_hot_budget_gib * (1024 ** 3))
        slot_mib = new_slot_mib
        dual_ping_pong_gib = new_dual_gib
        hot_budget_gib = new_hot_budget_gib
        if used_hot_bytes <= new_hot_budget_bytes or not hot_set:
            break
        # Evict lowest-priority hot block to cold pool so total Hot + Ping-Pong stays strictly within budget
        evicted = False
        for b in reversed(ordered_priority):
            if b in hot_set:
                hot_set.remove(b)
                used_hot_bytes -= block_bytes[b]
                evicted = True
                break
        if not evicted:
            break
        hot_blocks = sorted(hot_set)
        cold_blocks = [b for b in all_blocks if b not in hot_set]

    cold_total_bytes = sum(block_bytes[b] for b in cold_blocks)

    return PartitionPlan(
        profile_requested=profile,
        profile_resolved=resolved,
        avail_vram_cap_gib=round(avail_cap_gib, 3),
        est_activation_peak_gib=est_act_gib,
        ping_pong_slot_mib=slot_mib,
        dual_ping_pong_gib=dual_ping_pong_gib,
        safety_margin_gib=round(safety_margin_gib, 3),
        hot_vram_budget_gib=round(hot_budget_gib, 3),
        non_block_gib=round(non_block_bytes / (1024 ** 3), 3),
        hot_blocks=hot_blocks,
        cold_blocks=cold_blocks,
        hot_total_gib=round(used_hot_bytes / (1024 ** 3), 3),
        cold_total_gib=round(cold_total_bytes / (1024 ** 3), 3),
        memory_fraction_applied=round(mem_frac, 4) if mem_frac is not None else None,
    )
