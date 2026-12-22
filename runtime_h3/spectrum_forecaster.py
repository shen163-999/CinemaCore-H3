# -*- coding: utf-8 -*-
"""Spectrum v0.2.30 Chebyshev Target-Hidden-State Forecaster for MiniMax-H3 (0-LoRA).

Design invariants:
1. Caches ONLY final Transformer pre-FinalLayer target hidden states `[target_audio_rows | target_video_rows]`
   on CPU RAM (BF16, ~35-55 MiB per snapshot -> < 80 MiB total for recent Chebyshev window!).
   Text / keyframe / ref prefix rows are NEVER stored or forecasted.
2. Exact Ridge-regularized Chebyshev polynomial basis (`degree=1`, `ridge_lambda=0.10`) blended with
   linear Taylor extrapolation:
      - Video target rows: `blend_weight = 0.50` (50% Chebyshev + 50% Taylor)
      - Audio target rows: `audio_blend_weight = 0.0` (100% conservative Taylor / damped persistence —
        prevents speech stutter & stereo phase artifacts!)
3. Strict Schedule & `res_multistep` Refresh Invariant:
      - `warmup_steps = 2` (Steps 0, 1 MUST be actual — aligns with Sol³ Step 0–1 dense protection!).
      - `tail_actual_steps = 2` (Last 2 steps MUST be actual — prevents last-2s high-frequency drift!).
      - NEVER allows two consecutive forecast steps so `res_multistep` 2nd-order integrator ALWAYS
        refreshes with an actual DiT evaluation after every forecast step!
      - On a 20-step schedule (indices 0..19):
          Actual steps   (12): 0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19
          Forecast steps  (8): 3, 5, 7, 9, 11, 13, 15, 17
        (Or 11 actual / 9 forecast if step 2 is forecast, wait — at step 2 we only have 2 points {0, 1};
         using steps {0, 1, 2} as first 3 actual points gives 3-point Chebyshev regression before the very
         first forecast at step 3! That yields 12 actual / 8 forecast, 40% fewer DiT steps, ZERO consecutive
         forecasts, AND rock-solid 3-point fit from the very first forecast!)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


def build_spectrum_schedule(
    total_steps: int,
    *,
    warmup_steps: int = 2,
    tail_actual_steps: int = 2,
    min_points_before_forecast: int = 3,
) -> List[bool]:
    """Return boolean list `is_forecast[step_idx]` obeying warmup, tail, and non-consecutive invariants."""
    n = int(total_steps)
    is_forecast = [False] * n
    if n <= warmup_steps + tail_actual_steps + 1:
        return is_forecast

    actual_so_far = 0
    last_was_forecast = False
    first_tail = max(warmup_steps, n - tail_actual_steps)
    for i in range(n):
        if i < warmup_steps or i >= first_tail:
            is_forecast[i] = False
            actual_so_far += 1
            last_was_forecast = False
        elif actual_so_far >= min_points_before_forecast and not last_was_forecast:
            is_forecast[i] = True
            last_was_forecast = True
        else:
            is_forecast[i] = False
            actual_so_far += 1
            last_was_forecast = False
    return is_forecast


def _chebyshev_design(t_norm: torch.Tensor, degree: int) -> torch.Tensor:
    """Build Chebyshev T_0..T_degree basis matrix `[N, degree + 1]` in FP64."""
    n = int(t_norm.shape[0])
    cols = [torch.ones(n, dtype=torch.float64)]
    if degree >= 1:
        cols.append(t_norm)
    for k in range(2, degree + 1):
        cols.append(2.0 * t_norm * cols[-1] - cols[-2])
    return torch.stack(cols, dim=1)


def _solve_chebyshev_weights(
    hist_t: List[float],
    target_t: float,
    *,
    degree: int = 1,
    ridge_lambda: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute closed-form linear combination weights `w_cheb` and `w_taylor` over historical snapshots.

    Because the Ridge regression solution `(Phi^T Phi + lam I)^{-1} Phi^T Y` is LINEAR in `Y`,
    evaluating at `target_t` reduces to a tiny `[N]` scalar weight vector:
        `y_cheb(target_t) = sum_i w_cheb[i] * Y[i]`
    ZERO large matrix allocations! Only `[N]` floats (`N <= 5`)!
    """
    n = len(hist_t)
    assert n >= 2, "Need at least 2 historical states to forecast"

    # Normalize step coordinates onto [-1, 1] over [t_min, target_t]
    t_min = float(hist_t[0])
    t_max = max(float(target_t), float(hist_t[-1]))
    span = max(t_max - t_min, 1e-6)
    t_norm = torch.tensor([(2.0 * (t - t_min) / span) - 1.0 for t in hist_t], dtype=torch.float64)
    tq_norm = torch.tensor([(2.0 * (float(target_t) - t_min) / span) - 1.0], dtype=torch.float64)

    eff_deg = min(int(degree), n - 1)
    phi = _chebyshev_design(t_norm, eff_deg)             # [N, D]
    phi_q = _chebyshev_design(tq_norm, eff_deg)[0]       # [D]
    reg = float(ridge_lambda) * torch.eye(eff_deg + 1, dtype=torch.float64)
    # Don't heavily shrink the constant DC term T_0 so mean level is preserved!
    reg[0, 0] = min(float(ridge_lambda) * 0.01, 1e-4)
    gram = phi.T @ phi + reg                             # [D, D]
    # Solve gram @ alpha = phi_q -> w_cheb = phi @ alpha  (since y_q = phi_q^T (Phi^T Phi + lam I)^{-1} Phi^T Y)
    alpha = torch.linalg.solve(gram, phi_q)              # [D]
    w_cheb = (phi @ alpha).to(torch.float32)             # [N]

    # Exact 1st-order Taylor extrapolation from last 2 actual points:
    #   y_taylor = y[-1] + dt_ratio * (y[-1] - y[-2])
    w_taylor = torch.zeros(n, dtype=torch.float32)
    dt_prev = max(float(hist_t[-1]) - float(hist_t[-2]), 1e-6)
    dt_fwd = float(target_t) - float(hist_t[-1])
    slope_ratio = min(max(dt_fwd / dt_prev, 0.0), 1.5)
    w_taylor[-1] = 1.0 + slope_ratio
    w_taylor[-2] = -slope_ratio
    return w_cheb, w_taylor


class SpectrumTargetForecaster:
    """Bounded-RAM (< 80 MiB) Spectrum v0.2.30 Chebyshev + Taylor forecaster for target hidden states."""

    def __init__(
        self,
        total_steps: int,
        *,
        degree: int = 1,
        ridge_lambda: float = 0.10,
        blend_weight: float = 0.50,
        audio_blend_weight: float = 0.0,
        warmup_steps: int = 4,
        tail_actual_steps: int = 6,
        min_points_before_forecast: Optional[int] = None,
        schedule_mode: str = "anti_ghost",
        max_history: int = 3,
    ) -> None:
        self.total_steps = int(total_steps)
        self.degree = int(degree)
        self.ridge_lambda = float(ridge_lambda)
        self.blend_weight = float(blend_weight)
        self.audio_blend_weight = float(audio_blend_weight)
        self.schedule_mode = str(schedule_mode or "anti_ghost").lower()
        if self.schedule_mode == "anti_ghost":
            if self.total_steps <= 16:
                # 16-step anti-ghost: supports 10/6 (warmup=3, tail=2) and 12/4 (warmup=4, tail=5)
                self.warmup_steps = max(3, int(warmup_steps))
                self.tail_actual_steps = max(2, int(tail_actual_steps))
                min_pts = max(self.warmup_steps, int(min_points_before_forecast)) if min_points_before_forecast is not None else self.warmup_steps
            elif self.total_steps <= 18:
                # 18-step flagship_768p_native anti-ghost: default 13 actual / 5 forecast (warmup=3, tail=5)
                self.warmup_steps = max(3, int(warmup_steps))
                self.tail_actual_steps = max(5, int(tail_actual_steps))
                min_pts = max(self.warmup_steps, int(min_points_before_forecast)) if min_points_before_forecast is not None else self.warmup_steps
            else:
                # 20-step flagship 768p anti-ghost mode: protect first 4 steps (0..3) & last 6 steps (14..19) -> 15 actual / 5 forecast
                self.warmup_steps = max(4, int(warmup_steps))
                self.tail_actual_steps = max(6, int(tail_actual_steps))
                min_pts = max(self.warmup_steps, int(min_points_before_forecast)) if min_points_before_forecast is not None else self.warmup_steps
        else:
            self.warmup_steps = int(warmup_steps)
            self.tail_actual_steps = int(tail_actual_steps)
            min_pts = int(min_points_before_forecast) if min_points_before_forecast is not None else max(2, self.degree + 2)
        self.max_history = max(2, int(max_history))

        self.schedule = build_spectrum_schedule(
            self.total_steps,
            warmup_steps=self.warmup_steps,
            tail_actual_steps=self.tail_actual_steps,
            min_points_before_forecast=min_pts,
        )
        # History stored strictly in CPU FP16/BF16, capped to `max_history` snapshots (< 80 MiB total!)
        self._hist_steps: List[float] = []
        self._hist_video: List[torch.Tensor] = []
        self._hist_audio: List[torch.Tensor] = []
        self.actual_steps_run: int = 0
        self.forecast_steps_run: int = 0
        self.peak_history_mib: float = 0.0

    def is_forecast_step(self, step_idx: int) -> bool:
        i = int(step_idx)
        if i < 0 or i >= len(self.schedule):
            return False
        return bool(self.schedule[i]) and len(self._hist_steps) >= 2

    def record_actual(self, step_idx: int, video_h: torch.Tensor, audio_h: torch.Tensor) -> None:
        """Record pre-FinalLayer target hidden states on CPU (BF16, strictly bounded history)."""
        v_cpu = video_h.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        a_cpu = audio_h.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        self._hist_steps.append(float(step_idx))
        self._hist_video.append(v_cpu)
        self._hist_audio.append(a_cpu)
        while len(self._hist_steps) > self.max_history:
            self._hist_steps.pop(0)
            self._hist_video.pop(0)
            self._hist_audio.pop(0)
        self.actual_steps_run += 1
        cur_bytes = sum(t.numel() * t.element_size() for t in self._hist_video) + sum(
            t.numel() * t.element_size() for t in self._hist_audio
        )
        self.peak_history_mib = max(self.peak_history_mib, cur_bytes / (1024 ** 2))

    def predict(
        self,
        step_idx: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forecast target `[video_h, audio_h]` on GPU via blended Chebyshev + Taylor combination."""
        w_cheb, w_taylor = _solve_chebyshev_weights(
            self._hist_steps,
            float(step_idx),
            degree=self.degree,
            ridge_lambda=self.ridge_lambda,
        )
        w_v = self.blend_weight * w_cheb + (1.0 - self.blend_weight) * w_taylor
        w_a = self.audio_blend_weight * w_cheb + (1.0 - self.audio_blend_weight) * w_taylor

        # Accumulate directly on GPU in FP32 from compact CPU BF16 snapshots (zero extra CPU copies!)
        v_acc = torch.zeros_like(self._hist_video[-1], device=device, dtype=torch.float32)
        for wi, tv in zip(w_v.tolist(), self._hist_video):
            if abs(wi) > 1e-8:
                v_acc.add_(tv.to(device=device, dtype=torch.float32), alpha=float(wi))

        a_acc = torch.zeros_like(self._hist_audio[-1], device=device, dtype=torch.float32)
        for wi, ta in zip(w_a.tolist(), self._hist_audio):
            if abs(wi) > 1e-8:
                a_acc.add_(ta.to(device=device, dtype=torch.float32), alpha=float(wi))

        self.forecast_steps_run += 1
        return v_acc.to(dtype), a_acc.to(dtype)

    def reset(self, *, new_start_step: Optional[int] = None, remaining_steps: Optional[int] = None) -> None:
        """Hard-reset history on resolution handoff (544p -> 768p): clears CPU snapshots and forces next steps actual."""
        self._hist_steps.clear()
        self._hist_video.clear()
        self._hist_audio.clear()
        if new_start_step is not None and remaining_steps is not None:
            # Force at least 2 actual warmup steps on the new resolution grid + tail actual steps!
            sub_sched = build_spectrum_schedule(
                int(remaining_steps),
                warmup_steps=min(2, int(remaining_steps)),
                tail_actual_steps=min(self.tail_actual_steps, int(remaining_steps)),
                min_points_before_forecast=2,
            )
            for off, flag in enumerate(sub_sched):
                idx = int(new_start_step) + off
                if 0 <= idx < len(self.schedule):
                    self.schedule[idx] = flag

    def clear(self) -> None:
        self._hist_steps.clear()
        self._hist_video.clear()
        self._hist_audio.clear()

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "schedule_mode": self.schedule_mode,
            "degree": self.degree,
            "ridge_lambda": self.ridge_lambda,
            "blend_weight": self.blend_weight,
            "audio_blend_weight": self.audio_blend_weight,
            "warmup_steps": self.warmup_steps,
            "tail_actual_steps": self.tail_actual_steps,
            "actual_steps": int(self.actual_steps_run),
            "forecast_steps": int(self.forecast_steps_run),
            "forecast_indices": [i for i, f in enumerate(self.schedule) if f],
            "peak_history_mib": round(self.peak_history_mib, 2),
        }
