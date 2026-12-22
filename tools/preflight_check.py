# -*- coding: utf-8 -*-
"""CinemaCore H3 Unified — Startup Preflight Check (GPU SM80+, VRAM, ASCII path, RAM)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_preflight() -> dict:
    info = {
        "ok": True,
        "root": str(ROOT),
        "ascii_path": all(ord(c) < 128 for c in str(ROOT)),
        "cuda_available": False,
        "gpu_name": "Unknown GPU",
        "compute_capability": None,
        "vram_total_gib": 0.0,
        "recommended_profile": "8gb",
        "warnings": [],
    }
    if not info["ascii_path"]:
        info["warnings"].append("Repository path contains non-ASCII characters; an ASCII path is recommended for CUDA/Triton caches.")
    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            vram = round(props.total_memory / (1024 ** 3), 2)
            info["gpu_name"] = props.name
            info["compute_capability"] = f"SM{cap[0]}{cap[1]}"
            info["vram_total_gib"] = vram
            if cap < (8, 0):
                info["ok"] = False
                info["warnings"].append(f"GPU {props.name} ({info['compute_capability']}) < SM80 (RTX 30 series+ required).")
            elif cap < (12, 0):
                info["warnings"].append(f"{info['compute_capability']} detected: Spark-H3 SM120 wheel disabled automatically; using lossless native cuDNN SDPA.")
            if vram >= 22.0:
                info["recommended_profile"] = "24gb"
            elif vram >= 15.0:
                info["recommended_profile"] = "16gb"
            elif vram >= 10.5:
                info["recommended_profile"] = "12gb"
            else:
                info["recommended_profile"] = "8gb"
        else:
            info["ok"] = False
            info["warnings"].append("No CUDA GPU detected.")
    except Exception as exc:
        info["ok"] = False
        info["warnings"].append(f"PyTorch CUDA probe failed: {exc}")
    return info


if __name__ == "__main__":
    res = run_preflight()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    raise SystemExit(0 if res["ok"] else 1)
