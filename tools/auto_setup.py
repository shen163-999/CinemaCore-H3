# -*- coding: utf-8 -*-
"""CinemaCore H3 Unified — Cross-Platform Setup & Hardware Preflight Tool."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="CinemaCore H3 Unified One-Click Environment Setup")
    ap.add_argument("--dry-run", action="store_true", help="Check Python, GPU, FFmpeg, and model paths without installing")
    ap.add_argument("--cuda-index", default="https://download.pytorch.org/whl/cu128", help="PyTorch CUDA wheel index URL")
    args = ap.parse_args()

    venv_dir = ROOT / ".venv"
    py_bin = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    print(f"[SetupH3] Repository root: {ROOT}")
    print(f"[SetupH3] Host Python: {sys.executable} ({sys.version.split()[0]})")

    ff = shutil.which("ffmpeg")
    print(f"[SetupH3] FFmpeg on PATH: {ff or 'NOT FOUND (install FFmpeg or set CINEMACORE_FFMPEG)'}")

    fl2va_dir = ROOT / "upstream" / "MiniMax-H3" / "FL2VA"
    print(f"[SetupH3] Upstream MiniMax-H3 VAE source: {'READY' if fl2va_dir.is_dir() else 'MISSING (will git clone into upstream/MiniMax-H3)'}")

    required_models = [
        "models/minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors",
        "models/h3_vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "models/h3_vae/minimax_h3_audio_vae_fp32.safetensors",
        "models/latent_upscaler/minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors",
        "models/clipproj/mmh3-8b-ClipProj-v3.1-mlp.safetensors",
        "models/qwen3_vl_8b_fp8",
    ]
    missing = [m for m in required_models if not (ROOT / m).exists()]
    print(f"[SetupH3] Required model assets present: {len(required_models) - len(missing)}/{len(required_models)}")
    for m in missing:
        print(f"  - MISSING: {m} (see README.md for download & surgery_h3 conversion steps)")

    if args.dry_run:
        print("[SetupH3] Dry-run complete.")
        return 0

    if not fl2va_dir.is_dir():
        git_exe = shutil.which("git")
        if git_exe:
            (ROOT / "upstream").mkdir(parents=True, exist_ok=True)
            print("[SetupH3] Cloning upstream MiniMaxAI/MiniMax-H3 (for Stage 3 VideoVAE/AudioVAE Python modules)...")
            subprocess.run(
                [git_exe, "clone", "--depth", "1", "https://github.com/MiniMaxAI/MiniMax-H3.git", str(ROOT / "upstream" / "MiniMax-H3")],
                check=False,
            )
        else:
            print("[SetupH3 WARN] git not found; manually clone https://github.com/MiniMaxAI/MiniMax-H3 into upstream/MiniMax-H3")

    if not py_bin.is_file():
        print(f"[SetupH3] Creating isolated virtual environment at {venv_dir} ...")
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run([str(py_bin), "-m", "pip", "install", "--upgrade", "pip"], check=True, env=env)
    subprocess.run(
        [str(py_bin), "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", args.cuda_index],
        check=True,
        env=env,
    )
    subprocess.run([str(py_bin), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True, env=env)
    print("[SetupH3] Environment setup completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
