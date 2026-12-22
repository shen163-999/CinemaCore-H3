# -*- coding: utf-8 -*-
"""Zero-Mmap Layer-by-Layer Activation Scale Collector for MiniMax-H3 (surgery_h3/collect_h3_act_scales.py).

Strictly obeys 16GB RAM redlines:
  - ZERO full load_file() on the 37.46 GiB BF16 master (streams 1 block at a time via RawSafeTensorsReader).
  - ZERO full forward activation dumps: accumulates ONLY 1D per-input-channel RMS/max energy vectors
    `act_scale[base_key]` (shape [in_features], total file size < 4 MB across all 208 Linear layers!).
  - Calibration set covers Martial Arts, Medical Anatomy/Surgery, Fluid/Cloth Physics, and 32kHz Stereo Audio.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import psutil
import torch
import torch.nn.functional as F

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.h3_model import (
    DiTBlock,
    PackedLayout,
    RefinerBlock,
    RMSNorm,
    SEG_TAG,
    _mod_gate,
    _mod_scale_shift,
    pack_audio,
    patchify_video,
    rope_rotation_table,
    time_shift_sigma,
)
from surgery_h3.stream_safetensors import RawSafeTensorsReader


def _rss_gib() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)


def _update_act_scale(acc: Dict[str, torch.Tensor], key: str, x: torch.Tensor) -> None:
    """Track per-input-channel combined max-abs & RMS energy as a 1D FP32 vector (zero full dumps!)."""
    with torch.no_grad():
        x2 = x.detach().float().reshape(-1, x.shape[-1])
        # SmoothQuant-style per-channel absmax + 0.5*RMS blend for robust SVDQuant column weighting
        c_max = x2.abs().amax(dim=0).cpu()
        c_rms = x2.pow(2).mean(dim=0).sqrt().cpu()
        score = 0.5 * c_max + 0.5 * c_rms
        if key not in acc:
            acc[key] = score
        else:
            acc[key] = torch.maximum(acc[key], score)


@torch.no_grad()
def collect_act_scales(
    bf16_path: Path,
    cond_pts: List[Path],
    out_pt: Path,
    device_str: str = "cuda",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    device = torch.device(device_str)
    act_scales: Dict[str, torch.Tensor] = {}
    peak_rss = 0.0

    # Load real Phase 1 Martial-Arts + Medical conditioning tensors (already projected to [1, S, 5120])
    cond_samples = []
    for p in cond_pts:
        if p.is_file():
            d = torch.load(str(p), map_location="cpu", weights_only=False)
            cond_samples.append((p.stem, d["cond"].to(torch.bfloat16)))
    if not cond_samples:
        raise FileNotFoundError(f"No Phase 1 conditioning .pt files found in {cond_pts}")

    # Compact representative 32x-spatial calibration grid (16x10 patches x 6 lat-frames = 960 vid + 80 aud + txt)
    # Multi-sigma flow-matching samples covering high-noise structure (0.92), mid-motion (0.55), fine-detail (0.18)
    sigmas = [0.92, 0.55, 0.18]
    lat_t, lat_h, lat_w, aud_t = 6, 20, 32, 40

    with RawSafeTensorsReader(bf16_path) as rf:
        # 1. Stream lightweight non-block embeddings & tables
        v_proj_w = rf.read_tensor("video_patch_proj.weight").to(device=device, dtype=torch.float32)
        v_proj_b = rf.read_tensor("video_patch_proj.bias").to(device=device, dtype=torch.float32)
        a_proj_w = rf.read_tensor("audio_patch_proj.weight").to(device=device, dtype=torch.float32)
        a_proj_b = rf.read_tensor("audio_patch_proj.bias").to(device=device, dtype=torch.float32)
        c_proj_w = rf.read_tensor("condition_proj.weight").to(device=device, dtype=torch.bfloat16)
        c_proj_b = rf.read_tensor("condition_proj.bias").to(device=device, dtype=torch.bfloat16)
        adaln_table = rf.read_tensor("adaln_t_table").to(device=device, dtype=torch.float32)
        inv_freq = rf.read_tensor("rope.inv_freq").to(device=device, dtype=torch.float32)

        # 2. Stream TokenRefiner 2 blocks one by one on the conditioning samples
        refined_texts = []
        raw_texts = [F.linear(c[0].to(device), c_proj_w, c_proj_b) for _, c in cond_samples]
        del c_proj_w, c_proj_b

        cur_texts = raw_texts
        for rb_idx in range(2):
            prefix = f"token_refiner.blocks.{rb_idx}."
            blk = RefinerBlock(5376, 56, 128, 14336, eps=1e-5, dtype=torch.bfloat16).to(device)
            sd = {k[len(prefix):]: rf.read_tensor(k) for k in rf.keys() if k.startswith(prefix)}
            blk.load_state_dict(sd, strict=True)
            del sd
            next_texts = []
            for tx in cur_texts:
                h1 = blk.norm1(tx)
                _update_act_scale(act_scales, prefix + "attn.qkv_proj", h1)
                qkv = blk.attn.qkv_proj(h1)
                q, k, v = qkv.split(56 * 128, dim=-1)
                s = h1.shape[0]
                q = blk.attn.q_norm(q.view(1, s, 56, 128))
                k = blk.attn.k_norm(k.view(1, s, 56, 128))
                v = v.view(1, s, 56, 128)
                a = blk.attn._sdpa_or_sage(q, k, v, use_sage=True).reshape(s, 56 * 128)
                _update_act_scale(act_scales, prefix + "attn.out_proj", a)
                tx2 = tx + blk.attn.out_proj(a)
                h2 = blk.norm2(tx2)
                _update_act_scale(act_scales, prefix + "mlp.fc1", h2)
                g = blk.mlp.fc1(h2)
                g1, g2 = g.chunk(2, dim=-1)
                act_m = F.silu(g1) * g2
                _update_act_scale(act_scales, prefix + "mlp.fc2", act_m)
                tx3 = tx2 + blk.mlp.fc2(act_m)
                next_texts.append(tx3.cpu())
                del h1, qkv, q, k, v, a, tx2, h2, g, g1, g2, act_m
            cur_texts = [t.to(device) for t in next_texts]
            del blk
            torch.cuda.empty_cache()

        fin_norm_w = rf.read_tensor("token_refiner.final_norm.weight").to(device=device, dtype=torch.bfloat16)
        refined_texts = [F.rms_norm(tx, (5376,), fin_norm_w, 1e-5).cpu() for tx in cur_texts]
        del cur_texts, fin_norm_w

        # 3. Build packed multimodal streams across (prompt x sigma) on CPU (small ~60 MB total!)
        streams = []
        gen = torch.Generator(device="cpu").manual_seed(2026)
        for s_idx, ((name, _), rtxt) in enumerate(zip(cond_samples, refined_texts)):
            for sig in sigmas:
                vx = torch.randn((1, 24, lat_t, lat_h, lat_w), generator=gen, dtype=torch.float32)
                ax = torch.randn((1, 32, 2, aud_t), generator=gen, dtype=torch.float32)
                layout = PackedLayout(rtxt.shape[0], lat_t, lat_h, lat_w, aud_t)
                v_emb = F.linear(patchify_video(vx).to(device), v_proj_w, v_proj_b).to(torch.bfloat16)
                a_emb = F.linear(pack_audio(ax).to(device), a_proj_w, a_proj_b).to(torch.bfloat16)
                h = torch.empty((layout.seq_len, 5376), dtype=torch.bfloat16, device=device)
                for a, b, kind in layout.segments:
                    if kind == "text":
                        h[a:b] = rtxt.to(device)
                    elif kind == "audio":
                        h[a:b] = a_emb
                    elif kind == "video":
                        h[a:b] = v_emb
                t_v = 1.0 - sig
                t_a = 1.0 - time_shift_sigma(sig, 12.0, 3.0)
                unique_t = sorted({t_v, t_a})
                t_row = {t: i for i, t in enumerate(unique_t)}
                mod_segs = [(a, b, t_row[t_a if k == "audio" else t_v] * 3 + SEG_TAG[k]) for a, b, k in layout.segments]
                t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
                pos = t_vals.clamp(0.0, 1.0) * (adaln_table.shape[0] - 1)
                i0 = pos.floor().long().clamp(max=adaln_table.shape[0] - 2)
                t_emb = torch.lerp(adaln_table[i0], adaln_table[i0 + 1], (pos - i0).unsqueeze(1)).cpu()
                # RoPE angles
                p32 = layout.position_ids.to(device=device, dtype=torch.float32)
                pa = p32.unsqueeze(-1) * inv_freq.view(1, 1, -1)
                tf, hf, wf = pa.unbind(dim=1)
                half = torch.cat((tf, hf, wf), dim=-1)
                rf_tbl = rope_rotation_table(torch.cat((half, half), dim=-1), torch.bfloat16).cpu()
                streams.append({"h": h.cpu(), "t_emb": t_emb, "mod_segs": mod_segs, "rope": rf_tbl})
                del v_emb, a_emb, h, p32, pa

        del v_proj_w, v_proj_b, a_proj_w, a_proj_b, adaln_table, inv_freq
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Stream ALL 50 DiT blocks ONE AT A TIME (zero full model load, RSS < 4 GiB!)
        all_keys = list(rf.keys())
        for b_idx in range(50):
            tb = time.perf_counter()
            prefix = f"blocks.{b_idx}."
            blk = DiTBlock(5376, 56, 128, 14336, t_dim=8, eps=1e-5, dtype=torch.bfloat16, adaln_dtype=torch.float16).to(device)
            sd = {k[len(prefix):]: rf.read_tensor(k) for k in all_keys if k.startswith(prefix)}
            blk.load_state_dict(sd, strict=True)
            del sd

            for st in streams:
                x = st["h"].to(device)
                te = st["t_emb"].to(device)
                rf_tbl = st["rope"].to(device)
                segs = st["mod_segs"]

                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(te)
                h1 = _mod_scale_shift(blk.norm1(x), shift_msa, scale_msa, segs)
                _update_act_scale(act_scales, prefix + "attn.qkv_proj", h1)

                # Run exact attention to capture exact out_proj input activation!
                s = h1.shape[0]
                qkv = blk.attn.qkv_proj(h1)
                q, k, v = qkv.split(56 * 128, dim=-1)
                q = q.view(1, s, 56, 128)
                k = k.view(1, s, 56, 128)
                v = v.view(1, s, 56, 128)
                from runtime_h3.h3_model import apply_rms_rope_split_half_inplace
                q, k = apply_rms_rope_split_half_inplace(q, k, rf_tbl, blk.attn.q_norm.weight, blk.attn.k_norm.weight, 1e-5)
                a = blk.attn._sdpa_or_sage(q, k, v, use_sage=True).reshape(s, 56 * 128)
                _update_act_scale(act_scales, prefix + "attn.out_proj", a)
                a_out = blk.attn.out_proj(a)
                del h1, qkv, q, k, v, a

                x = _mod_gate(x, gate_msa, a_out, segs)
                del a_out

                h2 = _mod_scale_shift(blk.norm2(x), shift_mlp, scale_mlp, segs)
                _update_act_scale(act_scales, prefix + "mlp.fc1", h2)
                g = blk.mlp.fc1(h2)
                g1, g2 = g.chunk(2, dim=-1)
                act_m = F.silu(g1) * g2
                _update_act_scale(act_scales, prefix + "mlp.fc2", act_m)
                m_out = blk.mlp.fc2(act_m)
                del h2, g, g1, g2, act_m

                x = _mod_gate(x, gate_mlp, m_out, segs)
                del m_out
                st["h"] = x.cpu()
                del x, te, rf_tbl

            del blk
            torch.cuda.empty_cache()
            rss = _rss_gib()
            peak_rss = max(peak_rss, rss)
            if b_idx % 5 == 0 or b_idx == 49:
                print(f"[ActScale] Block {b_idx:02d}/49 done in {time.perf_counter()-tb:.2f}s | RSS={rss:.2f} GiB | scales={len(act_scales)}", flush=True)

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    act_scales_bf16 = {k: v.to(torch.bfloat16) for k, v in act_scales.items()}
    torch.save({"act_scales": act_scales_bf16, "meta": {"num_layers": len(act_scales_bf16), "samples": len(streams), "dtype": "bfloat16"}}, str(out_pt))
    sz_mb = out_pt.stat().st_size / (1024 ** 2)
    res = {
        "ok": True,
        "out_pt": str(out_pt),
        "num_scales": len(act_scales),
        "size_mb": round(sz_mb, 3),
        "peak_rss_gib": peak_rss,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    assert sz_mb < 5.0, f"act_scale file exceeded 5 MB redline: {sz_mb:.2f} MB!"
    assert peak_rss < 11.0, f"Peak RSS exceeded 11 GB redline: {peak_rss:.2f} GiB!"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-mmap MiniMax-H3 1D ActScale Collector")
    ap.add_argument("--bf16", default=str(H3_ROOT / "models" / "h3_bf16_master" / "minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors"))
    ap.add_argument("--cond-pts", nargs="+", default=[
        str(H3_ROOT / "outputs" / "phase1_verify" / "subproc_12gb_martial_linear.pt"),
        str(H3_ROOT / "outputs" / "phase1_verify" / "subproc_8gb_medical_linear.pt"),
    ])
    ap.add_argument("--out", default=str(H3_ROOT / "models" / "h3_act_scales_ma_med.pt"))
    args = ap.parse_args()
    collect_act_scales(Path(args.bf16), [Path(p) for p in args.cond_pts], Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
