# -*- coding: utf-8 -*-
r"""Zero-RAM Streaming Builder for Flagship 5-Block W8A16 Checkpoint (~11.78 GiB).

Upgrades the 5 visually critical MiniMax-H3 blocks (`0, 1, 25, 48, 49` -> 20 linear matrices)
to exact Hadamard-256 ConvRot W8A16 (`int8` + `weight_scale` FP32 + `comfy_quant`), while
streaming the remaining 45 blocks (188 matrices) as SVD-W4A8 + F32 AdaLN + whitelist directly
from `models/minimax_h3_doperef_fast_w4a8_b25w8.safetensors`.

Invariants:
  - Peak RSS < 2.5 GiB (strict per-tensor streaming from 37.46 GiB BF16 master; zero full load_file).
  - Per-layer GPU quantization immediately freed with `del` + `torch.cuda.empty_cache()`.
  - Strictly monotonic safetensors header layout (`verify_safetensors_monotonic`).
  - Zero modification to existing source checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import psutil
import torch

H3_ROOT = Path(__file__).resolve().parents[1]
if str(H3_ROOT) not in sys.path:
    sys.path.insert(0, str(H3_ROOT))

from runtime_h3.dynamic_loader import inspect_ltx_v2_header
from surgery_h3.hybrid_w8a16_callback import INT8_CONVROT_QUANT_BYTES, quantize_linear_int8_convrot
from surgery_h3.stream_safetensors import RawSafeTensorsReader, verify_safetensors_monotonic

SRC_FAST = H3_ROOT / "models" / "minimax_h3_doperef_fast_w4a8_b25w8.safetensors"
SRC_BF16 = H3_ROOT / "models" / "h3_bf16_master" / "minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_bf16.safetensors"
OUT_CKPT = H3_ROOT / "models" / "minimax_h3_doperef_flagship_w4a8_b01254849w8.safetensors"
TMP_SHARD_DIR = H3_ROOT / "models" / ".cache" / "_tmp_flagship_5blk_w8"

UPGRADE_BLOCKS = (0, 1, 48, 49)  # Block 25 is ALREADY W8A16 ConvRot in SRC_FAST!
ALL_W8_BLOCKS = (0, 1, 25, 48, 49)
SUB_LINEARS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def _rss_gib() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-RAM Streaming Builder for Flagship 5-Block W8A16 Checkpoint")
    ap.add_argument("--bf16", default=str(SRC_BF16), help="Official MiniMax-H3 BF16 master safetensors")
    ap.add_argument(
        "--w4a8",
        default=str(SRC_FAST if SRC_FAST.is_file() else (H3_ROOT / "models" / "minimax_h3_doperef_svd_w4a8.safetensors")),
        help="Base W4A8 checkpoint (from quantize_h3_svd_w4a8.py)",
    )
    ap.add_argument("--out", default=str(OUT_CKPT), help="Output 5-Block W8A16 flagship checkpoint")
    args = ap.parse_args()

    src_bf16 = Path(args.bf16)
    src_w4a8 = Path(args.w4a8)
    out_ckpt = Path(args.out)

    t0 = time.perf_counter()
    assert src_w4a8.is_file(), f"Missing {src_w4a8}"
    assert src_bf16.is_file(), f"Missing {src_bf16}"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if TMP_SHARD_DIR.exists():
        shutil.rmtree(TMP_SHARD_DIR, ignore_errors=True)
    TMP_SHARD_DIR.mkdir(parents=True, exist_ok=True)

    # Auto-detect whether Block 25 is already INT8 in src_w4a8; if not, upgrade all 5 protected blocks!
    with RawSafeTensorsReader(src_w4a8) as r_chk:
        b25_already_w8 = "blocks.25.attn.qkv_proj.weight_scale" in r_chk.index
    target_blocks = UPGRADE_BLOCKS if b25_already_w8 else ALL_W8_BLOCKS
    upgrade_bases = [f"blocks.{b}.{sub}" for b in target_blocks for sub in SUB_LINEARS]
    upgrade_prefixes = tuple(b + "." for b in upgrade_bases)

    # Phase 1: Stream-quantize ONLY the targeted BF16 matrices one-by-one onto disk shards!
    quant_entries: Dict[str, Tuple[Path, str, List[int], int]] = {}
    quant_stats: List[Dict[str, object]] = []
    peak_rss = _rss_gib()

    with RawSafeTensorsReader(src_bf16) as r_bf16:
        for base in upgrade_bases:
            w_key = base + ".weight"
            t_l = time.perf_counter()
            w_bf16 = r_bf16.read_tensor(w_key)
            q_i8, sc_f32, rel_err = quantize_linear_int8_convrot(w_bf16, device=device)
            del w_bf16
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Persist raw bytes immediately to temp shard dir so CPU RAM never accumulates!
            q_bytes = q_i8.contiguous().numpy().tobytes()
            sc_bytes = sc_f32.contiguous().numpy().tobytes()
            cq_bytes = INT8_CONVROT_QUANT_BYTES

            safe_name = base.replace(".", "_")
            p_q = TMP_SHARD_DIR / f"{safe_name}_weight.bin"
            p_sc = TMP_SHARD_DIR / f"{safe_name}_scale.bin"
            p_cq = TMP_SHARD_DIR / f"{safe_name}_quant.bin"
            p_q.write_bytes(q_bytes)
            p_sc.write_bytes(sc_bytes)
            p_cq.write_bytes(cq_bytes)

            quant_entries[base + ".weight"] = (p_q, "I8", list(q_i8.shape), len(q_bytes))
            quant_entries[base + ".weight_scale"] = (p_sc, "F32", list(sc_f32.shape), len(sc_bytes))
            quant_entries[base + ".comfy_quant"] = (p_cq, "U8", [len(cq_bytes)], len(cq_bytes))

            del q_i8, sc_f32, q_bytes, sc_bytes
            gc.collect()
            cur_rss = _rss_gib()
            peak_rss = max(peak_rss, cur_rss)
            rec = {
                "base": base,
                "rel_err": rel_err,
                "elapsed_s": round(time.perf_counter() - t_l, 2),
                "rss_gib": cur_rss,
            }
            quant_stats.append(rec)
            print(f"[Flagship5W8] Quantized {base} -> W8A16 ConvRot (rel_err={rel_err:.5f}, {rec['elapsed_s']}s, RSS={cur_rss:.2f}G)", flush=True)

    # Phase 2: Pure sequential streaming merge -> single monotonic standard .safetensors (zero RAM spike!)
    with RawSafeTensorsReader(src_w4a8) as r_fast:
        keep_keys = [k for k in r_fast.keys() if not k.startswith(upgrade_prefixes)]
        entries = []
        for k in keep_keys:
            m = r_fast.index[k]
            s, e = m["data_offsets"]
            entries.append((k, "fast", m["dtype"], m["shape"], e - s))
        for k, (_, dt, shp, nbytes) in quant_entries.items():
            entries.append((k, "new", dt, shp, nbytes))
        entries.sort(key=lambda x: x[0])

        new_meta = dict(r_fast.metadata)
        new_meta["cinemacore_flagship_recipe"] = json.dumps({
            "format": "CinemaCore_H3_Flagship_W4A8_B01254849W8_v1",
            "w4a8_svd_layers": 188,
            "w8a16_convrot_layers": 20,
            "w8a16_blocks": list(ALL_W8_BLOCKS),
            "reason": "Promote visual entry (0,1), DopeRef boundary (25), and high-frequency skin/face tail (48,49) to W8A16 ConvRot while keeping 45 mid blocks on SVD-W4A8.",
        })

        header = {"__metadata__": new_meta}
        offset = 0
        for k, _, dt, shp, nbytes in entries:
            header[k] = {"dtype": dt, "shape": shp, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes

        hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b" " * pad

        tmp_out = out_ckpt.with_suffix(".safetensors.tmp")
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp_out, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for idx_e, (k, src, _, _, nbytes) in enumerate(entries):
                if src == "fast":
                    raw, _, _ = r_fast.read_raw(k)
                else:
                    raw = quant_entries[k][0].read_bytes()
                assert len(raw) == nbytes, f"Byte size mismatch on {k}: {len(raw)} vs {nbytes}"
                fout.write(raw)
                del raw
                if idx_e % 256 == 0:
                    peak_rss = max(peak_rss, _rss_gib())

    if out_ckpt.is_file():
        out_ckpt.unlink()
    tmp_out.rename(out_ckpt)
    shutil.rmtree(TMP_SHARD_DIR, ignore_errors=True)

    # Phase 3: Verify monotonic layout + dynamic_loader header inspection
    mono_ok = verify_safetensors_monotonic(out_ckpt)
    hdr = inspect_ltx_v2_header(out_ckpt, block_prefix="blocks", allow_unprefixed=True)
    with RawSafeTensorsReader(out_ckpt) as rv:
        w8_count = sum(1 for k in rv.keys() if k.endswith(".weight_scale"))
        w4_count = sum(1 for k in rv.keys() if k.endswith(".weight_s_rel"))
        total_tensors = len(rv.keys())

    size_gib = round(out_ckpt.stat().st_size / (1024 ** 3), 3)
    b0_mib = round(hdr["block_bytes"][0] / (1024 ** 2), 1)
    b2_mib = round(hdr["block_bytes"][2] / (1024 ** 2), 1)
    b48_mib = round(hdr["block_bytes"][48] / (1024 ** 2), 1)
    b49_mib = round(hdr["block_bytes"][49] / (1024 ** 2), 1)

    summary = {
        "ok": True,
        "out_path": str(out_ckpt),
        "size_gib": size_gib,
        "total_tensors": total_tensors,
        "w8a16_convrot_layers": w8_count,
        "w4a8_svd_layers": w4_count,
        "monotonic_verified": bool(mono_ok),
        "block_mib_samples": {"b0_w8": b0_mib, "b2_w4": b2_mib, "b48_w8": b48_mib, "b49_w8": b49_mib},
        "non_block_mib": round(hdr["non_block_mib"], 1),
        "peak_rss_gib": round(peak_rss, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "quant_stats": quant_stats,
    }
    print(json.dumps(summary, indent=2), flush=True)
    assert mono_ok, "Monotonic offset check FAILED!"
    assert w8_count == 20 and w4_count == 188, f"Expected 20 W8A16 + 188 W4A8, got {w8_count} + {w4_count}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
