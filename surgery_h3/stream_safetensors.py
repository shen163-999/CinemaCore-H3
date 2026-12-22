# -*- coding: utf-8 -*-
"""Single-Pass Streaming SafeTensors Writer (surgery/stream_safetensors.py).

Engineering Rule 3.2:
- NEVER uses safetensors.save_file() (which OOMs 16 GB RAM on 13.7+ GB checkpoints).
- Reserves 2 MiB header upfront, streams raw tensor bytes per layer (bf16->uint16, fp8->uint8)
  directly to disk and frees immediately (Peak RAM < 3 GB, 1x disk space).
- Backfills exact JSON header + original loader __metadata__ + cinemacore_manifest.
- Writes to .tmp, verifies inside `with safe_open()` and releases mmap cleanly before atomic os.replace().
"""
from __future__ import annotations

import gc
import json
import os
import struct
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_DTYPE_MAP = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.uint16: "U16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_MAP[torch.float8_e4m3fn] = "F8_E4M3"
if hasattr(torch, "float8_e5m2"):
    _DTYPE_MAP[torch.float8_e5m2] = "F8_E5M2"

HEADER_RESERVE_BYTES = 2 * 1024 * 1024  # 2 MiB reserved header


def _tensor_to_raw_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().tobytes()
    if hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8).numpy().tobytes()
    if hasattr(torch, "float8_e5m2") and t.dtype == torch.float8_e5m2:
        return t.view(torch.uint8).numpy().tobytes()
    return t.numpy().tobytes()


class StreamingSafeTensorsWriter:
    """Stream tensors one-by-one into a valid safetensors file with <3 GB RAM."""

    def __init__(self, final_path: str | Path, metadata: Optional[Dict[str, str]] = None) -> None:
        self.final_path = Path(final_path)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = Path(str(self.final_path) + ".tmp")
        self.metadata: Dict[str, str] = {str(k): str(v) for k, v in (metadata or {}).items()}
        self._header: Dict[str, object] = {}
        self._data_offset = 0
        self._fh = open(self.tmp_path, "wb")
        # Reserve 8-byte header_len + HEADER_RESERVE_BYTES JSON slot
        self._fh.write(b"\x00" * (8 + HEADER_RESERVE_BYTES))

    def add_tensor(self, name: str, tensor: torch.Tensor) -> None:
        if tensor.dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype for '{name}': {tensor.dtype}")
        raw = _tensor_to_raw_bytes(tensor)
        start = self._data_offset
        end = start + len(raw)
        self._fh.write(raw)
        self._header[name] = {
            "dtype": _DTYPE_MAP[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [start, end],
        }
        self._data_offset = end

    def add_raw_bytes(self, name: str, raw: bytes, dtype_str: str, shape: list[int]) -> None:
        """Zero-copy passthrough of raw tensor bytes from an existing safetensors file."""
        start = self._data_offset
        end = start + len(raw)
        self._fh.write(raw)
        self._header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
        self._data_offset = end

    def finalize_and_verify(self, extra_metadata: Optional[Dict[str, str]] = None) -> Dict[str, object]:
        if extra_metadata:
            for k, v in extra_metadata.items():
                self.metadata[str(k)] = str(v)

        # mmgp#32 protection: assert strict insertion order & monotonic data_offsets[0] BEFORE serializing!
        prev_start = -1
        prev_end = 0
        for name, info in self._header.items():
            s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if s < prev_start or s < prev_end or e < s:
                self._fh.close()
                raise RuntimeError(
                    f"SafeTensors non-monotonic data_offsets for '{name}': [{s}, {e}] after prev_end={prev_end}"
                )
            prev_start, prev_end = s, e

        header_obj = dict(self._header)
        if self.metadata:
            header_obj["__metadata__"] = self.metadata
        # MUST pass sort_keys=False to prevent mmgp#32 tensor offset scrambling!
        header_bytes = json.dumps(
            header_obj,
            separators=(",", ":"),
            ensure_ascii=False,
            sort_keys=False,
        ).encode("utf-8")
        if len(header_bytes) > HEADER_RESERVE_BYTES:
            self._fh.close()
            raise RuntimeError(
                f"SafeTensors header ({len(header_bytes)} bytes) exceeded 2 MiB reserve ({HEADER_RESERVE_BYTES})."
            )
        padded_header = header_bytes + (b" " * (HEADER_RESERVE_BYTES - len(header_bytes)))
        self._fh.seek(0)
        self._fh.write(struct.pack("<Q", HEADER_RESERVE_BYTES))
        self._fh.write(padded_header)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()

        # Verify inside `with RawSafeTensorsReader()` (0-mmap commit) + strict monotonic header check BEFORE atomic os.replace()
        expected_count = len(self._header)
        mono = verify_safetensors_monotonic(self.tmp_path)
        assert mono["monotonic"], f"SafeTensors header failed mmgp#32 monotonic check: {mono}"
        with RawSafeTensorsReader(self.tmp_path) as rf:
            keys = list(rf.keys())
            meta = rf.metadata or {}
            assert len(keys) == expected_count, f"Tensor count mismatch: {len(keys)} != {expected_count}"
            _ = rf.read_tensor(keys[0])
            _ = rf.read_tensor(keys[-1])
        gc.collect()  # ensure Windows releases file handle cleanly before os.replace

        os.replace(self.tmp_path, self.final_path)
        size_gib = round(os.path.getsize(self.final_path) / (1024 ** 3), 3)
        return {
            "path": str(self.final_path),
            "num_tensors": expected_count,
            "size_gib": size_gib,
            "metadata_keys": sorted(meta.keys()),
            "monotonic_verified": True,
        }


def verify_safetensors_monotonic(path: str | Path) -> Dict[str, object]:
    """Verify mmgp#32 invariant: JSON header key order has strictly non-decreasing data_offsets[0]."""
    p = Path(path)
    with open(p, "rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(header_len).decode("utf-8"))
    meta = hdr.pop("__metadata__", {}) or {}
    prev_start = -1
    prev_end = 0
    violations = 0
    first_bad = None
    for k, info in hdr.items():
        s, e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if s < prev_start or s < prev_end or e < s:
            violations += 1
            if first_bad is None:
                first_bad = {"key": k, "offsets": [s, e], "prev_end": prev_end}
        prev_start, prev_end = s, e
    return {
        "path": str(p),
        "num_tensors": len(hdr),
        "monotonic": violations == 0,
        "violations": violations,
        "first_violation": first_bad,
        "metadata_keys": sorted(meta.keys()),
    }


class RawSafeTensorsReader:
    """Direct file-offset reader for lossless raw-byte passthrough (zero dequant/requant noise)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        header_len = struct.unpack("<Q", self._fh.read(8))[0]
        raw_hdr = self._fh.read(header_len)
        self._data_base = 8 + header_len
        hdr = json.loads(raw_hdr.decode("utf-8"))
        self.metadata: Dict[str, str] = hdr.pop("__metadata__", {}) or {}
        self.index: Dict[str, dict] = hdr

    def keys(self):
        return self.index.keys()

    def has_key(self, key: str) -> bool:
        return key in self.index

    def read_raw(self, key: str) -> Tuple[bytes, str, list[int]]:
        info = self.index[key]
        start, end = info["data_offsets"]
        self._fh.seek(self._data_base + start)
        raw = self._fh.read(end - start)
        return raw, info["dtype"], info["shape"]

    def read_tensor(self, key: str) -> torch.Tensor:
        """Zero-mmap direct file-seek tensor read (0 GiB Windows commit charge)."""
        raw, dtype_str, shape = self.read_raw(key)
        buf = bytearray(raw)
        if dtype_str == "BF16":
            t = torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16)
        elif dtype_str == "F8_E4M3":
            t = torch.frombuffer(buf, dtype=torch.uint8).view(torch.float8_e4m3fn)
        elif dtype_str == "F8_E5M2":
            t = torch.frombuffer(buf, dtype=torch.uint8).view(torch.float8_e5m2)
        else:
            rev = {
                "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8,
                "I16": torch.int16, "U16": torch.uint16, "I32": torch.int32,
                "I64": torch.int64, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
            }
            t = torch.frombuffer(buf, dtype=rev[dtype_str])
        return t.reshape(shape).clone()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "RawSafeTensorsReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
