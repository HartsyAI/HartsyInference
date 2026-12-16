"""A minimal GGUF v3 writer for test fixtures: metadata, F32 / BF16 / raw-block tensors, optional split into shards.

Only what the engine's loader reads is written. Tensor shapes are NumPy shapes (`[out, in]`, `[experts, out, in]`); GGUF stores the
dimensions reversed, so a `[out, in]` matrix is written with `ne = [in, out]`, as llama.cpp's converter writes it.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GGML_F32, GGML_BF16, GGML_NVFP4 = 0, 30, 40
ALIGNMENT = 32

_U32, _I32, _F32, _BOOL, _STR, _ARR, _U64 = 4, 5, 6, 7, 8, 9, 10


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns, round to nearest even (what torch's `.bfloat16()` does)."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """The float32 values a BF16 tensor holds, for a reference that must see exactly what the file stores."""
    return (bf16_bits(x).astype(np.uint32) << 16).view(np.float32).reshape(x.shape)


class Tensor:
    def __init__(self, name: str, shape: tuple[int, ...], ggml_type: int, data: bytes):
        self.name, self.shape, self.ggml_type, self.data = name, tuple(shape), ggml_type, data

    @staticmethod
    def f32(name: str, array: np.ndarray) -> "Tensor":
        a = np.ascontiguousarray(array, dtype=np.float32)
        return Tensor(name, a.shape, GGML_F32, a.tobytes())

    @staticmethod
    def bf16(name: str, array: np.ndarray) -> "Tensor":
        a = np.ascontiguousarray(array, dtype=np.float32)
        return Tensor(name, a.shape, GGML_BF16, bf16_bits(a).tobytes())

    @staticmethod
    def blocks(name: str, shape: tuple[int, ...], ggml_type: int, data: bytes) -> "Tensor":
        """`shape` is in values (the NumPy shape of the dequantized tensor); `data` holds its blocks, rows in order."""
        return Tensor(name, shape, ggml_type, data)


def _string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<IB", _BOOL, 1 if v else 0)
    if isinstance(v, int):
        return struct.pack("<II", _U32, v)
    if isinstance(v, float):
        return struct.pack("<If", _F32, v)
    if isinstance(v, str):
        return struct.pack("<I", _STR) + _string(v)
    if isinstance(v, (list, tuple)):
        if all(isinstance(e, bool) for e in v):
            return struct.pack("<IIQ", _ARR, _BOOL, len(v)) + b"".join(struct.pack("<B", 1 if e else 0) for e in v)
        if all(isinstance(e, int) for e in v):
            return struct.pack("<IIQ", _ARR, _I32, len(v)) + b"".join(struct.pack("<i", e) for e in v)
        if all(isinstance(e, str) for e in v):
            return struct.pack("<IIQ", _ARR, _STR, len(v)) + b"".join(_string(e) for e in v)
    raise TypeError(f"unsupported metadata value {v!r}")


def _pad(n: int) -> int:
    return -n % ALIGNMENT


def write(path: Path, metadata: dict, tensors: list[Tensor]) -> None:
    infos = bytearray()
    offset = 0
    for t in tensors:
        infos += _string(t.name) + struct.pack("<I", len(t.shape)) + b"".join(struct.pack("<Q", d) for d in reversed(t.shape))
        infos += struct.pack("<IQ", t.ggml_type, offset)
        offset += len(t.data) + _pad(len(t.data))
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        head += _string(key) + _value(value)
    head += infos
    head += b"\0" * _pad(len(head))
    with open(path, "wb") as f:
        f.write(head)
        for t in tensors:
            f.write(t.data)
            f.write(b"\0" * _pad(len(t.data)))


def write_split(directory: Path, stem: str, metadata: dict, tensors: list[Tensor], parts: int) -> list[Path]:
    """`<stem>-00001-of-0000N.gguf` ...: the tensors in order over `parts` shards, `split.*` keys in each, metadata in the first."""
    per = -(-len(tensors) // parts)
    paths = []
    for i in range(parts):
        share = tensors[i * per : (i + 1) * per]
        meta = dict(metadata) if i == 0 else {"general.architecture": metadata["general.architecture"]}
        meta.update({"split.no": i, "split.count": parts, "split.tensors.count": len(tensors)})
        # split.no / split.count are uint16 in llama.cpp; the reader accepts any unsigned width.
        path = directory / f"{stem}-{i + 1:05d}-of-{parts:05d}.gguf"
        write(path, meta, share)
        paths.append(path)
    return paths
