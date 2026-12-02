"""Writes a local safetensors file holding only some tensors of a Hugging Face checkpoint, fetched by HTTP byte range, so a
weight check can read a few layers of a 9-16 GB file without downloading it.

    python fetch_safetensors_subset.py --repo nvidia/Qwen3-8B-FP8 --rev <40-hex commit> --layers 0,9,27 --out subset.safetensors \\
        [--file split_files/text_encoders/x.safetensors]

Without --file every .safetensors at the revision's root is read. Keeps every tensor under model.layers.<n>. for the listed
layers (weights and their scale companions). Every range must come back as a 206 of exactly the length asked for, and the
written file is re-opened and checked against the remote headers.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from pathlib import Path

from safetensors import safe_open

TIMEOUT_S = 60
MAX_HEADER_BYTES = 100 << 20
MAX_TENSOR_BYTES = 4 << 30


def get(url: str, start: int, end: int) -> bytes:
    """Bytes start..end inclusive; refuses anything but a 206 of exactly that length."""
    if not 0 <= start <= end:
        raise ValueError(f"bad range {start}-{end} for {url}")
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        if resp.status != 206:
            raise RuntimeError(f"{url}: HTTP {resp.status} for a range request, expected 206")
        data = resp.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"{url}: got {len(data)} bytes for range {start}-{end}")
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True, help="the 40-hex commit to read")
    p.add_argument("--file", action="append", default=[])
    p.add_argument("--layers", default="0,9,27")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.rev):
        raise SystemExit(f"--rev must be a 40-hex commit, got {args.rev!r}")
    if not args.file:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{args.repo}/tree/{args.rev}", timeout=TIMEOUT_S) as resp:
            args.file = [f["path"] for f in json.loads(resp.read()) if f["path"].endswith(".safetensors")]
    prefixes = tuple(f"model.layers.{int(n)}." for n in args.layers.split(","))
    header, blobs, offset = {}, [], 0
    for path in args.file:
        url = f"https://huggingface.co/{args.repo}/resolve/{args.rev}/{path}"
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        if not 2 <= n <= MAX_HEADER_BYTES:
            raise RuntimeError(f"{path}: header length {n} is outside 2..{MAX_HEADER_BYTES}")
        h = json.loads(get(url, 8, 7 + n))
        for key, info in h.items():
            if key == "__metadata__" or not key.startswith(prefixes):
                continue
            a, b = info["data_offsets"]
            if not (isinstance(a, int) and isinstance(b, int) and 0 <= a <= b):
                raise RuntimeError(f"{path}: {key} has data offsets {a}..{b}")
            if b - a > MAX_TENSOR_BYTES:
                raise RuntimeError(f"{path}: {key} is {b - a} bytes, over the {MAX_TENSOR_BYTES} cap")
            data = get(url, 8 + n + a, 8 + n + b - 1) if b > a else b""
            header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    if not header:
        raise SystemExit(f"no tensor under {prefixes} in {args.file}")
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)
    with safe_open(str(out), framework="numpy") as check:
        if set(check.keys()) != set(header):
            raise RuntimeError(f"{out}: written names differ from the remote headers")
        for key, info in header.items():
            if list(check.get_slice(key).get_shape()) != list(info["shape"]):
                raise RuntimeError(f"{out}: {key} reads back with a different shape")
    print(f"{len(header)} tensors, {offset / 1e9:.2f} GB from {args.repo}@{args.rev}")


if __name__ == "__main__":
    main()
