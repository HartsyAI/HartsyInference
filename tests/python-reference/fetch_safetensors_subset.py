"""Writes a local safetensors file holding only some tensors of a Hugging Face checkpoint, fetched by HTTP byte range, so a
weight check can read a few layers of a 9-16 GB file without downloading it.

    python fetch_safetensors_subset.py --repo Qwen/Qwen3-8B-FP8 --rev <sha> --layers 0,9,27 --out subset.safetensors \\
        [--file split_files/text_encoders/x.safetensors]

Without --file every .safetensors at the revision's root is read. Keeps every tensor under model.layers.<n>. for the listed
layers (weights and their scale companions).
"""
from __future__ import annotations

import argparse
import json
import struct
import urllib.request


def get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    return urllib.request.urlopen(req).read()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--rev", required=True)
    p.add_argument("--file", action="append", default=[])
    p.add_argument("--layers", default="0,9,27")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    files = args.file or [f["path"] for f in json.loads(urllib.request.urlopen(
        f"https://huggingface.co/api/models/{args.repo}/tree/{args.rev}").read()) if f["path"].endswith(".safetensors")]
    prefixes = tuple(f"model.layers.{n}." for n in args.layers.split(","))
    header, blobs, offset = {}, [], 0
    for path in files:
        url = f"https://huggingface.co/{args.repo}/resolve/{args.rev}/{path}"
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        h = json.loads(get(url, 8, 7 + n))
        for key, info in h.items():
            if key == "__metadata__" or not key.startswith(prefixes):
                continue
            a, b = info["data_offsets"]
            data = get(url, 8 + n + a, 8 + n + b - 1) if b > a else b""
            header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for blob in blobs:
            f.write(blob)
    print(f"{len(header)} tensors, {offset / 1e9:.2f} GB from {args.repo}@{args.rev}")


if __name__ == "__main__":
    main()
