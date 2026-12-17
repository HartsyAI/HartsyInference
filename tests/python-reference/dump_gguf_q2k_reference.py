"""gguf-py's Q2_K decode of unsloth's MiniMax-H3 FL2VA Q2_K GGUF, for GgufQ2KReferenceParityTests.

Reads the GGUF header and the Q2_K weights of the chosen DiT blocks by HTTP range (no full download), decodes them with
gguf-py's gguf.quants.dequantize, and writes per tensor <out>/<name>.q2k (raw blocks) and <name>.ref.f32 (little-endian
F32). It also writes synthetic.q2k / synthetic.ref.f32 (4,096 random blocks with finite scales, edge scales first;
gguf-py has no Q2_K quantizer), prints the hex and SHA-256 that GgufQ2KReferenceParityTests pins, and with --q4k compares
each weight with the Q4_K sibling's. Run it in a throwaway container, never on the host Python:

    docker run --rm -v <this folder>:/s:ro -v <out folder>:/o python:3.12-slim sh -c \\
        "pip install -q gguf==0.17.1 numpy && python -I /s/dump_gguf_q2k_reference.py --out /o --q4k"

Then decode the same bytes with the engine (GPU hidden) and compare bit for bit:

    GGUF_Q2K_REF_DIR=<out folder> dotnet test tests/HartsyInference.ModelAssets.Tests \\
        --filter FullyQualifiedName~GgufQ2KReferenceParityTests
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import urllib.request

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize

REPO = "https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve"
REVISION = "babc040eff0084465460ead58fdb8ec44296f8dd"
Q2K_FILE = "minimax_h3_fl2va_pruned-Q2_K.gguf"  # sha256 696866a3c98ea0bb7e96b8a273aafb7c588ca8e6fb669303956eb270cedb68aa
Q4K_FILE = "minimax_h3_fl2va_pruned-Q4_K.gguf"  # sha256 dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10
HEADER_BYTES = 32 * 1024 * 1024
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def fetch(url: str, start: int, length: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if len(data) != length:
        raise IOError(f"{url}: asked for {length} bytes at {start}, got {len(data)}")
    return data


def tensor_table(url: str) -> tuple[dict[str, tuple[list[int], int, int]], int]:
    """Name -> (dims, ggml type, offset from the data section), and the data section's file offset."""
    head = fetch(url, 0, HEADER_BYTES)
    pos = 0

    def read(fmt: str):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, head, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return value

    def read_string() -> str:
        nonlocal pos
        length = read("Q")
        text = head[pos:pos + length].decode("utf-8")
        pos += length
        return text

    def read_value(kind: int):
        if kind in SCALARS:
            return read(SCALARS[kind])
        if kind == 8:
            return read_string()
        element = read("I")
        return [read_value(element) for _ in range(read("Q"))]

    if head[:4] != b"GGUF":
        raise ValueError(f"{url} is not a GGUF file")
    pos = 4
    read("I")
    tensor_count, kv_count = read("Q"), read("Q")
    metadata = {}
    for _ in range(kv_count):
        key = read_string()
        metadata[key] = read_value(read("I"))
    tensors = {}
    for _ in range(tensor_count):
        name = read_string()
        dims = [read("Q") for _ in range(read("I"))]
        tensors[name] = (dims, read("I"), read("Q"))
    alignment = metadata.get("general.alignment", 32)
    return tensors, (pos + alignment - 1) // alignment * alignment


def read_weight(url: str, table, data_start: int, name: str) -> tuple[bytes, np.ndarray]:
    dims, kind, offset = table[name]
    quant = GGMLQuantizationType(kind)
    block_elements, block_bytes = GGML_QUANT_SIZES[quant]
    raw = fetch(url, data_start + offset, int(np.prod(dims)) // block_elements * block_bytes)
    return raw, dequantize(np.frombuffer(raw, np.uint8), quant).astype(np.float32).ravel()


def synthetic_blocks(count: int = 4096, seed: int = 1234) -> bytes:
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(count, 84), dtype=np.uint8)
    d = (rng.standard_normal(count) * 0.01).astype(np.float16)
    dmin = (rng.standard_normal(count) * 0.01).astype(np.float16)
    d[0], d[1], d[2] = 0, np.float16(6e-8), np.float16(60000)
    dmin[3], dmin[4] = np.float16(-6e-8), np.float16(-60000)
    blocks[:, 80:82] = d.view(np.uint8).reshape(count, 2)
    blocks[:, 82:84] = dmin.view(np.uint8).reshape(count, 2)
    return blocks.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks", default="0,25", help="DiT block indices whose Q2_K weights to dump")
    parser.add_argument("--q4k", action="store_true", help="also compare each weight with the Q4_K sibling's")
    args = parser.parse_args()

    q2k_url = f"{REPO}/{REVISION}/{Q2K_FILE}"
    table, data_start = tensor_table(q2k_url)
    names = [n for n, (_, kind, _) in table.items() if kind == GGMLQuantizationType.Q2_K
             and n.split(".")[0] == "blocks" and n.split(".")[1] in args.blocks.split(",")]
    decoded = {}
    for name in names:
        raw, values = read_weight(q2k_url, table, data_start, name)
        open(f"{args.out}/{name}.q2k", "wb").write(raw)
        values.astype("<f4").tofile(f"{args.out}/{name}.ref.f32")
        decoded[name] = values
        print(f"{name}: {values.size} values")

    synthetic = synthetic_blocks()
    synthetic_values = dequantize(np.frombuffer(synthetic, np.uint8), GGMLQuantizationType.Q2_K).astype("<f4")
    open(f"{args.out}/synthetic.q2k", "wb").write(synthetic)
    synthetic_values.tofile(f"{args.out}/synthetic.ref.f32")

    # The pin: the first two blocks of blocks.0.attn.out_proj.weight, then the five edge-scale synthetic blocks.
    real, _ = read_weight(q2k_url, table, data_start, "blocks.0.attn.out_proj.weight")
    pinned = real[:2 * 84] + synthetic[:5 * 84]
    pinned_values = dequantize(np.frombuffer(pinned, np.uint8), GGMLQuantizationType.Q2_K).astype("<f4")
    print("pinned blocks hex:", pinned.hex())
    print("pinned reference sha256:", hashlib.sha256(pinned_values.tobytes()).hexdigest())

    if args.q4k:
        q4k_url = f"{REPO}/{REVISION}/{Q4K_FILE}"
        q4k_table, q4k_start = tensor_table(q4k_url)
        print("| tensor | rel RMS (Q2_K - Q4_K) / Q4_K | RMS Q2_K | RMS Q4_K | cosine |")
        print("|---|---:|---:|---:|---:|")
        for name, values in decoded.items():
            w2 = values.astype(np.float64)
            w4 = read_weight(q4k_url, q4k_table, q4k_start, name)[1].astype(np.float64)
            relative = np.sqrt(np.mean((w2 - w4) ** 2) / np.mean(w4 ** 2))
            cosine = w2 @ w4 / np.linalg.norm(w2) / np.linalg.norm(w4)
            print(f"| {name} | {relative:.3f} | {np.sqrt(np.mean(w2 ** 2)):.4f} | {np.sqrt(np.mean(w4 ** 2)):.4f} "
                  f"| {cosine:.4f} |")


if __name__ == "__main__":
    main()
