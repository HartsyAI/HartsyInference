"""Independent CPU reference for the MAGI-2 expert parity test. Checks layer 2 and optionally samples every bank."""

import argparse
import hashlib
import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def decode(stream, index, base, projection, expert, head=15, layer=2):
    def read(suffix):
        entry = index[f"block.layers.{layer}.mlp.moe_mlp.{projection}.{suffix}"]
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        if suffix != "weight_codebook":
            if shape[0] != 4096 or (end - start) % 4096:
                raise ValueError(f"Invalid expert bank for {suffix}")
            stride = (end - start) // 4096
            start += (head * 256 + expert) * stride
            end = start + stride
            shape = shape[1:]
        stream.seek(base + start)
        dtype = {"F32": torch.float32, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn}[entry["dtype"]]
        return torch.frombuffer(bytearray(stream.read(end - start)), dtype=dtype).reshape(shape)

    return unpack(read("weight"), read("weight_codebook"), read("weight_s_rel"), read("weight_s_channel"))


@lru_cache(maxsize=8)
def grid_table(levels):
    scales = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(levels)
    byte = torch.arange(256)
    pairs = levels[torch.stack((byte & 15, byte >> 4), -1)]
    grid = (scales[:, None, None] * pairs).round().clamp(-127, 127).to(torch.int8)
    return grid.numpy().view(np.uint16).squeeze(-1)


def unpack(packed, levels, relative, channels, *, allow_zero=False):
    # Each FP8 scale and packed byte determine a pair of int8 values. Tabulate all combinations
    # once per codebook instead of expanding the entire scale matrix into int64 indices.
    if not relative.float().isfinite().all() or not levels.isfinite().all() or not channels.isfinite().all():
        raise ValueError("Non-finite quantization metadata")
    table = grid_table(tuple(levels.tolist()))
    codes = packed.view(torch.uint8).numpy().reshape(*relative.shape, 8)
    scales = relative.view(torch.uint8).numpy()[..., None]
    grid = torch.from_numpy(table[scales, codes].view(np.int8).reshape(len(packed), -1)).float()
    rows = channels.float().unsqueeze(1)

    # Apply the full orthogonal matrix independently of the engine's radix-4 butterflies.
    seed = torch.ones(4, 4) - 2 * torch.eye(4).flip(0)
    h16 = torch.kron(seed, seed)
    rotation = torch.kron(h16, h16) / 16
    dense = ((grid.reshape(-1, 256) @ rotation).reshape(grid.shape) * rows).bfloat16()
    if not dense.isfinite().all() or (not allow_zero and not dense.count_nonzero()):
        raise ValueError("Empty or non-finite expert matrix")
    return dense


def project(inputs, matrices):
    gate, up = (inputs @ matrices["W_gate_up"].T).float().chunk(2, dim=1)
    gate = gate.clamp(max=7)
    hidden = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)
    return hidden.bfloat16() @ matrices["W_down"].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-layers", action="store_true", help="Include BF16 hashes for one expert pair per routed layer")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(4, 512, generator=generator).bfloat16()
    with args.checkpoint.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header length")
        index = json.loads(stream.read(size))

        def expert_weights(expert):
            return {key: decode(stream, index, size + 8, key, expert) for key in ("W_gate_up", "W_down")}

        def router(suffix):
            entry = index["block.layers.2.mlp.moe_mlp.router." + suffix]
            start, end = entry["data_offsets"]
            length = (end - start) // 16
            stream.seek(size + 8 + end - length)
            return torch.frombuffer(bytearray(stream.read(length)), dtype=torch.float32)

        result = expert_weights(255)
        result["input"] = inputs
        result["output"] = project(inputs, result)
        rows = inputs[:2]
        scores = (rows.float() @ router("weight").reshape(256, 512).T).sigmoid()
        ids = (scores + router("expert_bias")).topk(8).indices
        weights = torch.nn.functional.normalize(scores.gather(1, ids), p=1, dim=1, eps=1e-12) * 5.16
        combined = torch.zeros_like(rows, dtype=torch.float32)
        for expert in ids.unique(sorted=True).tolist():
            tokens, slots = torch.where(ids == expert)
            projected = project(rows[tokens], expert_weights(expert))
            combined.index_add_(0, tokens, projected.float() * weights[tokens, slots, None])
        result["ids"] = ids.int()
        result["weights"] = weights
        result["combined"] = combined.bfloat16()
        if args.all_layers:
            digests = []
            for layer in range(2, 38):
                for key in ("W_gate_up", "W_down"):
                    matrix = decode(stream, index, size + 8, key, expert=255, head=15, layer=layer)
                    digests.append(list(hashlib.sha256(matrix.view(torch.uint8).numpy().tobytes()).digest()))
            result["bank_sha256"] = torch.tensor(digests, dtype=torch.uint8)
    save_file(result, str(args.output))


if __name__ == "__main__":
    main()
