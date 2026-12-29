"""Independent CPU reference for the MAGI-2 expert parity test. Reads only layer 2, head 15, expert 255."""

import argparse
import json
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file


def decode(stream, index, base, projection):
    def read(suffix):
        entry = index[f"block.layers.2.mlp.moe_mlp.{projection}.{suffix}"]
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        if suffix != "weight_codebook":
            if shape[0] != 4096 or (end - start) % 4096:
                raise ValueError(f"Invalid expert bank for {suffix}")
            start = end - (end - start) // 4096
            shape = shape[1:]
        stream.seek(base + start)
        dtype = {"F32": torch.float32, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn}[entry["dtype"]]
        return torch.frombuffer(bytearray(stream.read(end - start)), dtype=dtype).reshape(shape)

    packed = read("weight").view(torch.uint8)
    levels = read("weight_codebook")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).long()
    scales = read("weight_s_rel").float().repeat_interleave(16, dim=-1)
    rows = read("weight_s_channel").float().unsqueeze(1)
    grid = (levels[codes] * scales).round().clamp(-127, 127)

    # Apply the full orthogonal matrix independently of the engine's radix-4 butterflies.
    seed = torch.ones(4, 4) - 2 * torch.eye(4).flip(0)
    h16 = torch.kron(seed, seed)
    rotation = torch.kron(h16, h16) / 16
    dense = ((grid.reshape(-1, 256) @ rotation).reshape(grid.shape) * rows).bfloat16()
    if not dense.isfinite().all() or not dense.count_nonzero():
        raise ValueError(f"Empty or non-finite expert matrix {projection}")
    return dense


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.checkpoint.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header length")
        index = json.loads(stream.read(size))
        result = {key: decode(stream, index, size + 8, key) for key in ("W_gate_up", "W_down")}
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(4, 512, generator=generator).bfloat16()
    gate, up = (inputs @ result["W_gate_up"].T).float().chunk(2, dim=1)
    gate = gate.clamp(max=7)
    hidden = gate * torch.sigmoid(1.702 * gate) * (up.clamp(-7, 7) + 1)
    result["input"] = inputs
    result["output"] = hidden.bfloat16() @ result["W_down"].T
    save_file(result, str(args.output))


if __name__ == "__main__":
    main()
