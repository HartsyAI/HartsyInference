"""CPU reference for the complete layer 2 MAGI-2 feed-forward branch, one token per modality."""

import argparse
import json
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file

from magi2_expert import decode, project, unpack


def reader(stream, index, base, prefix):
    def read(name):
        item = index[prefix + name]
        start, end = item["data_offsets"]
        stream.seek(base + start)
        dtype = {"F32": torch.float32, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn}[item["dtype"]]
        return torch.frombuffer(bytearray(stream.read(end - start)), dtype=dtype).reshape(item["shape"])

    def dense(name):
        q = read(name + ".weight")
        book = read(name + ".weight_codebook")
        scales = read(name + ".weight_s_rel")
        rows = read(name + ".weight_s_channel")
        # A dense chunk can be zero, e.g. the final block's text up projection.
        return torch.cat([unpack(q[i:i+256], book, scales[i:i+256], rows[i:i+256], allow_zero=True)
                          for i in range(0, len(q), 256)])

    return read, dense


def evaluate(stream, index, base, layer=2, inputs=None):
    read, dense = reader(stream, index, base, f"block.layers.{layer}.mlp.")
    if inputs is None:
        inputs = torch.randn(3, 6144, generator=torch.Generator().manual_seed(42)).bfloat16()
    norm = inputs.float() * torch.rsqrt(inputs.float().square().mean(-1, keepdim=True) + 1e-6)
    x = (norm * read("pre_norm.weight").reshape(3, 6144)).bfloat16()
    split = (x @ dense("split_linear").T).reshape(3, 16, 512)
    gate = read("moe_mlp.router.weight").reshape(16, 256, 512)
    bias = read("moe_mlp.router.expert_bias").reshape(16, 1, 256)
    scores = torch.einsum("shd,hed->hse", split.float(), gate).sigmoid()
    ids = (scores + bias).topk(8).indices
    weights = torch.nn.functional.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * 5.16
    heads = torch.zeros_like(split, dtype=torch.float32)
    for h in range(16):
        for expert in ids[h].unique(sorted=True).tolist():
            selected = {k: decode(stream, index, base, k, expert, h, layer) for k in ("W_gate_up", "W_down")}
            tokens, slots = torch.where(ids[h] == expert)
            y = project(split[tokens, h], selected)
            heads[:, h].index_add_(0, tokens, y.float() * weights[h, tokens, slots, None])
    heads = heads.bfloat16().flatten(1)
    routed = heads @ dense("merge_linear").T
    shared = project(x, {"W_gate_up": dense("shared_gate_up_proj"), "W_down": dense("shared_down_proj")})
    up = dense("modality_gate_up_proj").chunk(3)
    down = dense("modality_down_proj").chunk(3)
    specific = torch.cat([project(x[i:i+1], {"W_gate_up": up[i], "W_down": down[i]}) for i in range(3)])
    return {"input": inputs, "normalized": x, "split": split.flatten(1), "ids": ids.int(), "heads": heads,
            "routed": routed, "shared": shared, "specific": specific, "output": routed + (shared + specific)}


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
        result = evaluate(stream, json.loads(stream.read(size)), size + 8)
    save_file(result, str(args.output))


if __name__ == "__main__":
    main()
