"""Small multimodal CPU trace for the MAGI-2 W4A8 transformer. One row per modality."""
import argparse
import json
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file

from magi2_moe import evaluate, reader


def norm(x):
    return x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)


def rope(coords):
    order, thw, sizes, refs = coords.split([1, 3, 3, 3], -1)
    center = (sizes - 1) / 2
    center[:, 0] = 0
    scale = torch.where((sizes == 1) & (refs == 1), 1., (refs - 1) / (sizes - 1))
    positions = torch.cat([order, (thw - center) * scale], 1)
    angles = positions.unsqueeze(-1) / (10000 ** (torch.arange(12).float() / 12))
    return angles.flatten(1)[:, None]


def grouped(x, w, groups):
    if groups == 3:
        return torch.cat([row @ matrix.T for row, matrix in zip(x.chunk(3), w.chunk(3))])
    return x @ w.T


def mix(states, read, name, groups, branch):
    h = grouped(norm(states.flatten(1)), read(name + ".proj.weight"), groups) + read(name + ".bias")
    pre, post, matrix = h.split([4, 4, 16], -1)
    m = matrix.view(-1, 4, 4).softmax(-1) + 1e-12
    for _ in range(20):
        for axis in (-2, -1):
            m = m / (m.sum(axis, keepdim=True) + 1e-12)
    x = (pre.sigmoid().bfloat16().float()[:, None] @ states.float()).squeeze(1)
    y = branch(x.bfloat16())
    return (m.bfloat16().float() @ states.float()
            + (2 * post.sigmoid()).bfloat16().float()[:, :, None] * y.float()[:, None]).bfloat16()


def attention(x, angles, read, dense, groups):
    x = (norm(x) * read("attention.pre_norm.weight").view(-1, 6144)).bfloat16()
    gates = grouped(x.float(), read("attention.linear_g.weight"), groups).sigmoid()
    q, k, v = grouped(x, dense("attention.linear_qkv"), groups).view(3, 80, 128).split([64, 8, 8], 1)

    def rotate(t, name):
        t = norm(t) * read("attention." + name + "_norm.weight").view(-1, 1, 128)
        a, b, rest = t.split([48, 48, 32], -1)
        return torch.cat([a * angles.cos() - b * angles.sin(),
                          b * angles.cos() + a * angles.sin(), rest], -1).bfloat16().float()

    scores = torch.einsum("thd,shd->ths", rotate(q, "q"), rotate(k, "k").repeat_interleave(8, 1)) / 128**0.5
    sinks = read("attention.sinks")
    out = torch.einsum("ths,shd->thd", scores.softmax(-1), v.float().repeat_interleave(8, 1)).bfloat16()
    mass = (scores.logsumexp(-1) - sinks).sigmoid()
    y = (out.float() * mass[..., None]).bfloat16()
    return grouped((y.float() * gates[..., None]).flatten(1).bfloat16(), dense("attention.linear_proj"), groups)


def forward(stream, index, base):
    read, _ = reader(stream, index, base, "")
    torch.manual_seed(15)
    data = dict(latents=torch.randn(3, 64), text=torch.randn(1, 5120), time=torch.randn(3, 64),
                coords=torch.tensor([[1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
                                     [2, 1, 1, 0, 3, 4, 4, 5, 7, 7],
                                     [3, 1, 0, 0, 4, 1, 1, 8, 1, 1]], dtype=torch.float32))
    # Original order text, video, audio. Inside the stack use stable modality order.
    angles = rope(data["coords"])[[1, 2, 0]]
    states = []
    for name, row in zip(("video", "audio", "text"), (data["latents"][1, :48], data["latents"][2], data["text"][0])):
        key = "pre_adapter." + name + "_embedder."
        states.append(row @ read(key + "weight").T + read(key + "bias"))
    s = torch.stack(states).bfloat16()
    s[:, :64] = data["time"][[1, 2, 0]]
    s = s.view(3, 4, 6144)
    data["embedded"] = s
    for i in range(40):
        read, dense = reader(stream, index, base, f"block.layers.{i}.")
        groups = 1 if 2 <= i <= 37 else 3
        s = mix(s, read, "mhc_attn", groups, lambda x: attention(x, angles, read, dense, groups))
        data[f"attention.{i}"] = s

        def mlp(x):
            if groups == 1:
                return evaluate(stream, index, base, i, x)["output"]
            x = (norm(x) * read("mlp.pre_norm.weight").view(3, -1)).bfloat16()
            gate, up = grouped(x, dense("mlp.gate_up_proj"), groups).float().chunk(2, -1)
            gate = gate.clamp(max=7)
            y = gate * (1.702 * gate).sigmoid() * (up.clamp(-7, 7) + 1)
            return grouped(y.bfloat16(), dense("mlp.down_proj"), groups)

        s = mix(s, read, "mhc_mlp", groups, mlp)
        data[f"layer.{i}"] = s
        if not torch.isfinite(s).all():
            raise ValueError(f"Non-finite residual after block {i}")
        print(i, s.float().norm().item(), flush=True)
    read, _ = reader(stream, index, base, "post_adapter.")
    out = torch.zeros(3, 64)
    for i, name in enumerate(("video", "audio")):
        w = read("final_linear_" + name + ".weight")
        out[i + 1, :len(w)] = norm(s[i].flatten()) @ w.T
    data["output"] = out
    return data


if __name__ == "__main__":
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
        trace = forward(stream, json.loads(stream.read(size)), size + 8)
    save_file(trace, str(args.output))
