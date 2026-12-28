"""Dump the first Ling-3.3-flash layer on CPU, using pinned upstream PyTorch functions.

Provide a local first shard (or its complete layer 0 plus --embedding-rows), upstream sources
and an empty output directory. This reference does not import the model's GPU kernels.
"""

import __future__
import argparse
import ast
from functools import lru_cache
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

# Pinned, LF-normalized sources linked in docs/Research/LING_33_FLASH_ARCHITECTURE.md.
LING = "modeling_bailing_moe_v3_3.py"
PINS = {
    LING: "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2",
    "naive.py": "60a32285d4b67068ff633b48bbe8ab31028066d24f00d27e12199a88fc73f016",
    "gate.py": "f169735a505a3332a5ebc9b8d1a20cda0c9243d2933e9ed2427dea816d482483",
}
IDS = [678, 7706, 300, 11406, 341]


@lru_cache(maxsize=32)
def upstream(folder, filename, function, owner=None):
    """Load only the reviewed function definitions, skipping optional Triton and CUDA imports."""
    source = (folder / filename).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != PINS[filename]:
        raise ValueError(f"{filename} does not match the pinned source")
    root = ast.parse(source)
    if owner:
        root = next(node for node in root.body if isinstance(node, ast.ClassDef) and node.name == owner)
    node = next(node for node in root.body if isinstance(node, ast.FunctionDef) and node.name == function)
    node.decorator_list = []  # No GPU or transformers wrappers in a CPU reference.
    scope = {"torch": torch, "F": F}
    code = compile(ast.Module([node], type_ignores=[]), filename, "exec", flags=__future__.annotations.compiler_flag)
    exec(code, scope)
    return scope[function]


def projections(path, prefix):
    values = {}
    with safe_open(path, framework="pt", device="cpu") as model:
        keys = set(model.keys())
        for key in sorted(keys):
            if not key.startswith(prefix) or key.endswith("_scale_inv"):
                continue
            matrix = model.get_tensor(key).float()
            if key + "_scale_inv" in keys:
                scale = model.get_tensor(key + "_scale_inv").float()
                if not matrix.size(0) % 128 and not matrix.size(1) % 128:
                    matrix.view(scale.size(0), 128, scale.size(1), 128).mul_(scale[:, None, :, None])
                else:
                    blocks = scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
                    matrix.mul_(blocks[:matrix.size(0), :matrix.size(1)])
            values[key.removeprefix(prefix)] = matrix
    return values


def load(shard, embedding_rows):
    prefix = "model.layers.0."
    with safe_open(shard, framework="pt", device="cpu") as model:
        if embedding_rows:
            rows = torch.frombuffer(bytearray(embedding_rows.read_bytes()), dtype=torch.bfloat16)
        else:
            rows = torch.stack([model.get_slice("model.word_embeddings.weight")[i] for i in IDS])
    weights = projections(shard, prefix)
    return rows.float().view(1, len(IDS), 4096), weights


def make_block(sources, weights, tokens):
    rms = upstream(sources, LING, "forward", "BailingMoeV3RMSNorm")
    mlp = upstream(sources, LING, "forward", "BailingMoeV3MLP")
    gate = upstream(sources, "gate.py", "naive_kda_lowerbound_gate")
    recurrent = upstream(sources, "naive.py", "naive_recurrent_kda")

    def linear(key):
        return lambda x: F.linear(x, weights[key + ".weight"])

    def norm(key, x):
        return rms(SimpleNamespace(variance_epsilon=1e-6, weight=weights[key + ".weight"]), x)

    def attention(x):
        def project(key):
            return linear("attention." + key + "_proj")(x)

        def qkv(key):
            taps = weights["attention." + key + "_conv1d.weight"]
            conv = F.conv1d(project(key).transpose(1, 2), taps, padding=3, groups=8192)
            y = F.silu(conv[:, :, :tokens].transpose(1, 2)).reshape(1, tokens, 64, 128)
            return y if key == "v" else y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)

        decay = gate(project("f").view(1, tokens, 64, 128), weights["attention.A_log"], weights["attention.dt_bias"])
        out, _ = recurrent(qkv("q"), qkv("k"), qkv("v"), decay, project("b").sigmoid())
        out = norm("attention.o_norm", out) * project("g").view_as(out).sigmoid()
        return linear("attention.o_proj")(out.view(1, tokens, 8192))

    def dense(x):
        op = SimpleNamespace(
            act_fn=F.silu, swiglu_limit=None, config=SimpleNamespace(use_power_adaptive_activation=False),
            gate_proj=linear("mlp.gate_proj"), up_proj=linear("mlp.up_proj"), down_proj=linear("mlp.down_proj"),
        )
        return mlp(op, x)

    return norm, attention, dense


@torch.no_grad()
def main(args):
    torch.set_num_threads(2)
    inputs, weights = load(args.shard, args.embedding_rows)
    norm, attention, dense = make_block(args.sources, weights, len(IDS))
    for _ in range(3):
        start = time.perf_counter()
        hidden = inputs + attention(norm("input_layernorm", inputs))
        outputs = hidden + dense(norm("post_attention_layernorm", hidden))
        print(f"Layer 0 CPU {(time.perf_counter() - start) * 1000:.2f} ms")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in [("input.f32", inputs), ("reference.f32", outputs)]:
        data = value.contiguous().numpy().tobytes()
        with (args.out / name).open("xb") as file:
            file.write(data)
        print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--embedding-rows", type=Path, help="Five raw BF16 rows in IDS order for a layer-only shard.")
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
