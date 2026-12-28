"""Run Ling's 72-layer PyTorch text reference on BOS. Reads local per-layer tensor subsets only."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch.nn import functional as F

from dense_layer import LING, make_block, projections, upstream
from sparse import make_router, make_sparse


def block(sources, x, config, i, resolve):
    prefix = f"model.layers.{i}."
    weights = projections(resolve(f"layer-{i:02}", i, None), prefix)
    norm, attention, dense = make_block(sources, weights, 1)
    normalized = norm("input_layernorm", x)
    if config["layer_group_size"][i] == 1:
        x = x + attention(normalized)
    else:
        mla = {k.removeprefix("attention."): v for k, v in weights.items() if k.startswith("attention.")}
        index, forward, layer, _ = make_sparse(sources, mla)
        index.budget = 512
        phase = torch.zeros(1, 1, 64)
        result, _, _ = forward(layer, normalized, (phase.cos(), phase.sin()), attention_mask=None)
        x = x + result
    row = norm("post_attention_layernorm", x)
    if i < config["first_k_dense_replace"]:
        return x + dense(row), []

    route = make_router(sources, weights, "mlp.gate.")
    ids, probs, _ = route(row)
    selected = ids[0].tolist()
    experts = projections(resolve(f"routed-{i:02}", i, selected), prefix + "mlp.experts.")
    mlp = upstream(sources, LING, "forward", "BailingMoeV3MLP")
    combine = upstream(sources, LING, "moe_infer", "BailingMoeV3SparseMoeBlock")

    def expert(pool, label, limit):
        def linear(name):
            return lambda value: F.linear(value, pool[f"{label}.{name}_proj.weight"])

        op = SimpleNamespace(
            act_fn=F.silu, swiglu_limit=limit or None, config=SimpleNamespace(use_power_adaptive_activation=False),
            gate_proj=linear("gate"), up_proj=linear("up"), down_proj=linear("down"),
        )
        return lambda value: mlp(op, value)

    bank = [None] * 512
    for number in selected:
        bank[number] = expert(experts, number, config["expert_swiglu_limit_list"][i])
    shared = expert(weights, "mlp.shared_experts", config["share_expert_swiglu_limit_list"][i])
    delta = combine(SimpleNamespace(experts=bank), row[0], ids, probs) + shared(row[0])
    return x + delta, selected


@torch.no_grad()
def run(sources, resolve, out):
    torch.set_num_threads(2)
    config = json.loads((sources / "config.json").read_bytes())["text_config"]
    start = time.perf_counter()
    with safe_open(resolve("input", None, None), framework="pt", device="cpu") as model:
        x = model.get_slice("model.word_embeddings.weight")[156891].float().view(1, 1, 4096)
    routes = {}
    for i in range(config["num_hidden_layers"]):
        x, routes[i] = block(sources, x, config, i, resolve)
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite hidden state after layer {i}")
        print(f"Layer {i}, {time.perf_counter() - start:.2f}s, {x.flatten()[:3].tolist()}, {routes[i]}", flush=True)
    with safe_open(resolve("output", None, None), framework="pt", device="cpu") as model:
        rms = upstream(sources, LING, "forward", "BailingMoeV3RMSNorm")
        norm = SimpleNamespace(variance_epsilon=1e-6, weight=model.get_tensor("model.norm.weight").float())
        x = rms(norm, x).view(4096)
        weight = model.get_slice("lm_head.weight")
        scores = [F.linear(x, weight[i:i + 2048].float()) for i in range(0, config["vocab_size"], 2048)]
        logits = torch.cat(scores)
    elapsed = time.perf_counter() - start
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    print(f"BOS elapsed {elapsed:.3f}s. Top ten tokens and logits", logits.topk(10), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "bos.f32").open("xb") as file:
        file.write(logits.contiguous().numpy().tobytes())
    with (out / "routes.json").open("x") as file:
        json.dump(routes, file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--tensors", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.sources, lambda name, i, selected: args.tensors / (name + ".safetensors"), args.out)
