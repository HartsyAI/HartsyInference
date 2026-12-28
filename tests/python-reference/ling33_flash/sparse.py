"""CPU reference for the released Ling layer-7 attention and layer-4 gate on thirteen rows."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from dense_layer import LING, upstream


@torch.no_grad()
def main(args):
    torch.set_num_threads(2)
    projection = "model.layers.7.attention."
    routing = "model.layers.4.mlp.gate."
    weights = {}
    with safe_open(args.shard, framework="pt", device="cpu") as model:
        keys = set(model.keys())
        for key in keys:
            if not key.startswith((projection, routing)) or key.endswith("_scale_inv"):
                continue
            matrix = model.get_tensor(key).float()
            if key + "_scale_inv" in keys:
                scale = model.get_tensor(key + "_scale_inv").float()
                matrix *= scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:matrix.size(0), :matrix.size(1)]
            weights[key.removeprefix(projection)] = matrix

    def function(name, cls=None):
        result = upstream(args.sources, LING, name, cls)
        if cls:
            result.__globals__["apply_rotary_pos_emb_interleave"] = function("apply_rotary_pos_emb_interleave")
        return result

    def linear(name):
        return lambda x: F.linear(x, weights[name + ".weight"])

    def norm(name):
        return lambda x: F.rms_norm(x, [x.size(-1)], weights[name + ".weight"], eps=1e-6)

    class Indexer:
        _pool = function("_pool", "BailingCSAIndexer")
        _rotate = function("_rotate", "BailingCSAIndexer")
        cache_features = function("cache_features", "BailingCSAIndexer")
        __call__ = function("forward", "BailingCSAIndexer")

    index = Indexer()
    index.ratio, index.heads, index.dim, index.rotary_dim, index.interleave = 4, 32, 128, 64, True
    index.wq_b = linear("indexer.wq_b")
    index.wk = linear("indexer.wk")
    index.weights_proj = linear("indexer.weights_proj")
    index.wk_gate = linear("indexer.wk_gate")
    index.wk_gate_ape = weights["indexer.wk_gate_ape"]
    index.k_norm = lambda x: F.layer_norm(x, [128], weights["indexer.k_norm.weight"], weights["indexer.k_norm.bias"], 1e-6)
    layer = SimpleNamespace(
        config=SimpleNamespace(rope_interleave=True), qk_head_dim=192, qk_nope_head_dim=128, qk_rope_head_dim=64,
        v_head_dim=128, q_lora_rank=1536, kv_lora_rank=512, q_a_layernorm=norm("q_a_layernorm"),
        q_a_proj=linear("q_a_proj"), q_b_proj=linear("q_b_proj"), kv_a_layernorm=norm("kv_a_layernorm"),
        kv_a_proj_with_mqa=linear("kv_a_proj_with_mqa"), indexer=index, w_kc=weights["w_kc"], w_vc=weights["w_vc"],
        scaling=192 ** -0.5, g_proj=linear("g_proj"), gated_attention_proj_granularity_type="head_wise", dense=linear("dense"),
    )
    forward = function("forward", "BailingMoeV3MultiLatentAttention")

    class Router:
        group_limited_topk = function("group_limited_topk", "BailingMoeV3Gate")
        __call__ = function("forward", "BailingMoeV3Gate")
        n_group, topk_group, num_experts, top_k, routed_scaling_factor = 8, 4, 512, 8, 2.5
        weight, expert_bias = weights[routing + "weight"], weights[routing + "expert_bias"]

    data = torch.frombuffer(bytearray(args.inputs.read_bytes()), dtype=torch.float32).view(1, 5, 4096)
    x = data.repeat(1, 3, 1)[:, :13]
    phase = torch.arange(13).float().view(-1, 1) * (20000000.0 ** (-torch.arange(0, 64, 2).float() / 64))
    phase = phase.repeat(1, 2).unsqueeze(0)
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name, tensor):
        with (args.out / name).open("xb") as file:
            file.write(tensor.contiguous().numpy().tobytes())

    save("sparse-input.f32", x)
    for budget in [512, 1]:
        index.budget = budget
        start = time.perf_counter()
        result, _, _ = forward(layer, x, (phase.cos(), phase.sin()), attention_mask=None)
        print(f"MLA, budget {budget} blocks, {(time.perf_counter() - start) * 1000:.2f} ms", result[0, -1, :5])
        save(f"attention-{budget}.f32", result)
    start = time.perf_counter()
    ids, probs, _ = Router()(x)
    print(f"Routing {(time.perf_counter() - start) * 1000:.2f} ms", ids[0], probs[0])
    sorted_ids, order = ids.sort(dim=-1)
    save("ids.i32", sorted_ids.int())
    save("routing.f32", probs.gather(1, order).float())

    # Only the first token's eight selected experts are needed for this isolated FFN test.
    mlp = function("forward", "BailingMoeV3MLP")
    combine = function("moe_infer", "BailingMoeV3SparseMoeBlock")
    with safe_open(args.experts, framework="pt", device="cpu") as model:
        def expert(owner):
            def matrix(name):
                key = f"model.layers.4.mlp.{owner}.{name}_proj.weight"
                value = model.get_tensor(key).float()
                scale = model.get_tensor(key + "_scale_inv").float()
                value.view(scale.size(0), 128, scale.size(1), 128).mul_(scale[:, None, :, None])
                return lambda v: F.linear(v, value)

            op = SimpleNamespace(
                act_fn=F.silu, swiglu_limit=None, config=SimpleNamespace(use_power_adaptive_activation=False),
                gate_proj=matrix("gate"), up_proj=matrix("up"), down_proj=matrix("down"),
            )
            return lambda row: mlp(op, row)

        bank = [None] * 512
        for index in ids[0].tolist():
            bank[index] = expert(f"experts.{index}")
        shared = expert("shared_experts")
        start = time.perf_counter()
        result = combine(SimpleNamespace(experts=bank), x[0, :1], ids[:1], probs[:1]) + shared(x[0, :1])
        print(f"Resident FFN {(time.perf_counter() - start) * 1000:.2f} ms", result[0, :5])
        save("experts.f32", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--experts", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
