#!/usr/bin/env python3
"""Builds a tiny Ergo checkpoint in Amazon's native layout (BF16 repo layout and MXFP4 repo layout) and the reference outputs of transformers' ErgoForCausalLM on it.

Needs transformers at the pinned commit with `models/ergo` (b5345886ab5aeb7e58397a928ca225633a2f4b0c), torch, safetensors and numpy; see README.md.

  python make_tiny.py --out <dir>

Writes <dir>/bf16 and <dir>/mxfp4 (config.json, model.safetensors.index.json, two shards each) and <dir>/reference/{f32,bf16}/ (.npy dumps) with meta.json.

The expert matrices are generated as random E2M1 nibbles with E8M0 scales, so their values are exactly representable in BF16 and the BF16 and MXFP4 checkpoints hold the same
numbers. Every other matrix is rounded to BF16 once. The "f32" reference runs the model in float32 on those values (what the engine computes with widened weights);
the "bf16" reference runs it as the released BF16 checkpoint runs (matrices BF16, norms/router/gates/embedding float32) for the rounding-boundary comparison.
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import ErgoConfig, ErgoForCausalLM

SEED = 20261203
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
    "first_dense_intermediate_size": 128,
    "global_attention_every_n_layers": 4, "global_attention_scale": None,
    "head_dim": 16, "hidden_size": 64, "intermediate_size": 96,
    "local_attention_window": 8, "max_position_embeddings": 512,
    "model_flavor": "tiny", "model_type": "ergo",
    "moe_expert_output_rms_norm": True, "moe_intermediate_size": 96, "moe_latent_size": 0,
    "moe_load_balance_strategy": "deepseek", "moe_routed_scaling_factor": 2.0, "moe_routing_method": "sigmoid_topk",
    "num_attention_heads": 4, "num_dense_blocks": 1, "num_experts": 8, "num_experts_per_tok": 3,
    "num_hidden_layers": 8, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-12, "rope_theta": 10000.0,
    "shared_intermediate_size": 160, "source_tp_size": 1, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "vocab_size": 352,
}

PROMPT_LENGTH = 16
PREFILL = 6


def to_bf16_exact(t):
    return t.to(torch.bfloat16).to(torch.float32)


def random_packed(gen, experts, out_features, in_features, zero_expert=None):
    """Random E2M1 nibbles and E8M0 scales for `experts` matrices [out, in]; returns (packed U8 [E,out,in/2], scales U8 [E,out,in/32], dequantized float32 [E,out,in])."""
    nibbles = torch.randint(0, 16, (experts, out_features, in_features), generator=gen, dtype=torch.int64)
    scales = torch.randint(118, 126, (experts, out_features, in_features // 32), generator=gen, dtype=torch.int64)
    if zero_expert is not None:
        nibbles[zero_expert] = 0
    table = torch.tensor(E2M1, dtype=torch.float32)
    magnitude = table[nibbles & 7] * torch.pow(2.0, (scales.repeat_interleave(32, dim=-1) - 127).float())
    values = torch.where((nibbles & 8) != 0, -magnitude, magnitude)
    low, high = nibbles[..., 0::2], nibbles[..., 1::2]
    packed = (low | (high << 4)).to(torch.uint8)
    return packed, scales.to(torch.uint8), values


def randomize(model, gen):
    """Gives every parameter a non-trivial value: non-unit norm rows, residual gates beyond +-7, a nonzero router bias."""
    config = model.config
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("residual_gate.weight"):
                p.copy_(torch.randn(p.shape, generator=gen) * 3.0)
                p[0] = 9.5
                p[1] = -9.5
                p[2] = 12.0
            elif "norm" in name:
                p.copy_(1.0 + 0.25 * torch.randn(p.shape, generator=gen))
            elif name == "model.embed_tokens.weight":
                p.copy_(torch.randn(p.shape, generator=gen) * 0.6)
            elif p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=gen) * (0.9 / np.sqrt(p.shape[1])))
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(torch.randn(b.shape, generator=gen) * 0.4)
    return config


def native_name(name):
    """Inverse of transformers' conversion_mapping for ergo (HF module name -> checkpoint key)."""
    rules = [
        (r"^model\.embed_tokens\.", "tok_embeddings."), (r"^model\.norm\.", "norm."), (r"^lm_head\.", "output."), (r"^model\.layers\.", "layers."),
        (r"\.input_layernorm\.", ".attention_norm."), (r"\.post_attention_layernorm\.", ".post_attention_norm."),
        (r"\.pre_feedforward_layernorm\.", ".ffn_norm."), (r"\.post_feedforward_layernorm\.", ".post_ffn_norm."),
        (r"\.attention_residual_gate\.weight", ".post_attention_residual.scale"), (r"\.feedforward_residual_gate\.weight", ".post_ffn_residual.scale"),
        (r"\.self_attn\.qkv_proj\.", ".attention.wqkv."), (r"\.self_attn\.o_proj\.", ".attention.wo."),
        (r"\.self_attn\.q_norm\.", ".attention.q_norm."), (r"\.self_attn\.k_norm\.", ".attention.k_norm."),
        (r"\.mlp\.up_proj\.", ".feed_forward.up."), (r"\.mlp\.down_proj\.", ".feed_forward.down."),
        (r"\.mlp\.gate\.e_score_correction_bias", ".feed_forward.router_bias"),
        (r"\.mlp\.experts\.post_expert_norm\.weight", ".feed_forward.expert_output_norm.scale"),
        (r"\.mlp\.shared_experts\.norm\.weight", ".feed_forward.shared_expert_output_norm.scale"),
    ]
    for pattern, replacement in rules:
        name = re.sub(pattern, replacement, name)
    return name


def write_checkpoint(directory, state, config_json, experts_packed):
    """Writes the native-layout tensors in two shards (non-layer tensors, layer tensors) and the index."""
    os.makedirs(directory, exist_ok=True)
    tensors = {}
    layers = config_json["num_hidden_layers"]
    for name, p in state.items():
        if name.endswith("mlp.gate.linear.weight"):
            tensors[re.sub(r"\.mlp\.gate\.linear\.weight$", ".feed_forward.gate_kernel", native_name(name))] = p.t().contiguous()
        elif name.endswith("mlp.shared_experts.up_proj.weight"):
            tensors[re.sub(r"\.mlp\.shared_experts\.up_proj\.weight$", ".feed_forward.shared_up_proj", native_name(name))] = p.t().contiguous()
        elif name.endswith("mlp.shared_experts.down_proj.weight"):
            tensors[re.sub(r"\.mlp\.shared_experts\.down_proj\.weight$", ".feed_forward.shared_down_proj", native_name(name))] = p.t().contiguous()
        elif name.endswith("mlp.experts.up_proj") or name.endswith("mlp.experts.down_proj"):
            continue  # written below, in the layout of the checkpoint variant
        else:
            tensors[native_name(name)] = p.contiguous()
    for layer, (up, down, up_scale, down_scale) in experts_packed.items():
        base = f"layers.{layer}.feed_forward."
        if up_scale is None:
            tensors[base + "up_proj"] = up.contiguous()
            tensors[base + "down_proj"] = down.contiguous()
        else:
            tensors[base + "up_proj"] = up.contiguous()
            tensors[base + "up_proj_scale"] = up_scale.contiguous()
            tensors[base + "down_proj"] = down.contiguous()
            tensors[base + "down_proj_scale"] = down_scale.contiguous()
    first = {k: v for k, v in tensors.items() if not k.startswith("layers.")}
    second = {k: v for k, v in tensors.items() if k.startswith("layers.")}
    files = {"model-00001-of-00002.safetensors": first, "model-00002-of-00002.safetensors": second}
    weight_map, total = {}, 0
    for file, content in files.items():
        save_file(content, os.path.join(directory, file))
        for key, value in content.items():
            weight_map[key] = file
            total += value.numel() * value.element_size()
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1)
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump(config_json, f, indent=1)


def keep_float32(name):
    return any(token in name for token in ("embed_tokens", "norm", "residual_gate", "gate.linear.weight", "post_expert_norm", "e_score_correction_bias"))


def stored_bf16(name, p):
    """Every matrix the released checkpoint stores as BF16: all 2-D weights except the embedding and the per-expert norm scale (the router included; the reference computes it in float32)."""
    return p.dim() >= 2 and "embed_tokens" not in name and "post_expert_norm" not in name


def forward_dump(model, tokens, directory, bf16):
    """Per-layer outputs, final hidden, logits, router selections, and cached decode logits (prefill then one token at a time, across the window boundary)."""
    os.makedirs(directory, exist_ok=True)
    layer_outputs, selections = [], {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: layer_outputs.append((i, (o[0] if isinstance(o, tuple) else o).detach().float().squeeze(0).numpy().copy()))))
        gate = getattr(layer.mlp, "gate", None)
        if gate is not None:
            hooks.append(gate.register_forward_hook(lambda m, a, o, i=i: selections.__setitem__(i, np.sort(o[2].detach().numpy(), axis=-1).copy())))
    ids = torch.tensor([tokens], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, output_hidden_states=False)
        logits = out.logits.float().squeeze(0).numpy()
        final_hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state.float().squeeze(0).numpy()
        for h in hooks:
            h.remove()
        layers = {i: v for i, v in layer_outputs[: len(model.model.layers)]}
        decode = []
        cache_out = model(input_ids=ids[:, :PREFILL], use_cache=True)
        cache = cache_out.cache
        decode.append(cache_out.logits[:, -1].float().squeeze(0).numpy())
        for t in range(PREFILL, len(tokens)):
            step = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True)
            cache = step.cache
            decode.append(step.logits[:, -1].float().squeeze(0).numpy())
    for i, v in layers.items():
        np.save(os.path.join(directory, f"layer_{i}.npy"), v)
    for i, v in selections.items():
        np.save(os.path.join(directory, f"topk_{i}.npy"), v)
    np.save(os.path.join(directory, "final_hidden.npy"), final_hidden)
    np.save(os.path.join(directory, "logits.npy"), logits)
    np.save(os.path.join(directory, "decode_logits.npy"), np.stack(decode))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    gen = torch.Generator().manual_seed(SEED)

    config = ErgoConfig.from_dict(dict(CONFIG))
    config._attn_implementation = "eager"
    model = ErgoForCausalLM(config).float().eval()
    randomize(model, gen)

    experts_bf16, experts_mxfp4, expert_values = {}, {}, {}
    e, h, moe = config.num_experts, config.hidden_size, config.moe_intermediate_size
    for i, layer in enumerate(model.model.layers):
        if config.mlp_layer_types[i] == "dense":
            continue
        zero = 5 if i == 2 else None
        up_p, up_s, up_v = random_packed(gen, e, moe, h, zero)      # W_up   [E, moe, h]
        down_p, down_s, down_v = random_packed(gen, e, h, moe, zero)  # W_down [E, h, moe]
        with torch.no_grad():
            layer.mlp.experts.up_proj.copy_(up_v.transpose(1, 2))      # HF: [E, h, moe], used as x @ up_proj[e]
            layer.mlp.experts.down_proj.copy_(down_v.transpose(1, 2))  # HF: [E, moe, h]
        experts_bf16[i] = (up_v.transpose(1, 2).to(torch.bfloat16), down_v.transpose(1, 2).to(torch.bfloat16), None, None)
        experts_mxfp4[i] = (up_p, down_p, up_s, down_s)

    # Every matrix is rounded to BF16 once; the float32 reference runs on the rounded values.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if stored_bf16(name, p):
                p.copy_(to_bf16_exact(p))
    state = {name: p.detach().clone() for name, p in model.state_dict().items()}
    bf16_state = {name: (p.to(torch.bfloat16) if stored_bf16(name, p) else p) for name, p in state.items()}

    mxfp4_config = dict(CONFIG)
    mxfp4_config["quantization_config"] = {"quant_method": "mxfp4"}
    write_checkpoint(os.path.join(args.out, "bf16"), bf16_state, CONFIG, experts_bf16)
    write_checkpoint(os.path.join(args.out, "mxfp4"), bf16_state, mxfp4_config, experts_mxfp4)

    rng = np.random.default_rng(SEED)
    tokens = [int(t) for t in rng.integers(3, config.vocab_size, size=PROMPT_LENGTH)]
    reference = os.path.join(args.out, "reference")
    forward_dump(model, tokens, os.path.join(reference, "f32"), bf16=False)

    bf16_model = ErgoForCausalLM(config).eval()
    bf16_model.load_state_dict(state, strict=True)
    for name, p in bf16_model.named_parameters():
        if not keep_float32(name):
            p.data = p.data.to(torch.bfloat16)
    forward_dump(bf16_model, tokens, os.path.join(reference, "bf16"), bf16=True)

    import transformers
    with open(os.path.join(reference, "meta.json"), "w") as f:
        json.dump({
            "transformers": transformers.__version__, "torch": torch.__version__, "seed": SEED, "tokens": tokens, "prefill": PREFILL,
            "window": config.sliding_window, "layers": config.num_hidden_layers, "global_layers": [i for i, t in enumerate(config.layer_types) if t == "full_attention"],
            "zero_expert": {"layer": 2, "expert": 5}, "notes": "f32: float32 forward on BF16-rounded weights; bf16: matrices bfloat16, norms/router/gates/embedding float32",
        }, f, indent=1)


if __name__ == "__main__":
    main()
