#!/usr/bin/env python3
"""Runs one real Ergo MoE decoder layer on the reference side: transformers' own attention, norm, residual-gate, router and shared-expert modules loaded with the layer's real MXFP4 checkpoint weights,
and only the routed experts that the router selects dequantized (the layer's 256 experts would be 68 GB in float32). Float32 throughout.

  python layer_stream.py --dir E:/Models/HartsyInference/LLM/ergo-mxfp4-layer1 --layer 1 --out <dir> [--tokens 5] [--seed 7]

Writes input.npy [T, hidden], layer_output.npy [T, hidden], attention_out.npy (the residual stream after the attention join), selections.npy [T, k], and meta.json.
The dequantization is the one tools/ergo-reference/check_packing.py confirmed against the BF16 repo: low nibble = even column, E8M0 bias 127, scales [out, in/32].
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import ErgoConfig
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention, ErgoExpertNorm, ErgoResidualGate, ErgoRMSNorm, ErgoRotaryEmbedding, ErgoSharedExpert, ErgoTopkRouter,
)

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def dequant(packed, scales):
    """packed [out, in/2] uint8, scales [out, in/32] uint8 -> [out, in] float32."""
    p = packed.to(torch.int64)
    nib = torch.empty(p.shape[0], p.shape[1] * 2, dtype=torch.int64)
    nib[:, 0::2] = p & 0xF
    nib[:, 1::2] = p >> 4
    mag = E2M1[nib & 7] * torch.pow(2.0, scales.to(torch.int64).float() - 127).repeat_interleave(32, dim=1)
    return torch.where((nib & 8) != 0, -mag, mag)


def run_layer(cfg, directory, index, L, x, rotary, cache=None):
    """One real decoder layer L on x [1, T, h] (float32). Returns (output, attention_out, selections or None)."""
    shard = index[f"layers.{L}.attention.wqkv.weight"]
    with safe_open(os.path.join(directory, shard), framework="pt") as t:
        return _run_layer(cfg, t, index, L, x, rotary)


def _run_layer(cfg, t, index, L, x, rotary):
    p = f"layers.{L}."

    def get(name):
        return t.get_tensor(p + name)

    def f32(name):
        return get(name).to(torch.float32)

    h = cfg.hidden_size
    T = x.shape[1]
    attn = ErgoAttention(cfg, L)
    attn.qkv_proj.weight.copy_(f32("attention.wqkv.weight"))
    attn.o_proj.weight.copy_(f32("attention.wo.weight"))
    attn.q_norm.weight.copy_(f32("attention.q_norm.weight"))
    attn.k_norm.weight.copy_(f32("attention.k_norm.weight"))
    norms = {}
    for hf, native in (("input_layernorm", "attention_norm"), ("post_attention_layernorm", "post_attention_norm"),
                       ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffn_norm")):
        n = ErgoRMSNorm(h, cfg.rms_norm_eps)
        n.weight.copy_(f32(native + ".weight"))
        norms[hf] = n
    gates = {}
    for hf, native in (("attention", "post_attention_residual.scale"), ("feedforward", "post_ffn_residual.scale")):
        g = ErgoResidualGate(cfg)
        g.weight.copy_(f32(native))
        gates[hf] = g
    position_ids = torch.arange(T).unsqueeze(0)
    layer_type = cfg.layer_types[L]
    cos_sin = rotary(x, position_ids, layer_type) if layer_type in rotary.rope_type else None
    window = cfg.sliding_window if layer_type == "sliding_attention" else None
    mask = torch.full((T, T), float("-inf")).triu(1)
    if window is not None:
        mask = mask.masked_fill(torch.ones(T, T).tril(-window).bool(), float("-inf"))
    mask = mask[None, None]

    residual = x
    y = norms["input_layernorm"](x)
    y, _ = attn(y, cos_sin, mask)
    y = norms["post_attention_layernorm"](y.float())
    x1 = gates["attention"](y, residual)

    residual = x1
    z = norms["pre_feedforward_layernorm"](x1)
    indices = None
    if cfg.mlp_layer_types[L] == "dense":
        up, down = f32("feed_forward.up.weight"), f32("feed_forward.down.weight")
        out = (torch.relu(z @ up.t()) ** 2) @ down.t()
    else:
        router = ErgoTopkRouter(cfg)
        router.linear.weight.copy_(f32("feed_forward.gate_kernel").t())
        router.e_score_correction_bias.copy_(f32("feed_forward.router_bias"))
        shared = ErgoSharedExpert(cfg)
        shared.up_proj.weight.copy_(f32("feed_forward.shared_up_proj").t())
        shared.down_proj.weight.copy_(f32("feed_forward.shared_down_proj").t())
        shared.norm.weight.copy_(f32("feed_forward.shared_expert_output_norm.scale"))
        expert_norm = ErgoExpertNorm(cfg)
        expert_norm.weight.copy_(f32("feed_forward.expert_output_norm.scale"))
        up_all, up_scale = get("feed_forward.up_proj"), get("feed_forward.up_proj_scale")
        down_all, down_scale = get("feed_forward.down_proj"), get("feed_forward.down_proj_scale")
        flat = z.reshape(-1, h)
        _, weights, indices = router(flat)
        routed = torch.zeros_like(flat)
        dequantized = {}   # each selected expert is dequantized once, not once per token that picks it
        for tok in range(T):
            for slot in range(indices.shape[1]):
                e = int(indices[tok, slot])
                if e not in dequantized:
                    dequantized[e] = (dequant(up_all[e], up_scale[e]), dequant(down_all[e], down_scale[e]))
                up, down = dequantized[e]                   # [moe, h], [h, moe]
                row = (torch.relu(flat[tok] @ up.t()) ** 2) @ down.t()
                row = expert_norm(row[None], torch.tensor([e]))[0]
                routed[tok] += weights[tok, slot] * row
        out = (routed + shared(z).reshape(-1, h)).reshape(1, T, h)
    y = norms["post_feedforward_layernorm"](out.reshape(1, T, h).float())
    x2 = gates["feedforward"](y, residual)
    return x2, x1, indices


def load_config(directory):
    with open(os.path.join(directory, "config.json")) as f:
        cfg = ErgoConfig.from_dict(dict(json.load(f)))
    cfg._attn_implementation = "eager"
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    cfg = load_config(args.dir)
    index = json.load(open(os.path.join(args.dir, "model.safetensors.index.json")))["weight_map"]
    gen = torch.Generator().manual_seed(args.seed)
    T = args.tokens
    x = (torch.randn(T, cfg.hidden_size, generator=gen) * 0.8).unsqueeze(0)
    x2, x1, indices = run_layer(cfg, args.dir, index, args.layer, x, ErgoRotaryEmbedding(cfg))
    np.save(os.path.join(args.out, "input.npy"), x.squeeze(0).numpy())
    np.save(os.path.join(args.out, "attention_out.npy"), x1.squeeze(0).numpy())
    np.save(os.path.join(args.out, "layer_output.npy"), x2.squeeze(0).numpy())
    if indices is not None:
        np.save(os.path.join(args.out, "selections.npy"), np.sort(indices.numpy(), axis=-1))
    import transformers
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"layer": args.layer, "tokens": T, "seed": args.seed, "transformers": transformers.__version__, "shard": index[f"layers.{args.layer}.attention.wqkv.weight"],
                   "selected_experts": sorted({int(i) for i in indices.flatten()}) if indices is not None else []}, f, indent=1)
    print("layer", args.layer, "output max", float(x2.abs().max()))


if __name__ == "__main__":
    main()
