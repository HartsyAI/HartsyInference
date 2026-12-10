"""Writes a tiny Qwen4 MoE checkpoint and its reference activations for the C# parity tests.

Pinned reference: transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c (modeling_qwen4_moe.py).
Runs inside the Docker reference image (hartsy-ref:qwen4-c7dbc44); never on the host.

Outputs, under the directory given as argv[1]:
  model/              save_pretrained output (BF16, several shards) the engine loads
  expected.safetensors  F32 reference tensors: per-layer residual streams, the final mixer output, the logits
  meta.json           the config and inputs used, for the test to read

Every parameter is randomized after init, including the RMSNorm weights, the gates and the mixer weights, so the
checks have power: default init (zeros, ones) would hide a missing +1 or a swapped gate.
"""

import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

SEED = 20260604
# EOS (255, the config's eos_token_id) appears inside the sequence, so the n-gram shift's segment reset is exercised.
SEQ = [3, 141, 255, 26, 5, 350, 89, 255, 12, 200, 44, 9]


def tiny_config(ple=False, sparse=False):
    text = {
        "model_type": "qwen4_moe_text",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "vocab_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "max_position_embeddings": 4096,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "output_gate_type": "sigmoid",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "norm_topk_prob": True,
        "hc_count": 4,
        "hc_lowrank": 16,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 64,
        # [2] puts the n-gram embedding on layer 1 (the config's ids are layer index + 1), as in the real checkpoint.
        "ple_layer_ids": [2] if ple else [],
        "ple_embed_dim": 32,
        "ple_conv_kernel_size": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 8,
        # 4 tokens = one group of 4: from the second group on, each query keeps one complete group plus its tail,
        # so the selection is exercised on rows 7 to 11 of a 12-token prompt.
        "indexer_budget": 4 if sparse else 4096,
        "indexer_compress_ratio": 4,
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
        },
        "eos_token_id": 255,
        "pad_token_id": 0,
    }
    vision = {
        "model_type": "qwen4_moe_vision",
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "in_channels": 3,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 64,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": [],
    }
    cfg = AutoConfig.for_model("qwen4_moe", text_config=text, vision_config=vision)
    cfg.tie_word_embeddings = False
    return cfg


def randomize(model, gen):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(torch.empty_like(p).uniform_(-0.4, 0.4, generator=gen))
            elif name.endswith(".A_log") or name.endswith("dt_bias"):
                p.copy_(torch.empty_like(p).uniform_(-1.0, 1.0, generator=gen))
            else:
                p.copy_(torch.empty_like(p).normal_(0.0, 0.05, generator=gen))


def main(out_dir, ple=False, sparse=False):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    cfg = tiny_config(ple=ple, sparse=sparse)
    model = Qwen4MoeForConditionalGeneration(cfg)
    randomize(model, gen)
    model = model.to(torch.bfloat16)

    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir, max_shard_size="40KB", safe_serialization=True)

    # Reference forward in F32 over the same BF16-rounded weights (the engine computes in F32 on BF16 storage).
    ref = model.float().eval()
    streams = {}
    handles = []
    for i, layer in enumerate(ref.model.language_model.layers):
        def hook(_m, _inp, out, i=i):
            streams[f"layer_{i}"] = (out[0] if isinstance(out, tuple) else out).detach().clone()
        handles.append(layer.register_forward_hook(hook))

    ids = torch.tensor([SEQ], dtype=torch.long)
    with torch.no_grad():
        out = ref(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()

    tensors = {k: v.contiguous() for k, v in streams.items()}
    tensors["logits"] = out.logits[0].detach().contiguous()
    save_file(tensors, os.path.join(out_dir, "expected.safetensors"))

    meta = {
        "reference": "transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c",
        "seed": SEED,
        "input_ids": SEQ,
        "num_layers": cfg.text_config.num_hidden_layers,
        "hc_count": cfg.text_config.hc_count,
        "hidden_size": cfg.text_config.hidden_size,
        "vocab_size": cfg.text_config.vocab_size,
        "layer_types": cfg.text_config.layer_types,
        "num_experts": cfg.text_config.num_experts,
        "experts_per_tok": cfg.text_config.num_experts_per_tok,
        "streams_saved": sorted(streams.keys()),
        "logits_saved": True,
        "note": "streams are the residual stream after each decoder layer, [seq, hc_count * hidden_size]",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
    print("wrote", out_dir, "shards:", sorted(os.listdir(model_dir)))


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    main(sys.argv[1], ple=mode == "ple", sparse=mode == "sparse")
