"""Writes a tiny qwen4exp GGUF (F32) from the tiny Qwen4 HF fixture, following llama.cpp's conversion/qwen4exp.py transforms.

Offline reference only: uses llama.cpp's gguf-py (PYTHONPATH) and numpy. No transformers. Vision and MTP are not written.
"""
import glob
import json
import re
import struct
import sys

import numpy as np
import gguf

src, out = sys.argv[1], sys.argv[2]
cfg_raw = json.load(open(f"{src}/config.json"))
t = cfg_raw.get("text_config", cfg_raw)


def load_hf():
    tensors = {}
    for f in sorted(glob.glob(f"{src}/model-*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            base = 8 + n
            for name, meta in header.items():
                if name == "__metadata__" or not name.startswith("model.language_model") and not name.startswith("lm_head"):
                    continue
                s, e = meta["data_offsets"]
                fh.seek(base + s)
                blob = fh.read(e - s)
                if meta["dtype"] == "I64":
                    tensors[name] = np.frombuffer(blob, dtype=np.int64).reshape(meta["shape"]).copy()
                else:
                    raw = np.frombuffer(blob, dtype=np.uint16).astype(np.uint32) << 16
                    tensors[name] = raw.view(np.float32).reshape(meta["shape"]).copy()
    return tensors


hf = load_hf()
P = "model.language_model."
K = t["linear_num_key_heads"]
V = t["linear_num_value_heads"]
R = V // K                      # value heads per key head
DK = t["linear_key_head_dim"]
DV = t["linear_value_head_dim"]
L = t["num_hidden_layers"]
layer_types = t["layer_types"]
D = t["hidden_size"]


def reorder_rows(x, heads, head_dim):
    """x: rows grouped as [K, R, head_dim]; return rows tiled as [R, K, head_dim]."""
    y = x.reshape((K, R, head_dim) + x.shape[1:])
    return np.ascontiguousarray(np.swapaxes(y, 0, 1)).reshape(x.shape)


w = {}
w["token_embd.weight"] = hf[P + "embed_tokens.weight"]
w["output.weight"] = hf["lm_head.weight"]
w["output_hc_norm.weight"] = hf[P + "hyper_connection_mixer.hc_norm.weight"] + 1
w["output_hc_down.weight"] = hf[P + "hyper_connection_mixer.input_mix_weight_down.weight"]
w["output_hc_up.weight"] = hf[P + "hyper_connection_mixer.input_mix_weight_up.weight"]

for i in range(L):
    p = f"{P}layers.{i}."
    b = f"blk.{i}."
    for hc, tag in (("attn_hyper_connection", "attn"), ("mlp_hyper_connection", "ffn")):
        w[b + f"hc_{tag}_norm.weight"] = hf[p + hc + ".hc_norm.weight"] + 1
        w[b + f"hc_{tag}_down_inject.weight"] = np.concatenate(
            [hf[p + hc + ".input_mix_weight_down.weight"], hf[p + hc + ".block_inject_weight.weight"]], axis=0)
        w[b + f"hc_{tag}_up.weight"] = hf[p + hc + ".input_mix_weight_up.weight"]
    w[b + "ffn_gate_inp.weight"] = hf[p + "mlp.gate.weight"]
    w[b + "ffn_gate_inp_shexp.weight"] = hf[p + "mlp.shared_expert_gate.weight"].reshape(-1)
    w[b + "ffn_gate_shexp.weight"] = hf[p + "mlp.shared_expert.gate_proj.weight"]
    w[b + "ffn_up_shexp.weight"] = hf[p + "mlp.shared_expert.up_proj.weight"]
    w[b + "ffn_down_shexp.weight"] = hf[p + "mlp.shared_expert.down_proj.weight"]
    E = t["num_experts"]
    w[b + "ffn_gate_exps.weight"] = np.stack([hf[p + f"mlp.experts.{e}.gate_proj.weight"] for e in range(E)])
    w[b + "ffn_up_exps.weight"] = np.stack([hf[p + f"mlp.experts.{e}.up_proj.weight"] for e in range(E)])
    w[b + "ffn_down_exps.weight"] = np.stack([hf[p + f"mlp.experts.{e}.down_proj.weight"] for e in range(E)])

    if layer_types[i] == "linear_attention":
        la = p + "linear_attn."
        qkv = hf[la + "in_proj_qkv.weight"]          # [2*K*DK + V*DV, D]
        z = hf[la + "in_proj_z.weight"]              # [V*DV, D]
        qk, vv = qkv[: 2 * K * DK], qkv[2 * K * DK:]
        vv = reorder_rows(vv, V, DV)
        z = reorder_rows(z, V, DV)
        w[b + "attn_qkv_gate.weight"] = np.concatenate([np.concatenate([qk, vv], 0), z], 0)
        beta = reorder_rows(hf[la + "in_proj_b.weight"], V, 1)
        alpha = reorder_rows(hf[la + "in_proj_a.weight"], V, 1)
        w[b + "ssm_beta_alpha.weight"] = np.concatenate([beta, alpha], 0)
        conv = hf[la + "conv1d.weight"].reshape(hf[la + "conv1d.weight"].shape[0], -1)
        conv_qk, conv_v = conv[: 2 * K * DK], conv[2 * K * DK:]
        w[b + "ssm_conv1d.weight"] = np.concatenate([conv_qk, reorder_rows(conv_v, V, DV)], 0)
        w[b + "ssm_a"] = reorder_rows(-np.exp(hf[la + "A_log"]), V, 1)
        w[b + "ssm_dt.bias"] = reorder_rows(hf[la + "dt_bias"], V, 1)
        w[b + "ssm_norm.weight"] = hf[la + "norm.weight"]
        w[b + "ssm_out.weight"] = reorder_rows(hf[la + "out_proj.weight"].T, V, DV).T
    else:
        sa = p + "self_attn."
        w[b + "attn_q.weight"] = hf[sa + "q_proj.weight"]
        w[b + "attn_k.weight"] = hf[sa + "k_proj.weight"]
        w[b + "attn_v.weight"] = hf[sa + "v_proj.weight"]
        w[b + "attn_output.weight"] = hf[sa + "o_proj.weight"]
        w[b + "attn_q_norm.weight"] = hf[sa + "q_norm.weight"] + 1
        w[b + "attn_k_norm.weight"] = hf[sa + "k_norm.weight"] + 1
        iq = hf[sa + "indexer.index_qk_proj.weight"]
        n_q = t["indexer_n_heads"] * t["indexer_head_dim"]
        w[b + "indexer.q_proj.weight"] = iq[:n_q]
        w[b + "indexer.k_proj.weight"] = iq[n_q:]
        w[b + "indexer.q_norm.weight"] = hf[sa + "indexer.q_layernorm.weight"] + 1
        w[b + "indexer.k_norm.weight"] = hf[sa + "indexer.k_layernorm.weight"] + 1

ple_meta = {}
ple_layer_ids = t.get("ple_layer_ids") or []
if ple_layer_ids:
    # The converter concatenates the PLE shards into one per_layer_token_embd tensor and writes the buffers as metadata.
    pl = ple_layer_ids[0] - 1
    p = f"{P}layers.{pl}.ple."
    ek = p + "ple_embedding."
    shards, k = [], 0
    while f"{ek}ngram_embedding.shard_{k}.weight" in hf:
        shards.append(hf[f"{ek}ngram_embedding.shard_{k}.weight"])
        k += 1
    w["per_layer_token_embd.weight"] = np.concatenate(shards, axis=0).astype(np.float32)
    b = f"blk.{pl}."
    w[b + "ple_key.weight"] = hf[p + "key_proj.weight"]
    w[b + "ple_value.weight"] = hf[p + "value_proj.weight"]
    w[b + "ple_conv1d.weight"] = hf[p + "conv1d.weight"].reshape(hf[p + "conv1d.weight"].shape[0], -1)
    for n in ("norm_key", "norm_query", "norm_conv"):
        w[b + "ple_" + n + ".weight"] = hf[p + n + ".weight"] + 1
    ple_meta = {
        "qwen4exp.ple.layers": [pl],
        "qwen4exp.ple.layer_multipliers": [int(x) for x in hf[ek + "layer_multipliers"]],
        "qwen4exp.ple.head_offsets": [int(x) for x in hf[ek + "ngram_heads_offsets"]],
        "qwen4exp.ple.head_vocab_sizes": [int(x) for x in hf[ek + "ngram_heads_vocab_sizes"]],
    }

meta = gguf.GGUFWriter(out, "qwen4exp")
meta.add_block_count(L)
meta.add_context_length(t["max_position_embeddings"])
meta.add_embedding_length(D)
meta.add_head_count(t["num_attention_heads"])
meta.add_head_count_kv(t["num_key_value_heads"])
meta.add_key_length(t["head_dim"])
meta.add_value_length(t["head_dim"])
meta.add_layer_norm_rms_eps(t["rms_norm_eps"])
meta.add_rope_freq_base(t.get("rope_parameters", {}).get("rope_theta", t.get("rope_theta", 10000.0)))
meta.add_rope_dimension_count(int(t["head_dim"] * t.get("partial_rotary_factor", 0.25)))
meta.add_expert_count(t["num_experts"])
meta.add_expert_used_count(t["num_experts_per_tok"])
meta.add_expert_feed_forward_length(t["moe_intermediate_size"])
meta.add_expert_shared_feed_forward_length(t["shared_expert_intermediate_size"])
meta.add_ssm_conv_kernel(t["linear_conv_kernel_dim"])
meta.add_ssm_state_size(DK)
meta.add_ssm_group_count(K)
meta.add_ssm_time_step_rank(V)
meta.add_ssm_inner_size(V * DV)
meta.add_array("qwen4exp.attention.recurrent_layers", [lt == "linear_attention" for lt in layer_types])
meta.add_full_attention_interval(t.get("full_attention_interval", 4))
meta.add_hyper_connection_count(t["hc_count"])
meta.add_hyper_connection_low_rank(t["hc_lowrank"])
meta.add_indexer_head_count(t["indexer_n_heads"])
meta.add_indexer_key_length(t["indexer_head_dim"])
meta.add_indexer_top_k(t["indexer_budget"])
meta.add_ple_eos_token_id(t["eos_token_id"])
meta.add_key_value("qwen4exp.ple.conv_kernel", t["ple_conv_kernel_size"], gguf.GGUFValueType.UINT32)
meta.add_key_value("qwen4exp.ple.ngram_size", t["ngram_size"], gguf.GGUFValueType.UINT32)
meta.add_key_value("qwen4exp.ple.heads_per_ngram", t["heads_per_ngram"], gguf.GGUFValueType.UINT32)
meta.add_key_value("qwen4exp.embedding_length_per_layer_input", t["ple_embed_dim"], gguf.GGUFValueType.UINT32)
for key, value in ple_meta.items():
    # Typed as INT64 explicitly: the multipliers exceed the int32 range that add_array infers.
    if key == "qwen4exp.ple.layers":
        meta.add_array(key, value)   # layer indices fit int32
    else:
        meta.add_key_value(key, value, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.INT64)
for name, arr in w.items():
    meta.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
meta.write_header_to_file()
meta.write_kv_data_to_file()
meta.write_tensors_to_file()
meta.close()
print("wrote", out, "tensors", len(w))
