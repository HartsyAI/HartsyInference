"""Tiny Haru-122B-style checkpoint and the upstream (PyTorch, float32, CPU) outputs the engine is compared with.

    python haru_moe_reference.py <path to the upstream repo's haru/ package dir> <out dir> [--seed 7]

The language model of Haru-122B-A10B-Preview is a Qwen3.5 mixture of experts whose router carries a trained per-expert bias, whose head is not
tied to the embedding, and whose experts the GGUF release stores as NVFP4 with one output scale per expert and projection. This builds the same
structure at a size that can be committed, runs the unmodified upstream modules (`haru.models.haru.HaruModel`, `BiasedTopKRouter`) on it, and
writes the weights both ways the engine reads them:

  haru_moe_tiny.safetensors        Hugging Face names, the experts as the NVFP4 values times their scales, the bias as `mlp.expert_bias`
  haru_moe_tiny.gguf               the trunk as llama.cpp's converter (conversion/qwen.py @ 66a3b01b) writes it: tiled value heads, `+1` norms,
                                   NVFP4 experts with `.scale` and `.input_scale`, `exp_probs_b.bias`, a separate `output.weight`; BF16 matrices
  haru_moe_tiny_audio.safetensors  the audio projectors and the latent scale and bias (the release keeps them in its audio and codec files)
  haru_moe_tiny_expected.safetensors  in.* inputs and ref.* outputs (hidden states, text logits, F32 PAD/EOP logits)
  haru_moe_tiny_config.json        the config the upstream model was built from

The expert matrices are quantized here with a transcription of ggml's `quantize_row_nvfp4_ref` (tools/gguf/nvfp4_reference.py) and the
upstream model is given exactly what the file decodes to, so any difference the engine shows is the engine's. Matrices the release stores as
BF16 are rounded to BF16 in the upstream model too. Nothing is sampled: token ids and latents are fixed.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gguf"))

import gguf_min as g  # noqa: E402
import nvfp4_reference as nvfp4  # noqa: E402
from haru_reference import CARD_TOKENS, CONFIG as BASE, REFERENCE_FRAMES, STEPS  # noqa: E402

EXPERTS, TOP_K, INTER, SHARED = 6, 2, 64, 64
KEY_HEADS, VALUE_HEADS, HEAD_DIM = 2, 8, 16

CONFIG = copy.deepcopy(BASE)
CONFIG["router_bias"] = {"tensor": "lm.layers.N.mlp.expert_bias", "applies_to": "expert selection only"}
CONFIG["lm"].pop("intermediate_size")
CONFIG["lm"].update(
    {
        "model_type": "qwen3_5_moe_text",
        "linear_num_key_heads": KEY_HEADS,
        "linear_num_value_heads": VALUE_HEADS,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": INTER,
        "shared_expert_intermediate_size": SHARED,
        "tie_word_embeddings": False,
    }
)

BF16_SUFFIXES = (
    "embed_tokens.weight", "lm_head.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "out_proj.weight",
    "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight",
)


def reorder_v_heads(t: np.ndarray, dim: int, num_k: int, per_k: int, head_dim: int) -> np.ndarray:
    """`_LinearAttentionVReorderBase._reorder_v_heads` (conversion/qwen.py @ 66a3b01b): value heads from grouped to tiled order."""
    shape = list(t.shape)
    new_shape = shape[:dim] + [num_k, per_k, head_dim] + shape[dim + 1 :]
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(t.reshape(new_shape).transpose(perm)).reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("package", help="directory that contains the upstream `haru` package")
    parser.add_argument("out")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    sys.path.insert(0, args.package)
    from haru.config import HaruConfig
    from haru.models.haru import HaruModel

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = HaruConfig.from_dict(CONFIG)
    model = HaruModel(cfg).eval()
    state = model.state_dict()
    for name, value in state.items():
        scale = 0.05 if name == "lm.embed_tokens.weight" else 0.1 if value.dim() <= 1 else value.shape[-1] ** -0.5
        state[name] = torch.randn(value.shape) * scale
        if name.endswith(("gamma", ".norm.weight", "ffn_norm.weight")):
            state[name] += 1.0
    state["latent_scale"] = torch.tensor(0.2)
    state["latent_bias"] = torch.tensor(0.05)
    rng = np.random.default_rng(args.seed)
    n_layers = cfg.lm["num_hidden_layers"]
    hidden = cfg.lm["hidden_size"]
    scales: dict[tuple[int, str], np.ndarray] = {}
    stacks: dict[tuple[int, str], bytes] = {}
    for layer in range(n_layers):
        p = f"lm.layers.{layer}.mlp"
        # A bias large against the router's logits (std about 1), so it changes which experts a token gets.
        state[f"{p}.gate.expert_bias"] = torch.randn(EXPERTS) * 1.5
        gate_up = state[f"{p}.experts.gate_up_proj"].numpy().copy()   # [E, 2I, H]
        down = state[f"{p}.experts.down_proj"].numpy().copy()         # [E, H, I]
        for proj, array in (("gate", gate_up[:, :INTER]), ("up", gate_up[:, INTER:]), ("down", down)):
            data = nvfp4.quantize_blocks(array.reshape(-1))
            decoded = nvfp4.dequantize_blocks(data).reshape(array.shape)
            scale = rng.uniform(0.6, 1.4, size=EXPERTS).astype(np.float32)
            scales[(layer, proj)] = scale
            stacks[(layer, proj)] = data
            array[:] = decoded * scale[:, None, None]   # what the engine's folded F32 expansion holds
        state[f"{p}.experts.gate_up_proj"] = torch.from_numpy(gate_up)
        state[f"{p}.experts.down_proj"] = torch.from_numpy(down)
    for name in list(state):
        if name.endswith(BF16_SUFFIXES):
            state[name] = torch.from_numpy(g.round_to_bf16(state[name].numpy()))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)

    flips = [0, 0]

    def count_flips(_module, inputs, output):
        logits, _scores, experts = output
        plain = torch.topk(logits, TOP_K, dim=-1).indices
        flips[0] += int((plain.sort(-1).values != experts.sort(-1).values).any(-1).sum())
        flips[1] += logits.shape[0]

    for layer in model.lm.layers:
        layer.mlp.gate.register_forward_hook(count_flips)

    rng = np.random.default_rng(args.seed)
    n_card, n = CARD_TOKENS, CARD_TOKENS + REFERENCE_FRAMES + STEPS
    text = rng.integers(10, 1900, size=n)
    text[n_card : n_card + REFERENCE_FRAMES] = cfg.pad_token_id
    d = cfg.latent_dim
    model_latents = (rng.standard_normal((n, d)) * 2.0).astype(np.float32)
    user_latents = (rng.standard_normal((n, d)) * 2.0).astype(np.float32)
    positions = np.arange(n)
    model_mask = positions >= n_card
    user_mask = positions >= n_card + REFERENCE_FRAMES

    def t(array):
        return torch.as_tensor(array)

    with torch.no_grad():
        cache = model.new_cache()
        prefill = n - STEPS
        spans = [(0, prefill)] + [(i, i + 1) for i in range(prefill, n)]
        states = []
        for s, e in spans:
            emb = model.embed(t(text[None, s:e]), t(model_latents[None, s:e]), t(user_latents[None, s:e]),
                              t(model_mask[None, s:e]), t(user_mask[None, s:e]))
            states.append(model(emb, cache)[0])
        states = torch.cat(states)
        logits = model.logits(states[-STEPS:])
        stream_ids = torch.tensor([cfg.pad_token_id, cfg.eop_token_id])
        stream = model.logits_fp32(states[-STEPS:], stream_ids)
    if flips[0] == 0:
        sys.exit("the router bias changed no expert choice: the fixture would not exercise it")
    print(f"router bias changed the expert choice of {flips[0]} of {flips[1]} token-layer routings")

    expected = {
        "in.text": t(text).to(torch.int32),
        "in.model_latents": t(model_latents),
        "in.user_latents": t(user_latents),
        "in.model_mask": t(model_mask.astype(np.int32)),
        "in.user_mask": t(user_mask.astype(np.int32)),
        "in.prefill": torch.tensor(prefill, dtype=torch.int32),
        "ref.hidden": states.float(),
        "ref.logits": logits.float(),
        "ref.stream_logits": stream.float(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    full = {k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith(("codec.", "head."))}

    # Hugging Face route: the released checkpoint names the bias on the MLP, not on the router module.
    hf = {k.replace(".mlp.gate.expert_bias", ".mlp.expert_bias"): v for k, v in full.items()}
    save_file(hf, str(out / "haru_moe_tiny.safetensors"), metadata={"format": "pt"})
    audio = {k: v for k, v in full.items() if k.startswith(("model_audio_proj.", "user_audio_proj.", "latent_"))}
    save_file(audio, str(out / "haru_moe_tiny_audio.safetensors"), metadata={"format": "pt"})
    save_file({k: v.contiguous() for k, v in expected.items()}, str(out / "haru_moe_tiny_expected.safetensors"), metadata={"format": "pt"})
    (out / "haru_moe_tiny_config.json").write_text(json.dumps(CONFIG, indent=2))
    write_gguf(out / "haru_moe_tiny.gguf", cfg, full, scales, stacks, rng)
    print(f"wrote {out}: {len(hf)} Hugging Face tensors, {n} positions ({prefill} prefill + {STEPS} steps)")


def write_gguf(path: Path, cfg, state: dict[str, torch.Tensor], scales, stacks, rng) -> None:
    lm = cfg.lm
    layers = lm["num_hidden_layers"]
    per_k = VALUE_HEADS // KEY_HEADS
    head_v = lm["linear_value_head_dim"]
    arrays = {k: v.numpy() for k, v in state.items()}
    tensors: list[g.Tensor] = [
        g.Tensor.bf16("token_embd.weight", arrays["lm.embed_tokens.weight"]),
        g.Tensor.f32("output_norm.weight", arrays["lm.norm.weight"] + 1),
        g.Tensor.bf16("output.weight", arrays["lm_head.weight"]),
    ]
    for i in range(layers):
        p, b = f"lm.layers.{i}", f"blk.{i}"
        tensors.append(g.Tensor.f32(f"{b}.attn_norm.weight", arrays[f"{p}.input_layernorm.weight"] + 1))
        tensors.append(g.Tensor.f32(f"{b}.post_attention_norm.weight", arrays[f"{p}.post_attention_layernorm.weight"] + 1))
        if lm["layer_types"][i] == "linear_attention":
            la = f"{p}.linear_attn"
            key_dim = KEY_HEADS * lm["linear_key_head_dim"]
            qkv = arrays[f"{la}.in_proj_qkv.weight"]
            qkv = np.concatenate([qkv[: 2 * key_dim], reorder_v_heads(qkv[2 * key_dim :], 0, KEY_HEADS, per_k, head_v)])
            conv = arrays[f"{la}.conv1d.weight"].reshape(arrays[f"{la}.conv1d.weight"].shape[0], -1)
            conv = np.concatenate([conv[: 2 * key_dim], reorder_v_heads(conv[2 * key_dim :], 0, KEY_HEADS, per_k, head_v)])
            ssm_a = (-torch.exp(torch.from_numpy(arrays[f"{la}.A_log"]))).numpy()
            tensors += [
                g.Tensor.bf16(f"{b}.attn_qkv.weight", qkv),
                g.Tensor.bf16(f"{b}.attn_gate.weight", reorder_v_heads(arrays[f"{la}.in_proj_z.weight"], 0, KEY_HEADS, per_k, head_v)),
                g.Tensor.bf16(f"{b}.ssm_beta.weight", reorder_v_heads(arrays[f"{la}.in_proj_b.weight"], 0, KEY_HEADS, per_k, 1)),
                g.Tensor.bf16(f"{b}.ssm_alpha.weight", reorder_v_heads(arrays[f"{la}.in_proj_a.weight"], 0, KEY_HEADS, per_k, 1)),
                g.Tensor.f32(f"{b}.ssm_a", reorder_v_heads(ssm_a[:, None], 0, KEY_HEADS, per_k, 1)[:, 0]),
                g.Tensor.f32(f"{b}.ssm_dt.bias", reorder_v_heads(arrays[f"{la}.dt_bias"][:, None], 0, KEY_HEADS, per_k, 1)[:, 0]),
                g.Tensor.f32(f"{b}.ssm_conv1d.weight", conv),
                g.Tensor.f32(f"{b}.ssm_norm.weight", arrays[f"{la}.norm.weight"]),
                g.Tensor.bf16(f"{b}.ssm_out.weight", reorder_v_heads(arrays[f"{la}.out_proj.weight"], 1, KEY_HEADS, per_k, head_v)),
            ]
        else:
            sa = f"{p}.self_attn"
            tensors += [
                g.Tensor.bf16(f"{b}.attn_q.weight", arrays[f"{sa}.q_proj.weight"]),
                g.Tensor.bf16(f"{b}.attn_k.weight", arrays[f"{sa}.k_proj.weight"]),
                g.Tensor.bf16(f"{b}.attn_v.weight", arrays[f"{sa}.v_proj.weight"]),
                g.Tensor.bf16(f"{b}.attn_output.weight", arrays[f"{sa}.o_proj.weight"]),
                g.Tensor.f32(f"{b}.attn_q_norm.weight", arrays[f"{sa}.q_norm.weight"] + 1),
                g.Tensor.f32(f"{b}.attn_k_norm.weight", arrays[f"{sa}.k_norm.weight"] + 1),
            ]
        mlp = f"{p}.mlp"
        tensors += [
            g.Tensor.f32(f"{b}.ffn_gate_inp.weight", arrays[f"{mlp}.gate.weight"]),
            g.Tensor.f32(f"{b}.exp_probs_b.bias", arrays[f"{mlp}.gate.expert_bias"]),
            g.Tensor.bf16(f"{b}.ffn_gate_shexp.weight", arrays[f"{mlp}.shared_expert.gate_proj.weight"]),
            g.Tensor.bf16(f"{b}.ffn_up_shexp.weight", arrays[f"{mlp}.shared_expert.up_proj.weight"]),
            g.Tensor.bf16(f"{b}.ffn_down_shexp.weight", arrays[f"{mlp}.shared_expert.down_proj.weight"]),
            g.Tensor.f32(f"{b}.ffn_gate_inp_shexp.weight", arrays[f"{mlp}.shared_expert_gate.weight"]),
        ]
        shapes = {"gate": (EXPERTS, INTER, lm["hidden_size"]), "up": (EXPERTS, INTER, lm["hidden_size"]),
                  "down": (EXPERTS, lm["hidden_size"], INTER)}
        for proj in ("gate", "up", "down"):
            tensors.append(g.Tensor.blocks(f"{b}.ffn_{proj}_exps.weight", shapes[proj], g.GGML_NVFP4, stacks[(i, proj)]))
            tensors.append(g.Tensor.f32(f"{b}.ffn_{proj}_exps.scale", scales[(i, proj)]))
            # llama.cpp loads these and never reads them; a value that would change the output if it were applied shows that.
            tensors.append(g.Tensor.f32(f"{b}.ffn_{proj}_exps.input_scale", rng.uniform(5.0, 9.0, size=EXPERTS).astype(np.float32)))
    meta = {
        "general.architecture": "qwen35moe",
        "general.name": "Haru-122B tiny test fixture",
        "qwen35moe.block_count": layers,
        "qwen35moe.context_length": lm["max_position_embeddings"],
        "qwen35moe.embedding_length": lm["hidden_size"],
        "qwen35moe.attention.head_count": lm["num_attention_heads"],
        "qwen35moe.attention.head_count_kv": lm["num_key_value_heads"],
        "qwen35moe.attention.key_length": lm["head_dim"],
        "qwen35moe.attention.value_length": lm["head_dim"],
        "qwen35moe.attention.layer_norm_rms_epsilon": float(lm["rms_norm_eps"]),
        "qwen35moe.rope.freq_base": float(lm["rope_parameters"]["rope_theta"]),
        "qwen35moe.rope.dimension_count": int(lm["head_dim"] * lm["rope_parameters"]["partial_rotary_factor"]),
        "qwen35moe.rope.dimension_sections": [*lm["rope_parameters"]["mrope_section"], 0],
        "qwen35moe.expert_count": EXPERTS,
        "qwen35moe.expert_used_count": TOP_K,
        "qwen35moe.expert_feed_forward_length": INTER,
        "qwen35moe.expert_shared_feed_forward_length": SHARED,
        "qwen35moe.ssm.conv_kernel": lm["linear_conv_kernel_dim"],
        "qwen35moe.ssm.state_size": lm["linear_key_head_dim"],
        "qwen35moe.ssm.group_count": KEY_HEADS,
        "qwen35moe.ssm.time_step_rank": VALUE_HEADS,
        "qwen35moe.ssm.inner_size": head_v * VALUE_HEADS,
        "qwen35moe.full_attention_interval": lm["full_attention_interval"],
        "qwen35moe.attention.recurrent_layers": [t == "linear_attention" for t in lm["layer_types"]],
    }
    g.write(path, meta, tensors)


if __name__ == "__main__":
    main()
