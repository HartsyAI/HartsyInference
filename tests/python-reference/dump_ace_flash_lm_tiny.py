"""Writes a tiny random ACE Music V1 Flash language model (24 physical layers, the released key layout, BF16) and what upstream's own
`acemusic/backend/pytorch/lm_transformers.py` computes for it in F32 at loop depths 1, 2 and 3, for AceFlashLoopParityTests.

Usage: python -I dump_ace_flash_lm_tiny.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or - when loguru is installed> <output dir>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0). CPU only.
Every weight is random: nothing here comes from the released checkpoint. Output goes to tests/HartsyInference.LLM.Tests/Fixtures/AceFlash (committed).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import torch
import transformers
from safetensors.torch import save_file
from transformers import DynamicCache, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from acemusic.backend.pytorch import lm_transformers as reference

out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
CONTEXT, TOKENS, PREFILL = 48, 23, 15
text = dict(
    model_type="qwen3_5_text", vocab_size=80, hidden_size=32, intermediate_size=48, num_hidden_layers=24,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_conv_kernel_dim=4,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4,
    rms_norm_eps=1e-6, tie_word_embeddings=True, max_position_embeddings=CONTEXT,
    rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[1, 1, 0], mrope_interleaved=True),
)
torch.manual_seed(5)
model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text))
state = {}
for name, value in model.state_dict().items():
    if name == "lm_head.weight":
        continue
    if name.endswith("A_log"):
        value = torch.rand_like(value) * 1.5 - 0.5
    elif name.endswith("dt_bias"):
        value = torch.randn_like(value) * 0.5
    elif "norm" in name:
        value = torch.randn_like(value) * 0.2 + (1.0 if name.endswith("linear_attn.norm.weight") else 0.0)
    else:
        # A unit embedding and small layers: with everything at 0.15 a relative weight error of 1e-4 grew a thousandfold on the way to the logits,
        # so no GPU backend could be told from a broken one. Here it grows about threefold.
        value = torch.randn_like(value) * (1.0 if "embed_tokens" in name else 0.08)
    state["model.language_model." + name.removeprefix("model.")] = value.to(torch.bfloat16).contiguous()
width = text["hidden_size"]
loop = {
    "projection.weight": torch.randn(width, width) * 0.2,
    "log_a": torch.randn(width) * 0.5,
    "dt_bias": torch.randn(width) * 0.5,
}
ids = torch.randint(0, text["vocab_size"], (1, TOKENS))
expected = {"input_ids": ids[0].to(torch.int32)}
reference.CONTEXT = CONTEXT
with tempfile.TemporaryDirectory() as scratch:
    checkpoint = Path(scratch)
    (checkpoint / "loop").mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"text_config": text}))
    (checkpoint / "loop" / "config.json").write_text(json.dumps({"injection": "orthoinj", "ortho_eps": 1e-6}))
    save_file(state, str(checkpoint / "model.safetensors"))
    save_file(loop, str(checkpoint / "loop" / "weights.safetensors"))
    for depth in (1, 2, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        looped, config = reference.load_looped_model(checkpoint, device="cpu", dtype=torch.float32)
        keyword = reference.cache_keyword(looped.forward)
        with torch.inference_mode():
            full = looped(input_ids=ids).logits[0]
            cached = {keyword: DynamicCache(config=config), "use_cache": True}
            steps = [looped(input_ids=ids[:, :PREFILL], **cached).logits[0]]
            steps += [looped(input_ids=ids[:, i:i + 1], **cached).logits[0] for i in range(PREFILL, TOKENS)]
        steps = torch.cat(steps)
        print(f"depth {depth}: {len(looped.model.layers)} slots, |logits| {full.abs().max():.3f}, full vs cached {(full - steps).abs().max():.2e}")
        expected[f"logits_depth{depth}"] = full.contiguous()
        expected[f"cached_depth{depth}"] = steps.contiguous()
    injection = looped.loop_injection
    state["loop.projection.weight"] = loop["projection.weight"].contiguous()
    state["loop.scale"] = injection.scale.contiguous()
    state["loop.decay"] = injection.decay.contiguous()
    state["loop.initial_state"] = injection.initial_state.contiguous()
save_file(state, str(out / "ace_flash_lm_tiny.safetensors"))
save_file(expected, str(out / "ace_flash_lm_tiny_expected.safetensors"))
(out / "ace_flash_lm_tiny_config.json").write_text(json.dumps({"text_config": text}, indent=1) + "\n")
print(f"torch {torch.__version__}, transformers {transformers.__version__}")
