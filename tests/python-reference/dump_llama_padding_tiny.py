"""Tiny transformers Qwen3 fixture for the padding-row conventions of `LlamaStyleEncoder` (LlamaStyleEncoderPaddingParityTests).

A right-padded prompt goes through a random 3-layer `Qwen3Model` twice. Both runs pass the attention mask, so no token
attends to a padding key; they differ in the rotary position of the padding rows:

  sequential    attention_mask only. transformers then uses positions 0..L-1 (`modeling_qwen3.py`, `position_ids = cache_position`
                in 4.57.6), so a padding row sits at its own index. This is how diffusers' `Flux2KleinPipeline._get_qwen3_prompt_embeds`
                and iris-z-sdk's `Qwen3Embedder.forward` call the encoder.
  mask_derived  attention_mask and `position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)`, so every padding row sits
                at position 1. This is the expression ComfyUI's `Flux3Qwen3VL.forward` passes (comfy/text_encoders/flux.py @ a5e95e6)
                and what transformers' Qwen3-VL `get_rope_index` derives for text-only input.

Saved: the model's weights under their own names, and per case the ids, the valid length and the two tap-major `[L, K*H]`
feature blocks for hidden states 1 and 2 (intermediate states, before the final norm). Everything is float32 on the CPU.

Cases, by valid length of 12. Only the first and third tell the conventions apart:

  5   seven padding rows, each at its own index or all at position 1.
  1   cannot discriminate: every padding row attends the one real key with weight 1, whatever its rotary position.
  11  one padding row, at index 11 or at position 1.
  12  no padding: both conventions and the unmasked encode are the same thing.

    python tests/python-reference/dump_llama_padding_tiny.py --out tests/HartsyInference.LLM.Tests/Fixtures/LlamaPadding

Needs torch, safetensors and transformers with Qwen3 (4.57.6 was used; meta.json records the versions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, INTERMEDIATE, VOCAB = 32, 3, 4, 2, 8, 48, 64
SEQ_LEN, PAD_ID, TAPS = 12, 0, (1, 2)
VALID_LENGTHS = (5, 1, 11, 12)


def randomize(model: torch.nn.Module, generator: torch.Generator) -> None:
    """Weights wide enough that attention is far from uniform, so a wrong rotary position moves the output."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.copy_(1.0 + 0.4 * (torch.rand(parameter.shape, generator=generator) - 0.5))
            elif name == "embed_tokens.weight":
                parameter.copy_(0.5 * torch.randn(parameter.shape, generator=generator))
            else:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))


def taps(model: Qwen3Model, ids: torch.Tensor, mask: torch.Tensor, position_ids: torch.Tensor | None) -> torch.Tensor:
    out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, output_hidden_states=True, use_cache=False)
    return torch.cat([out.hidden_states[k] for k in TAPS], dim=-1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    config = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, max_position_embeddings=64,
        rope_theta=1_000_000.0, rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, pad_token_id=PAD_ID,
    )
    generator = torch.Generator().manual_seed(20261202)
    model = Qwen3Model(config).eval().float()
    randomize(model, generator)

    tensors: dict[str, torch.Tensor] = {}
    worst_gap = 0.0
    with torch.no_grad():
        for case, valid in enumerate(VALID_LENGTHS):
            ids = torch.full((1, SEQ_LEN), PAD_ID, dtype=torch.long)
            ids[0, :valid] = torch.randint(1, VOCAB, (valid,), generator=generator)
            mask = (torch.arange(SEQ_LEN) < valid).long().unsqueeze(0)
            sequential = taps(model, ids, mask, None)
            explicit = taps(model, ids, mask, torch.arange(SEQ_LEN).unsqueeze(0))
            if not torch.equal(sequential, explicit):
                raise SystemExit("attention_mask alone did not give positions 0..L-1; this transformers derives them otherwise")
            derived_positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
            mask_derived = taps(model, ids, mask, derived_positions)
            if not torch.allclose(sequential[:valid], mask_derived[:valid], rtol=0, atol=1e-5):
                raise SystemExit("the real tokens moved with the padding position; padding keys are not masked")
            if valid < SEQ_LEN - 1:
                # Position 1 is the first padding row's own index only when one real token precedes it.
                worst_gap = max(worst_gap, float((sequential[valid + 1:] - mask_derived[valid + 1:]).abs().max()))
            tensors[f"case{case}.input_ids"] = ids[0].to(torch.int32)
            tensors[f"case{case}.valid_length"] = torch.tensor([valid], dtype=torch.int32)
            tensors[f"case{case}.sequential"] = sequential.contiguous()
            tensors[f"case{case}.mask_derived"] = mask_derived.contiguous()
    if worst_gap < 1e-2:
        raise SystemExit(f"the two conventions differ by only {worst_gap}; the fixture would not tell them apart")

    save_file({name: value.detach().float().contiguous() for name, value in model.state_dict().items()},
              str(args.out / "weights.safetensors"))
    save_file(tensors, str(args.out / "expected.safetensors"))
    meta = {
        "torch": torch.__version__, "transformers": transformers.__version__, "seed": 20261202,
        "hidden": HIDDEN, "layers": LAYERS, "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "intermediate": INTERMEDIATE, "vocab": VOCAB, "seq_len": SEQ_LEN, "pad_id": PAD_ID, "taps": list(TAPS),
        "valid_lengths": list(VALID_LENGTHS), "padding_rows_max_abs_between_conventions": worst_gap,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
