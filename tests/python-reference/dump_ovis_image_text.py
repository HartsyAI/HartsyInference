"""Reference rows of Ovis-Image's text encoder on the REAL Ovis2.5 language-tower weights (OvisImageTextEncoderRealWeightsTests).

`transformers.Qwen3Model` (>= 4.51) is the upstream encoder; where it is not installed (the host has 4.41) this runs the same
computation in plain torch, float32 on CPU: RMSNorm, per-head q/k RMSNorm, split-half rotary (theta 1e6), grouped-query causal attention,
SwiGLU, final RMSNorm. It takes the ids of one fixture prompt (`ovis_image_tokens.json`, written by dump_ovis_image_tokens.py from
the model's own tokenizer), returns the post-norm last hidden state and keeps rows 28 onward, as `OvisImagePipeline` does.

    python -I tests/python-reference/dump_ovis_image_text.py --weights <ovis_2.5.safetensors> --tokens tests/HartsyInference.Diffusion.Tests/Fixtures/ovis_image_tokens.json --case 2 --out <rows.safetensors>

The output is the reference the real-weight test reads through HARTSY_OVIS_TEXT_ROWS (kept outside the repository).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM, EPS, THETA, SKIP = 2048, 28, 16, 8, 128, 1e-6, 1_000_000.0, 28


def rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--case", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ids = json.loads(args.tokens.read_text(encoding="utf-8"))["cases"][args.case]["ids"]
    n = len(ids)
    with safe_open(str(args.weights), framework="pt") as f:
        w = lambda name: f.get_tensor(name).to(torch.float32)
        h = w("model.embed_tokens.weight")[torch.tensor(ids)].unsqueeze(0)  # [1, n, hidden]
        inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
        freqs = torch.outer(torch.arange(n, dtype=torch.float32), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]  # [1, 1, n, head_dim]
        mask = torch.full((n, n), float("-inf")).triu(1)
        for i in range(LAYERS):
            p = f"model.layers.{i}"
            x = rms(h, w(f"{p}.input_layernorm.weight"))
            q = (x @ w(f"{p}.self_attn.q_proj.weight").T).view(1, n, HEADS, HEAD_DIM)
            k = (x @ w(f"{p}.self_attn.k_proj.weight").T).view(1, n, KV_HEADS, HEAD_DIM)
            v = (x @ w(f"{p}.self_attn.v_proj.weight").T).view(1, n, KV_HEADS, HEAD_DIM).transpose(1, 2)
            q = rms(q, w(f"{p}.self_attn.q_norm.weight")).transpose(1, 2)
            k = rms(k, w(f"{p}.self_attn.k_norm.weight")).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            k = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
            v = v.repeat_interleave(HEADS // KV_HEADS, dim=1)
            attn = torch.softmax(q @ k.transpose(-1, -2) / HEAD_DIM ** 0.5 + mask, dim=-1) @ v
            h = h + attn.transpose(1, 2).reshape(1, n, HEADS * HEAD_DIM) @ w(f"{p}.self_attn.o_proj.weight").T
            x = rms(h, w(f"{p}.post_attention_layernorm.weight"))
            gate = x @ w(f"{p}.mlp.gate_proj.weight").T
            up = x @ w(f"{p}.mlp.up_proj.weight").T
            h = h + (torch.nn.functional.silu(gate) * up) @ w(f"{p}.mlp.down_proj.weight").T
        h = rms(h, w("model.norm.weight"))
    save_file({"rows": h[0, SKIP:].contiguous(), "ids": torch.tensor(ids, dtype=torch.int32)}, str(args.out))
    print("rows", tuple(h[0, SKIP:].shape), float(h[0, SKIP:].abs().mean()))


if __name__ == "__main__":
    main()
