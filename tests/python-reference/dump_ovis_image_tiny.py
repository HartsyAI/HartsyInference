"""Tiny Ovis-Image DiT reference fixture for the C# parity tests (OvisImageTransformerParityTests).

Builds a random tiny `OvisImageTransformer2DModel` from the UNMODIFIED upstream diffusers source file
(`src/diffusers/models/transformers/transformer_ovis_image.py`, last changed in huggingface/diffusers 0905b667), runs one
forward at sigma 0.6, and saves the weights in the BFL / ComfyUI layout the engine loads (`ovis_image_bf16.safetensors`:
`double_blocks.*`, `single_blocks.*`, `txt_norm.scale`, gate/up/down MLPs), the inputs and the reference velocity.

The weights are rounded to BF16 first and the reference runs on exactly those values, in float32 on CPU. Run it with any
Python that has torch, safetensors and diffusers>=0.35 (a newer diffusers already ships the file; this script reads the
copy you pass so the result is tied to a known source, whose sha256 goes into meta.json):

    python -I tests/python-reference/dump_ovis_image_tiny.py --source <transformer_ovis_image.py> --out tests/HartsyInference.Diffusion.Tests/Fixtures/ovis_image_tiny

The module imports a few helpers newer than diffusers 0.35.1 (`apply_lora_scale`, `maybe_adjust_dtype_for_device`);
both are shimmed below (a no-op decorator and the identity on CPU), and `dispatch_attention_fn` drops the newer
`parallel_config` argument; none of that touches the forward math.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

import diffusers
import diffusers.utils as du
from diffusers.models import attention_dispatch as dad
from diffusers.utils import torch_utils as dtu

HIDDEN_HEADS, HEAD_DIM = 2, 32
AXES = (8, 12, 12)
LAYERS, SINGLE_LAYERS = 2, 2
IN_CHANNELS, CONTEXT_DIM = 16, 24
TEXT_LEN, GRID_H, GRID_W = 5, 2, 3
SIGMA = 0.6


def load_module(source: Path):
    if not hasattr(du, "apply_lora_scale"):
        du.apply_lora_scale = lambda *_a, **_k: (lambda fn: fn)
    if not hasattr(dtu, "maybe_adjust_dtype_for_device"):
        dtu.maybe_adjust_dtype_for_device = lambda dtype, _device: dtype
    original_dispatch = dad.dispatch_attention_fn
    # Newer diffusers passes parallel_config (context parallelism); a single CPU process has none, so drop it.
    dad.dispatch_attention_fn = lambda *a, parallel_config=None, **k: original_dispatch(*a, **k)
    text = source.read_text(encoding="utf-8")
    text = text.replace("from ...", "from diffusers.").replace("from ..", "from diffusers.models.")
    spec = importlib.util.spec_from_loader("ovis_ref", loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ovis_ref"] = module
    exec(compile(text, str(source), "exec"), module.__dict__)
    return module


def randomize(model: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm_q.weight") or name.endswith("norm_k.weight") or "norm_added" in name or name.endswith("context_embedder_norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=gen))
            else:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen))
            p.copy_(p.to(torch.bfloat16).to(torch.float32))


def to_bfl(sd: dict[str, torch.Tensor], doubles: int, singles: int, hidden: int) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    t = lambda k: sd[k]
    out["img_in.weight"], out["img_in.bias"] = t("x_embedder.weight"), t("x_embedder.bias")
    out["txt_in.weight"], out["txt_in.bias"] = t("context_embedder.weight"), t("context_embedder.bias")
    out["txt_norm.scale"] = t("context_embedder_norm.weight")
    for a, b in (("linear_1", "in_layer"), ("linear_2", "out_layer")):
        out[f"time_in.{b}.weight"] = t(f"timestep_embedder.{a}.weight")
        out[f"time_in.{b}.bias"] = t(f"timestep_embedder.{a}.bias")
    # diffusers AdaLayerNormContinuous chunks [scale, shift]; BFL stores [shift, scale].
    for kind in ("weight", "bias"):
        scale, shift = t(f"norm_out.linear.{kind}").chunk(2, dim=0)
        out[f"final_layer.adaLN_modulation.1.{kind}"] = torch.cat([shift, scale], dim=0)
        out[f"final_layer.linear.{kind}"] = t(f"proj_out.{kind}")
    for i in range(doubles):
        p, q = f"transformer_blocks.{i}", f"double_blocks.{i}"
        for kind in ("weight", "bias"):
            out[f"{q}.img_mod.lin.{kind}"] = t(f"{p}.norm1.linear.{kind}")
            out[f"{q}.txt_mod.lin.{kind}"] = t(f"{p}.norm1_context.linear.{kind}")
            out[f"{q}.img_attn.qkv.{kind}"] = torch.cat([t(f"{p}.attn.to_{c}.{kind}") for c in "qkv"], dim=0)
            out[f"{q}.txt_attn.qkv.{kind}"] = torch.cat([t(f"{p}.attn.add_{c}_proj.{kind}") for c in "qkv"], dim=0)
            out[f"{q}.img_attn.proj.{kind}"] = t(f"{p}.attn.to_out.0.{kind}")
            out[f"{q}.txt_attn.proj.{kind}"] = t(f"{p}.attn.to_add_out.{kind}")
            for ff, name in (("ff", "img_mlp"), ("ff_context", "txt_mlp")):
                up, gate = t(f"{p}.{ff}.net.0.proj.{kind}").chunk(2, dim=0)  # SwiGLU: value first, gate second
                out[f"{q}.{name}.up_proj.{kind}"] = up
                out[f"{q}.{name}.gate_proj.{kind}"] = gate
                out[f"{q}.{name}.down_proj.{kind}"] = t(f"{p}.{ff}.net.2.{kind}")
        out[f"{q}.img_attn.norm.query_norm.scale"] = t(f"{p}.attn.norm_q.weight")
        out[f"{q}.img_attn.norm.key_norm.scale"] = t(f"{p}.attn.norm_k.weight")
        out[f"{q}.txt_attn.norm.query_norm.scale"] = t(f"{p}.attn.norm_added_q.weight")
        out[f"{q}.txt_attn.norm.key_norm.scale"] = t(f"{p}.attn.norm_added_k.weight")
    for i in range(singles):
        p, q = f"single_transformer_blocks.{i}", f"single_blocks.{i}"
        for kind in ("weight", "bias"):
            out[f"{q}.modulation.lin.{kind}"] = t(f"{p}.norm.linear.{kind}")
            out[f"{q}.linear1.{kind}"] = torch.cat(
                [t(f"{p}.attn.to_q.{kind}"), t(f"{p}.attn.to_k.{kind}"), t(f"{p}.attn.to_v.{kind}"), t(f"{p}.proj_mlp.{kind}")], dim=0)
            out[f"{q}.linear2.{kind}"] = t(f"{p}.proj_out.{kind}")
        out[f"{q}.norm.query_norm.scale"] = t(f"{p}.attn.norm_q.weight")
        out[f"{q}.norm.key_norm.scale"] = t(f"{p}.attn.norm_k.weight")
    return {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    module = load_module(args.source)
    torch.manual_seed(0)
    model = module.OvisImageTransformer2DModel(
        patch_size=1, in_channels=IN_CHANNELS, out_channels=None, num_layers=LAYERS, num_single_layers=SINGLE_LAYERS,
        attention_head_dim=HEAD_DIM, num_attention_heads=HIDDEN_HEADS, joint_attention_dim=CONTEXT_DIM,
        axes_dims_rope=AXES,
    ).eval()
    randomize(model, seed=1234)
    hidden = HIDDEN_HEADS * HEAD_DIM

    gen = torch.Generator().manual_seed(99)
    latents = torch.randn(1, GRID_H * GRID_W, IN_CHANNELS, generator=gen)
    context = torch.randn(1, TEXT_LEN, CONTEXT_DIM, generator=gen)
    # The pipeline's ids: text [0, i, i], image [0, row, col]; the transformer multiplies the timestep by 1000.
    txt_ids = torch.zeros(TEXT_LEN, 3)
    txt_ids[:, 1] = torch.arange(TEXT_LEN)
    txt_ids[:, 2] = torch.arange(TEXT_LEN)
    img_ids = torch.zeros(GRID_H, GRID_W, 3)
    img_ids[..., 1] = torch.arange(GRID_H)[:, None]
    img_ids[..., 2] = torch.arange(GRID_W)[None, :]
    img_ids = img_ids.reshape(-1, 3)
    with torch.no_grad():
        velocity = model(
            hidden_states=latents, encoder_hidden_states=context, timestep=torch.tensor([SIGMA]),
            img_ids=img_ids, txt_ids=txt_ids, return_dict=False,
        )[0]

    save_file(to_bfl(model.state_dict(), LAYERS, SINGLE_LAYERS, hidden), str(args.out / "weights.safetensors"))
    save_file({"latents": latents, "context": context}, str(args.out / "inputs.safetensors"))
    save_file({"velocity": velocity.contiguous()}, str(args.out / "expected.safetensors"))
    (args.out / "meta.json").write_text(json.dumps({
        "source_file": "src/diffusers/models/transformers/transformer_ovis_image.py",
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "diffusers_commit_of_source": "0905b667fe3f37f43b6ef9c6e05ad20636206938",
        "diffusers_version_used": diffusers.__version__,
        "torch_version": torch.__version__,
        "config": {"hidden": hidden, "heads": HIDDEN_HEADS, "head_dim": HEAD_DIM, "double": LAYERS, "single": SINGLE_LAYERS,
                   "axes": list(AXES), "in_channels": IN_CHANNELS, "context_dim": CONTEXT_DIM, "text_len": TEXT_LEN, "grid": [GRID_H, GRID_W], "sigma": SIGMA},
        "weights_dtype": "bfloat16 (reference ran on these exact values, float32, CPU)",
    }, indent=2))
    print("velocity", tuple(velocity.shape), float(velocity.abs().mean()))


if __name__ == "__main__":
    main()
