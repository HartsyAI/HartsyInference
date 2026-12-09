"""Tiny LongCat-Image fixture for the C# parity tests (LongCatImageParityTests).

LongCat-Image's transformer is diffusers' Flux transformer with three differences (diffusers main,
transformer_longcat_image.py at 1b352f6e): no pooled-text branch and no guidance embedder (its timestep embedder is named
`time_embed`), and its own position ids (pipeline_longcat_image.py `prepare_pos_ids`: text [0, i, i]; target image
[1, T + row, T + col]; an edit reference [2, T + row, T + col], T the text length). The installed diffusers (0.35.1) has no
LongCat class, so the reference is `FluxTransformer2DModel` with its pooled branch zeroed (its contribution is then exactly
the zero vector), fed LongCat's position ids; the saved weights are renamed to LongCat's keys. It also saves the pipeline's
CFG renorm applied to random velocities and the scheduler's sigmas for the base and Edit-Turbo scheduler configs.

    python -I tests/python-reference/dump_longcat_image_tiny.py --out tests/HartsyInference.Diffusion.Tests/Fixtures/longcat_image_tiny

Everything is float32 on CPU; meta.json records the torch and diffusers versions.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel

HIDDEN_HEADS, HEAD_DIM, CHANNELS, CONTEXT, TEXT_LEN = 2, 16, 16, 24, 512  # 512 text rows, as the released pipeline: image ids start at 512
GRID_H, GRID_W = 2, 3
SIGMA = 0.6
LOW_SIGMA = 0.001  # timestep phase under 1 rad: no sinusoid rounding, so the remaining gap is the float floor
AXES = (4, 6, 6)

# scheduler_config.json of meituan-longcat/LongCat-Image (base) and LongCat-Image-Edit-Turbo, num_train_timesteps 1000.
BASE_SCHEDULER = {"num_train_timesteps": 1000, "shift": 3.0, "use_dynamic_shifting": True, "base_shift": 0.5,
                  "max_shift": 1.15, "base_image_seq_len": 256, "max_image_seq_len": 4096}
TURBO_SCHEDULER = {"num_train_timesteps": 1000, "shift": 1.0, "use_dynamic_shifting": True, "base_shift": 1.15,
                   "max_shift": 1.15, "base_image_seq_len": 256, "max_image_seq_len": 4096}


def prepare_pos_ids(modality_id, kind, start=(0, 0), num_token=None, height=None, width=None):
    """pipeline_longcat_image.py `prepare_pos_ids`, verbatim."""
    if kind == "text":
        pos_ids = torch.zeros(num_token, 3)
        pos_ids[..., 0] = modality_id
        pos_ids[..., 1] = torch.arange(num_token) + start[0]
        pos_ids[..., 2] = torch.arange(num_token) + start[1]
    else:
        pos_ids = torch.zeros(height, width, 3)
        pos_ids[..., 0] = modality_id
        pos_ids[..., 1] = pos_ids[..., 1] + torch.arange(height)[:, None] + start[0]
        pos_ids[..., 2] = pos_ids[..., 2] + torch.arange(width)[None, :] + start[1]
        pos_ids = pos_ids.reshape(height * width, 3)
    return pos_ids


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def sigmas_for(config, tokens, steps):
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
    sigmas = np.linspace(1.0, 1.0 / steps, steps)
    mu = calculate_shift(tokens, config["base_image_seq_len"], config["max_image_seq_len"], config["base_shift"], config["max_shift"])
    scheduler.set_timesteps(steps, sigmas=sigmas, mu=mu)
    return scheduler.sigmas.clone(), scheduler.timesteps.clone(), mu


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out, sigma = args.out, SIGMA
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)

    model = FluxTransformer2DModel(
        patch_size=1, in_channels=CHANNELS, num_layers=2, num_single_layers=3, attention_head_dim=HEAD_DIM,
        num_attention_heads=HIDDEN_HEADS, joint_attention_dim=CONTEXT, pooled_projection_dim=8, guidance_embeds=False,
        axes_dims_rope=AXES).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
        # Zero the pooled branch: Linear2(SiLU(Linear1(0))) = bias2 = 0, so temb is the timestep embedding alone.
        for name, p in model.named_parameters():
            if "time_text_embed.text_embedder" in name:
                p.zero_()

    n_target = GRID_H * GRID_W
    noise = torch.randn(1, n_target, CHANNELS)
    ref_tokens = torch.randn(1, n_target, CHANNELS)
    cond = torch.randn(1, TEXT_LEN, CONTEXT)
    pooled = torch.zeros(1, 8)
    txt_ids = prepare_pos_ids(0, "text", num_token=TEXT_LEN)
    img_ids = prepare_pos_ids(1, "image", start=(TEXT_LEN, TEXT_LEN), height=GRID_H, width=GRID_W)
    ref_ids = prepare_pos_ids(2, "image", start=(TEXT_LEN, TEXT_LEN), height=GRID_H, width=GRID_W)

    with torch.no_grad():
        velocity = model(hidden_states=noise, timestep=torch.tensor([sigma]), encoder_hidden_states=cond,
                         pooled_projections=pooled, txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0]
        both = torch.cat([noise, ref_tokens], dim=1)
        velocity_ref = model(hidden_states=both, timestep=torch.tensor([sigma]), encoder_hidden_states=cond,
                             pooled_projections=pooled, txt_ids=txt_ids, img_ids=torch.cat([img_ids, ref_ids], dim=0),
                             return_dict=False)[0][:, :n_target]

    with torch.no_grad():
        model64 = copy.deepcopy(model).double()
        velocity_f64 = model64(hidden_states=noise.double(), timestep=torch.tensor([sigma]).double(), encoder_hidden_states=cond.double(),
                               pooled_projections=pooled.double(), txt_ids=txt_ids.double(), img_ids=img_ids.double(), return_dict=False)[0]

    with torch.no_grad():
        velocity_low = model(hidden_states=noise, timestep=torch.tensor([LOW_SIGMA]), encoder_hidden_states=cond,
                             pooled_projections=pooled, txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0]

    state = {}
    for key, value in model.state_dict().items():
        if "time_text_embed.text_embedder" in key:
            continue
        state[key.replace("time_text_embed.", "time_embed.")] = value.detach().clone().contiguous()
    save_file(state, str(out / "weights.safetensors"))

    cfg_cond, cfg_uncond = torch.randn(1, n_target, CHANNELS), torch.randn(1, n_target, CHANNELS)
    guidance = 4.0
    guided = cfg_uncond + guidance * (cfg_cond - cfg_uncond)
    cond_norm = torch.norm(cfg_cond, dim=-1, keepdim=True)
    noise_norm = torch.norm(guided, dim=-1, keepdim=True)
    renorm = guided * (cond_norm / (noise_norm + 1e-8)).clamp(min=0.0, max=1.0)

    tensors = {
        "noise": noise, "ref_tokens": ref_tokens, "cond": cond, "txt_ids": txt_ids, "img_ids": img_ids, "ref_ids": ref_ids,
        "velocity": velocity, "velocity_ref": velocity_ref, "velocity_f64": velocity_f64.float(), "velocity_low": velocity_low,
        "cfg_cond": cfg_cond, "cfg_uncond": cfg_uncond, "cfg_renorm": renorm, "cfg_plain": guided,
    }
    schedules = {}
    for name, config in (("base", BASE_SCHEDULER), ("turbo", TURBO_SCHEDULER)):
        for tokens in (n_target, 1024, 4096):
            sigmas, timesteps, mu = sigmas_for(config, tokens, 5)
            tensors[f"sigmas_{name}_{tokens}"] = sigmas.float()
            tensors[f"timesteps_{name}_{tokens}"] = timesteps.float()
            schedules[f"{name}_{tokens}"] = {"mu": mu}
    save_file({k: v.detach().float().contiguous() for k, v in tensors.items()}, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps({
        "torch": torch.__version__, "diffusers": diffusers.__version__, "sigma": sigma, "low_sigma": LOW_SIGMA, "guidance": guidance,
        "heads": HIDDEN_HEADS, "head_dim": HEAD_DIM, "channels": CHANNELS, "context": CONTEXT, "text_len": TEXT_LEN,
        "grid": [GRID_H, GRID_W], "axes": list(AXES), "double_blocks": 2, "single_blocks": 3, "schedules": schedules,
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
