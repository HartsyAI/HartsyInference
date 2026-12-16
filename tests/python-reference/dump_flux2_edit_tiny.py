"""Tiny diffusers Flux2 reference-edit fixture for the C# parity tests (Flux2EditParityTests).

Builds a random tiny diffusers `Flux2Transformer2DModel` (hidden 32, 1 double + 2 single blocks, the layout and key
names the Open Vision Banana release ships), runs it the way `Flux2KleinPipeline` does with one reference image
(target ids T=0, reference ids T=10, shared timestep, CFG against a second prompt, FlowMatchEuler with the base repo's
scheduler config and compute_empirical_mu), and saves the weights, inputs, per-call velocities, per-step latents and
the sigma schedules. Run in a CPU container with torch, safetensors and diffusers (`pip install 'diffusers>=0.37'`; the project's `hartsy-ref:cpu` image is local to
the maintainers' machine, any equivalent works):

    python tests/python-reference/dump_flux2_edit_tiny.py --out tests/HartsyInference.Diffusion.Tests/Fixtures/flux2_edit_tiny

Everything is float32 on CPU. meta.json records the torch and diffusers versions used.

`--stages <folder>` does not rebuild the fixture. It reads the committed weights and inputs, writes every intermediate
of the sigma-0.6 reference call in float32 and float64 to `<folder>/stages.safetensors` (with the float32-vs-float64
relative RMS of each stage in `stages.json`), and rewrites `timestep_sinusoid.safetensors` in the fixture. That is how
a float32 gap is bisected: the first stage where the engine leaves diffusers' own float32-vs-float64 distance.

`--text-to-image` does not rebuild the fixture either. From the committed weights and inputs it writes the two loops
FLUX.2 Klein 9B runs without a photo (distilled: 4 steps, no guidance; base: 3 steps, true CFG 4.0) to
`text_to_image.safetensors`, and the same weights under BFL's single-file names to `weights_bfl.safetensors`, checked
by converting them back with diffusers' own single-file converter.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

import diffusers
from diffusers import Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler

# The FLUX.2 klein base repos' scheduler_config.json (black-forest-labs/FLUX.2-klein-base-4B @ a3b4f48).
SCHEDULER_CONFIG = {
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 3.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

PAT_H, PAT_W, CHANNELS, CONTEXT, TEXT_LEN = 2, 3, 8, 12, 5
STEPS, GUIDANCE = 3, 3.5


def timesteps_and_sigmas(tokens: int, steps: int):
    # Imported here: the pipeline module needs transformers, which the stage dump does not.
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG)
    sigmas = np.linspace(1.0, 1 / steps, steps)
    mu = compute_empirical_mu(image_seq_len=tokens, num_steps=steps)
    scheduler.set_timesteps(steps, sigmas=sigmas, mu=mu)
    return scheduler, mu


def save_sinusoid(fixture: Path, sinusoid: torch.Tensor) -> None:
    """diffusers' own timestep sinusoid of the sigma-0.6 call. Flux2EditParityTests feeds it to the engine, so that the
    rest of the forward is compared at the float32 floor; the header records the build that wrote it, because float32
    `exp` is not the same in every build."""
    save_file({"sigma0p6": sinusoid.detach().float().contiguous()}, str(fixture / "timestep_sinusoid.safetensors"),
              metadata={"torch": torch.__version__, "diffusers": diffusers.__version__})


def dump_stages(fixture: Path, stages_out: Path) -> None:
    """Every intermediate of the fixture's reference call (sigma 0.6, target + one reference), in float32 and float64.

    Reads the committed weights and inputs instead of re-randomising, so the stages belong to the fixture whatever
    torch build runs this. Keys are `<dtype>/<module>.in`, `<dtype>/<module>.out` (`.out0`, `.out1` for a tuple), plus
    `<dtype>/timestep` (the scaled timestep the sinusoid sees). diffusers builds the sinusoid in float32 even in a
    float64 model (`get_timestep_embedding` uses a float32 arange and `timesteps.float()`), so `f64/…time_proj.out` is
    float32-accurate only, and everything downstream of it is float64 arithmetic on that float32 sinusoid.
    """
    from safetensors.torch import load_file

    weights = load_file(str(fixture / "weights.safetensors"))
    inputs = load_file(str(fixture / "reference.safetensors"))
    packed_noise = inputs["noise"].flatten(2).transpose(1, 2).contiguous()
    tensors: dict[str, torch.Tensor] = {}
    floors: dict[str, float] = {}

    def run(dtype: torch.dtype, tag: str) -> None:
        model = Flux2Transformer2DModel(
            patch_size=1, in_channels=CHANNELS, num_layers=1, num_single_layers=2, attention_head_dim=16,
            num_attention_heads=2, joint_attention_dim=CONTEXT, timestep_guidance_channels=256, mlp_ratio=3.0,
            axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, eps=1e-6, guidance_embeds=False,
        ).eval()
        model.load_state_dict(weights)
        model = model.to(dtype)

        def keep(name: str, value) -> None:
            if isinstance(value, torch.Tensor):
                tensors[f"{tag}/{name}"] = value.detach().clone().contiguous()
            elif isinstance(value, (tuple, list)):
                for i, item in enumerate(value):
                    if isinstance(item, torch.Tensor):
                        tensors[f"{tag}/{name}{i}"] = item.detach().clone().contiguous()

        def hook(name: str):
            def record(_module, args, kwargs, output):
                if args:
                    keep(f"{name}.in", args[0])
                for key, value in kwargs.items():
                    keep(f"{name}.in.{key}", value)
                keep(f"{name}.out", output)
            return record

        for name, module in model.named_modules():
            if name:
                module.register_forward_hook(hook(name), with_kwargs=True)
        timestep = torch.tensor([0.6], dtype=dtype)
        tensors[f"{tag}/timestep"] = (timestep.to(dtype) * 1000).clone()
        with torch.no_grad():
            velocity = model(
                hidden_states=torch.cat([packed_noise, inputs["ref_tokens"]], dim=1).to(dtype),
                encoder_hidden_states=inputs["cond"].to(dtype), timestep=timestep, img_ids=inputs["img_ids"].to(dtype),
                txt_ids=inputs["txt_ids"].to(dtype), guidance=None, return_dict=False)[0]
        tensors[f"{tag}/velocity"] = velocity.clone()

    run(torch.float32, "f32")
    run(torch.float64, "f64")
    for key in sorted(k for k in tensors if k.startswith("f32/")):
        other = tensors.get("f64/" + key[4:])
        if other is None or not other.is_floating_point() or other.shape != tensors[key].shape:
            continue
        norm = float(other.norm())
        if norm > 0:
            floors[key[4:]] = float((tensors[key].double() - other).norm()) / norm
    save_sinusoid(fixture, tensors["f32/time_guidance_embed.time_proj.out"])
    stages_out.mkdir(parents=True, exist_ok=True)
    save_file({k: v for k, v in tensors.items() if v.is_floating_point()}, str(stages_out / "stages.safetensors"))
    (stages_out / "stages.json").write_text(json.dumps({
        "torch": torch.__version__, "diffusers": diffusers.__version__,
        "committedVelocityVsThisF32RelRms": float((tensors["f32/velocity"] - inputs["velocity_ref_sigma0p6"]).norm()
                                                  / inputs["velocity_ref_sigma0p6"].norm()),
        "f32VsF64RelRms": floors,
    }, indent=1))
    print("wrote", stages_out, "stages", len(tensors))


def to_bfl_names(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The diffusers weights under the names and fusions of BFL's single file: the inverse of diffusers'
    `convert_flux2_transformer_checkpoint_to_diffusers`, which main asserts by converting back."""
    top = {"x_embedder": "img_in", "context_embedder": "txt_in",
           "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
           "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
           "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
           "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
           "single_stream_modulation.linear": "single_stream_modulation.lin", "proj_out": "final_layer.linear"}
    double = {"attn.norm_q.weight": "img_attn.norm.query_norm.scale", "attn.norm_k.weight": "img_attn.norm.key_norm.scale",
              "attn.to_out.0.weight": "img_attn.proj.weight", "ff.linear_in.weight": "img_mlp.0.weight",
              "ff.linear_out.weight": "img_mlp.2.weight", "attn.norm_added_q.weight": "txt_attn.norm.query_norm.scale",
              "attn.norm_added_k.weight": "txt_attn.norm.key_norm.scale", "attn.to_add_out.weight": "txt_attn.proj.weight",
              "ff_context.linear_in.weight": "txt_mlp.0.weight", "ff_context.linear_out.weight": "txt_mlp.2.weight"}
    single = {"attn.to_qkv_mlp_proj.weight": "linear1.weight", "attn.to_out.weight": "linear2.weight",
              "attn.norm_q.weight": "norm.query_norm.scale", "attn.norm_k.weight": "norm.key_norm.scale"}
    fused = {"attn.to_q.weight": ("img_attn.qkv.weight", ("attn.to_q", "attn.to_k", "attn.to_v")),
             "attn.add_q_proj.weight": ("txt_attn.qkv.weight", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"))}
    out: dict[str, torch.Tensor] = {}
    for key, value in weights.items():
        if key.startswith("transformer_blocks."):
            _, block, rest = key.split(".", 2)
            if rest in fused:
                name, parts = fused[rest]
                out[f"double_blocks.{block}.{name}"] = torch.cat(
                    [weights[f"transformer_blocks.{block}.{part}.weight"] for part in parts], dim=0)
            elif rest in double:
                out[f"double_blocks.{block}.{double[rest]}"] = value
            elif not any(rest == f"{part}.weight" for _, parts in fused.values() for part in parts):
                raise KeyError(key)
        elif key.startswith("single_transformer_blocks."):
            _, block, rest = key.split(".", 2)
            out[f"single_blocks.{block}.{single[rest]}"] = value
        elif key == "norm_out.linear.weight":
            scale, shift = value.chunk(2, dim=0)
            out["final_layer.adaLN_modulation.1.weight"] = torch.cat([shift, scale], dim=0)
        else:
            out[top[key.removesuffix(".weight")] + ".weight"] = value
    return out


def dump_text_to_image(fixture: Path) -> None:
    """The loops `Flux2KleinPipeline` runs with no image, distilled (one pass) and base (true CFG), and the BFL-named weights."""
    from safetensors.torch import load_file
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers

    weights = load_file(str(fixture / "weights.safetensors"))
    inputs = load_file(str(fixture / "reference.safetensors"))
    bfl = to_bfl_names(weights)
    back = convert_flux2_transformer_checkpoint_to_diffusers({k: v.clone() for k, v in bfl.items()})
    assert back.keys() == weights.keys() and all(torch.equal(back[k], weights[k]) for k in weights), "BFL names do not convert back"
    save_file({k: v.clone().contiguous() for k, v in bfl.items()}, str(fixture / "weights_bfl.safetensors"))

    model = Flux2Transformer2DModel(
        patch_size=1, in_channels=CHANNELS, num_layers=1, num_single_layers=2, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=CONTEXT, timestep_guidance_channels=256, mlp_ratio=3.0,
        axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, eps=1e-6, guidance_embeds=False,
    ).eval()
    model.load_state_dict(weights)
    grid = PAT_H * PAT_W
    packed_noise = inputs["noise"].flatten(2).transpose(1, 2).contiguous()
    tensors: dict[str, torch.Tensor] = {}
    for name, steps, guidance in [("distilled", 4, 1.0), ("base", 3, 4.0)]:
        scheduler, mu = timesteps_and_sigmas(grid, steps)
        tensors[f"{name}_sigmas"] = scheduler.sigmas.clone()
        latents = packed_noise.clone()
        for i, t in enumerate(scheduler.timesteps):
            def velocity(text: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    return model(hidden_states=latents, encoder_hidden_states=text, timestep=t.expand(1) / 1000,
                                 img_ids=inputs["img_ids"][:, :grid], txt_ids=inputs["txt_ids"], guidance=None,
                                 return_dict=False)[0]

            noise_pred = velocity(inputs["cond"])
            if guidance > 1:
                negative = velocity(inputs["uncond"])
                noise_pred = negative + guidance * (noise_pred - negative)
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            tensors[f"{name}_step_{i}"] = latents.clone()
        print(name, "steps", steps, "guidance", guidance, "mu", mu)
    save_file({k: v.contiguous().float() for k, v in tensors.items()}, str(fixture / "text_to_image.safetensors"),
              metadata={"torch": torch.__version__, "diffusers": diffusers.__version__})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--stages", help="write every intermediate of the committed fixture in --out to this folder "
                                         "(float32 and float64) and stop; in the fixture only timestep_sinusoid.safetensors "
                                         "is rewritten")
    parser.add_argument("--text-to-image", action="store_true",
                        help="write text_to_image.safetensors and weights_bfl.safetensors from the committed fixture in --out and stop")
    args = parser.parse_args()
    out = Path(args.out)
    if args.text_to_image:
        dump_text_to_image(out)
        return
    if args.stages:
        dump_stages(out, Path(args.stages))
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)

    model = Flux2Transformer2DModel(
        patch_size=1, in_channels=CHANNELS, num_layers=1, num_single_layers=2, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=CONTEXT, timestep_guidance_channels=256, mlp_ratio=3.0,
        axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, eps=1e-6, guidance_embeds=False,
    ).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn_like(p) * 0.3)
            else:  # RMSNorm scales
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "weights.safetensors"))

    grid = PAT_H * PAT_W
    noise = torch.randn(1, CHANNELS, PAT_H, PAT_W)                    # unpacked, as TextToImageRequest.InitialNoise
    ref_tokens = torch.randn(1, grid, CHANNELS)                       # the packed reference latent
    cond = torch.randn(1, TEXT_LEN, CONTEXT)
    uncond = torch.randn(1, TEXT_LEN, CONTEXT)

    def ids(times):
        rows = [torch.tensor([[0, 0, 0, i] for i in range(TEXT_LEN)], dtype=torch.float32)]
        for t in times:
            rows_img = [[t, h, w, 0] for h in range(PAT_H) for w in range(PAT_W)]
            rows.append(torch.tensor(rows_img, dtype=torch.float32))
        return rows[0].unsqueeze(0), torch.cat(rows[1:], dim=0).unsqueeze(0)

    txt_ids, img_ids = ids([0, 10])
    _, img_ids_target_only = ids([0])

    def velocity(latents, text, sigma, with_ref=True):
        x = torch.cat([latents, ref_tokens], dim=1) if with_ref else latents
        i = img_ids if with_ref else img_ids_target_only
        t = torch.tensor([sigma], dtype=torch.float32)
        with torch.no_grad():
            v = model(hidden_states=x, encoder_hidden_states=text, timestep=t, img_ids=i, txt_ids=txt_ids,
                      guidance=None, return_dict=False)[0]
        return v

    tensors = {"noise": noise, "ref_tokens": ref_tokens, "cond": cond, "uncond": uncond,
               "txt_ids": txt_ids, "img_ids": img_ids}

    # One raw call at a fixed sigma, with and without the reference (full output incl. reference rows).
    packed_noise = noise.flatten(2).transpose(1, 2).contiguous()      # == _pack_latents on a [1,C,H,W] latent
    tensors["velocity_ref_sigma0p6"] = velocity(packed_noise, cond, 0.6)
    tensors["velocity_noref_sigma0p6"] = velocity(packed_noise, cond, 0.6, with_ref=False)

    # The same call in float64: the float32 noise floor of this tiny model, so a C# difference can be told from rounding.
    model64 = Flux2Transformer2DModel.from_config(model.config).double().eval()
    model64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    with torch.no_grad():
        v64 = model64(hidden_states=torch.cat([packed_noise, ref_tokens], dim=1).double(), encoder_hidden_states=cond.double(),
                      timestep=torch.tensor([0.6], dtype=torch.float64), img_ids=img_ids.double(), txt_ids=txt_ids.double(),
                      guidance=None, return_dict=False)[0]
    tensors["velocity_ref_sigma0p6_f64"] = v64.float()
    f32_vs_f64 = float(((tensors["velocity_ref_sigma0p6"] - v64.float()).norm() / v64.float().norm()))

    # The pipeline loop: CFG (neg + g * (pos - neg)), only the target rows stepped, FlowMatchEuler.
    scheduler, mu = timesteps_and_sigmas(grid, STEPS)
    latents = packed_noise.clone()
    for i, t in enumerate(scheduler.timesteps):
        sigma = float(t) / 1000.0
        pos = velocity(latents, cond, sigma)[:, :grid]
        neg = velocity(latents, uncond, sigma)[:, :grid]
        noise_pred = neg + GUIDANCE * (pos - neg)
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        tensors[f"latents_step_{i}"] = latents.clone()

    # Schedules the C# scheduler must reproduce: (target tokens, steps) -> mu and sigmas (len steps + 1).
    schedules = {}
    for tokens, steps in [(grid, STEPS), (4096, 28), (1024, 28), (2025, 20)]:
        sched, m = timesteps_and_sigmas(tokens, steps)
        schedules[f"{tokens}_{steps}"] = {"mu": float(m), "sigmas": [float(s) for s in sched.sigmas],
                                          "timesteps": [float(t) for t in sched.timesteps]}

    save_file({k: v.contiguous().float() for k, v in tensors.items()}, str(out / "reference.safetensors"))
    with torch.no_grad():
        save_sinusoid(out, model.time_guidance_embed.time_proj(torch.tensor([0.6], dtype=torch.float32) * 1000))
    (out / "meta.json").write_text(json.dumps({
        "torch": torch.__version__, "diffusers": diffusers.__version__, "patH": PAT_H, "patW": PAT_W,
        "channels": CHANNELS, "context": CONTEXT, "textLen": TEXT_LEN, "steps": STEPS, "guidance": GUIDANCE,
        "mu": float(mu), "velocityF32VsF64RelRms": f32_vs_f64, "schedules": schedules, "referenceTimes": [0, 10],
        "note": "random weights; hidden 32, 1 double + 2 single blocks, heads 2 x 16, axes [4,4,4,4], rope_theta 2000",
    }, indent=1))
    print("wrote", out, "diffusers", diffusers.__version__)


if __name__ == "__main__":
    main()
