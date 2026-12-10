"""Bernini-R fixtures for the C# parity tests (BerniniParityTests, BerniniRequestRulesTests, BerniniRealWeightTests).

Runs ByteDance's own code (github.com/bytedance/Bernini at e6c2cf11843470b08491745947abcba9c3c6b079): the transformer, the
sampler with its guidance modes, and the media rules. Only the package's `__init__` files are skipped, because they import the
planner's dependencies. torch and diffusers are the host's; meta.json records their versions.

    python -I tests/python-reference/dump_bernini.py tiny --source <clone> --out tests/HartsyInference.Diffusion.Tests/Fixtures/bernini_tiny
    python -I tests/python-reference/dump_bernini.py real --source <clone> --weights <wan2.1_bernini_1.3B_fp16.safetensors> --out <folder>
    python -I tests/python-reference/dump_bernini.py bench --source <clone> --weights <wan2.1_bernini_1.3B_fp16.safetensors> --device cuda

`trajectory` (BerniniTrajectoryTests) runs a whole video edit on the released weights from the engine's own inputs.
`tiny` writes random two-layer experts (BF16, as the engine rounds DiT weights) and, per guidance mode, the noise, the conditions
and the latent after a few steps. `real` writes one forward of the released 1.3B weights with the hidden state after every block.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path

import diffusers
import torch
from diffusers import UniPCMultistepScheduler
from diffusers.utils.torch_utils import randn_tensor
from safetensors.torch import load_file, save_file

TINY = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=24, in_channels=4, out_channels=4, text_dim=16,
            freq_dim=16, ffn_dim=32, num_layers=2, use_src_id_rotary_emb=True)
SMALL_1_3B = dict(patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128, in_channels=16, out_channels=16,
                  text_dim=4096, freq_dim=256, ffn_dim=8960, num_layers=30, use_src_id_rotary_emb=True)
STEPS, SHIFT, SEED = 6, 5.0, 42
RENAMES = [  # diffusers scripts/convert_wan_to_diffusers.py, in order
    ("time_embedding.0", "condition_embedder.time_embedder.linear_1"), ("time_embedding.2", "condition_embedder.time_embedder.linear_2"),
    ("text_embedding.0", "condition_embedder.text_embedder.linear_1"), ("text_embedding.2", "condition_embedder.text_embedder.linear_2"),
    ("time_projection.1", "condition_embedder.time_proj"), ("head.modulation", "scale_shift_table"), ("head.head", "proj_out"),
    ("modulation", "scale_shift_table"), ("ffn.0", "ffn.net.0.proj"), ("ffn.2", "ffn.net.2"), ("norm2", "norm__placeholder"),
    ("norm3", "norm2"), ("norm__placeholder", "norm3"), ("self_attn.q", "attn1.to_q"), ("self_attn.k", "attn1.to_k"),
    ("self_attn.v", "attn1.to_v"), ("self_attn.o", "attn1.to_out.0"), ("self_attn.norm_q", "attn1.norm_q"),
    ("self_attn.norm_k", "attn1.norm_k"), ("cross_attn.q", "attn2.to_q"), ("cross_attn.k", "attn2.to_k"),
    ("cross_attn.v", "attn2.to_v"), ("cross_attn.o", "attn2.to_out.0"), ("cross_attn.norm_q", "attn2.norm_q"),
    ("cross_attn.norm_k", "attn2.norm_k")]


def upstream(source: Path):
    """Imports the reference's modules without running the package `__init__` files."""
    for name, folder in (("bernini", source / "bernini"), ("bernini.models", source / "bernini" / "models")):
        module = types.ModuleType(name)
        module.__path__ = [str(folder)]
        sys.modules[name] = module
    transformer, diffusion = (importlib.import_module(f"bernini.models.{name}") for name in ("transformer_wan", "wan_diffusion"))
    # data_utils imports decord, which the size and index rules do not use. Stubbed last: transformers probes for the real one.
    sys.modules.setdefault("decord", types.ModuleType("decord"))
    return transformer, diffusion, importlib.import_module("bernini.data_utils"), importlib.import_module("bernini.prompt_enhancer")


def sampler(diffusion, high, low):
    """GEN_Wanx22 around ready-made transformers; its constructor can only load released folders."""
    model = diffusion.GEN_Wanx22.__new__(diffusion.GEN_Wanx22)
    torch.nn.Module.__init__(model)
    model.transformer, model.transformer_2 = high, low
    model.switch_dit_boundary = 0 if low is None else 0.875
    model.config = types.SimpleNamespace(interpolate_src_id=True, max_trained_src_id=5)
    model.use_unipc = True
    model.scheduler = unipc()
    model.vae_scale_factor_temporal, model.vae_scale_factor_spatial = 4, 8
    return model


def unipc():
    return UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=SHIFT, solver_order=2,
                                   num_train_timesteps=1000)


def tiny_expert(transformer, seed):
    torch.manual_seed(seed)
    model = transformer.WanTransformer3DModel(**TINY).eval().requires_grad_(False)
    for name, parameter in model.named_parameters():
        if "norm_q" not in name and "norm_k" not in name and "norm2.weight" not in name:
            parameter.copy_(torch.randn_like(parameter) * (0.3 if parameter.dim() > 1 else 0.1))
        parameter.copy_(parameter.to(torch.bfloat16).float())
    return model


def dump_tiny(args) -> None:
    transformer, diffusion, data_utils, enhancer = upstream(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    high, low = tiny_expert(transformer, 1), tiny_expert(transformer, 2)
    for name, model in (("high", high), ("low", low)):
        save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()}, str(args.out / f"{name}.safetensors"))

    torch.manual_seed(3)
    channels = TINY["in_channels"]
    tensors = {
        "prompt": torch.randn(1, 7, TINY["text_dim"]), "negative": torch.randn(1, 7, TINY["text_dim"]),
        "video": torch.randn(1, channels, 2, 4, 6),
        **{f"image_{i}": torch.randn(1, channels, 1, *((4, 4), (6, 4), (2, 6))[i % 3]) for i in range(6)},
    }
    width, height, frames = 48, 32, 5
    tensors["noise"] = randn_tensor((1, channels, 2, 4, 6), generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float32)

    cases = {
        "t2v_apg": ("t2v_apg", 0, 0, False), "v2v_apg": ("v2v_apg", 1, 0, False), "r2v_apg": ("r2v_apg", 0, 2, False),
        "r2v_apg_six": ("r2v_apg", 0, 6, False), "rv2v": ("rv2v", 1, 2, False), "v2v": ("v2v", 0, 1, False),
        "rv2v_pair": ("rv2v", 1, 1, True), "r2v_apg_pair": ("r2v_apg", 0, 2, True),
    }
    for name, (mode, videos, images, pair) in cases.items():
        model = sampler(diffusion, high, low if pair else None)
        tensors[f"latent_{name}"] = model.sample(
            prompt_embeds=tensors["prompt"], uncond_prompt_embeds=tensors["negative"], num_frames=frames, width=width, height=height,
            multi_video_vae_latents=[tensors["video"]] * videos or None,
            multi_image_vae_latents=[tensors[f"image_{i}"] for i in range(images)] or None, num_inference_steps=STEPS,
            guidance_mode=mode, omega_vid=1.25, omega_img=4.5, omega_txt=4.0, omega_scale=0.8, seed=SEED, device="cpu", eta=0.5,
            norm_threshold=(50.0, 50.0), momentum=0.0).contiguous()

    # One forward with every stream joined, at a timestep whose sinusoid has no rounding to speak of.
    streams = [high.patch_vae_latent(tensors["video"], 1.0), high.patch_vae_latent(tensors["image_0"], 2.5), high.patch_vae_latent(tensors["noise"], 0)]
    hidden = torch.cat([s[0] for s in streams], dim=1)
    target = streams[-1][0].shape[1]
    packed = high(hidden, torch.tensor([1]), tensors["prompt"], torch.cat([s[1] for s in streams], dim=2), [hidden.shape[1]],
                  [tensors["prompt"].shape[1]]).sample[:, -target:]
    tensors["velocity"] = diffusion._to_spatial(packed, tensors["noise"].shape).contiguous()

    # The limit on a difference's norm does not bite at this size, so the fold is also recorded alone with a low one.
    shape = (1, channels, 2, 4, 6)
    chain = [torch.randn(shape) for _ in range(3)]
    for i, prediction in enumerate(chain):
        tensors[f"chain_{i}"] = prediction
    sigma = 0.7
    denoised = [tensors["noise"] - sigma * v for v in chain]
    guided = diffusion.normalized_guidance_chain(denoised[0], denoised[1:], [4.5, 4.0], [None, None], 0.5, [3.0, 3.0])
    tensors["chain_guided"] = ((tensors["noise"] - guided) / sigma).contiguous()
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(args.out / "reference.safetensors"))

    scheduler = unipc()
    scheduler.set_timesteps(40)
    from PIL import Image
    sizes = []
    for w, h, limit in ((1920, 1080, 848), (1080, 1920, 848), (640, 360, 848), (847, 479, 848), (3000, 40, 848), (1254, 1254, 624), (500, 333, 496)):
        resize = data_utils.MaxLongEdgeMinShortEdgeResize(max_size=limit, min_size=1, stride=16)
        sizes.append({"width": w, "height": h, "max": limit, "fit": list(resize(Image.new("L", (w, h))).size)})
    samples = []
    for total, rate, fps, most in ((150, 30.0, 16, 81), (300, 29.97, 16, 81), (81, 16.0, 16, 81), (80, 16.0, 16, 81), (83, 16.0, 16, 41),
                                   (20, 24.0, 16, 81), (48, 12.0, 16, 81), (150, 30.0, 16, 1), (3, 30.0, 16, 81)):
        indices = data_utils.smart_video_nframes(total, rate, fps=fps, frame_factor=4, max_frames=most, add_one=True)
        samples.append({"total": total, "rate": rate, "fps": fps, "max": most, "frames": [max(0, min(int(i), total - 1)) for i in indices]})
    meta = {"torch": torch.__version__, "diffusers": diffusers.__version__, "steps": STEPS, "shift": SHIFT, "chain_sigma": sigma,
            "timesteps_40": scheduler.timesteps.tolist(), "sigmas_40": scheduler.sigmas.tolist(), "sizes": sizes, "samples": samples,
            "prefixes": enhancer.SYSTEM_PROMPTS}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")


def load_small(args, transformer, dtype):
    weights = {}
    for key, value in load_file(str(args.weights)).items():
        for old, new in RENAMES:
            key = key.replace(old, new)
        weights[key] = value.to(args.weight_dtype).float()
    with torch.device("meta"):
        model = transformer.WanTransformer3DModel(**SMALL_1_3B)
    model.rope = transformer.WanRotaryPosEmbed(128, (1, 2, 2), 1024, use_src_id_rotary_emb=True)
    model.load_state_dict(weights, strict=True, assign=True)
    model.condition_embedder.timesteps_proj = transformer.Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)
    return model.eval().requires_grad_(False).to(device=args.device, dtype=dtype)


def bench(args) -> None:
    """Seconds per forward and peak memory of the reference at the released 1.3B size, in the BF16 its pipeline runs."""
    transformer, _, _, _ = upstream(args.source)
    model = load_small(args, transformer, torch.bfloat16)
    text = torch.randn(1, 512, 4096, device=args.device, dtype=torch.bfloat16)
    for frames, height, width, videos in ((5, 34, 60, 0), (9, 44, 80, 1), (21, 60, 106, 0)):
        streams = [model.patch_vae_latent(torch.randn(1, 16, frames, height, width, device=args.device, dtype=torch.bfloat16), i) for i in range(videos + 1)]
        hidden, rope = torch.cat([s[0] for s in streams], dim=1), torch.cat([s[1] for s in streams], dim=2)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(4):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(hidden, torch.tensor([694], device=args.device), text, rope, [hidden.shape[1]], [512])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        print(f"{frames}x{height}x{width} latent, {videos} source video(s), {hidden.shape[1]} tokens: {min(times[1:]):.3f} s per forward, "
              f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB allocated", flush=True)


def trajectory(args) -> None:
    """The whole sampler on the released weights, from the inputs BerniniTrajectoryTests.WriteTheInputs wrote. Also encodes the source
    clip and decodes the result with diffusers' Wan VAE, and saves the frames as PNGs."""
    from diffusers import AutoencoderKLWan
    from PIL import Image

    transformer, diffusion, _, _ = upstream(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = load_file(str(args.inputs))
    vae = AutoencoderKLWan.from_pretrained(str(args.vae), torch_dtype=torch.float32).to(args.device).eval()
    mean, std = (torch.tensor(getattr(vae.config, k), device=args.device).view(1, -1, 1, 1, 1) for k in ("latents_mean", "latents_std"))
    source = ((vae.encode(inputs["clip"].to(args.device)).latent_dist.mode() - mean) / std).cpu()
    vae.to("cpu")
    diffusion.randn_tensor = lambda shape, **_: inputs["noise"].to(args.device)  # the engine's noise, not torch's
    model = sampler(diffusion, load_small(args, transformer, torch.float32), None)
    frames, height, width = inputs["clip"].shape[2:]
    latent = model.sample(
        prompt_embeds=inputs["prompt"].reshape(1, -1, 4096).to(args.device), uncond_prompt_embeds=inputs["negative"].reshape(1, -1, 4096).to(args.device), num_frames=frames,
        width=width, height=height, multi_video_vae_latents=[source.to(args.device)], num_inference_steps=args.steps, guidance_mode="v2v_apg",
        omega_txt=4.0, omega_scale=0.8, seed=SEED, device=args.device, eta=0.5, norm_threshold=(50.0, 50.0), momentum=0.0)
    model.transformer.to("cpu")
    torch.cuda.empty_cache()
    vae.to(args.device)
    pixels = vae.decode(latent * std + mean, return_dict=False)[0].clamp(-1, 1).cpu()
    save_file({**{k: v.contiguous().clone() for k, v in inputs.items()}, "source": source.contiguous(), "latent": latent.cpu().contiguous(),
               "pixels": pixels.contiguous()}, str(args.out / "reference.safetensors"))
    folder = args.out / "frames"
    folder.mkdir(exist_ok=True)
    for i, frame in enumerate(((pixels[0].permute(1, 2, 3, 0) + 1) * 127.5).round().byte().numpy()):
        Image.fromarray(frame).save(folder / f"frame_{i + 1:04d}.png")


def dump_real(args) -> None:
    transformer, diffusion, _, _ = upstream(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_small(args, transformer, torch.float32)

    torch.manual_seed(7)
    tensors = {"noise": torch.randn(1, 16, 3, 16, 24), "video": torch.randn(1, 16, 3, 16, 24), "image": torch.randn(1, 16, 1, 20, 12),
               "prompt": torch.randn(1, 64, 4096) * 0.2}
    taps = {}
    for i, block in enumerate(model.blocks):
        block.register_forward_hook(lambda _m, _i, output, index=i: taps.__setitem__(f"block_{index}", output[0].float().cpu().clone()))
    with torch.no_grad():
        streams = [model.patch_vae_latent(tensors[k].to(args.device), source) for k, source in (("noise", 0), ("video", 1.0), ("image", 2.0))]
        hidden = torch.cat([s[0] for s in streams], dim=1)
        packed = model(hidden, torch.tensor([694], device=args.device), tensors["prompt"].to(args.device),
                       torch.cat([s[1] for s in streams], dim=2), [hidden.shape[1]], [64]).sample[:, :streams[0][0].shape[1]]
    tensors["velocity"] = diffusion._to_spatial(packed, tensors["noise"].shape).float().cpu()
    tensors.update(taps)
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(args.out / "bernini_1_3b_forward.safetensors"))
    print("velocity rms", tensors["velocity"].pow(2).mean().sqrt().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tiny", "real", "bench", "trajectory"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="tiny, real: the folder to write")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--inputs", type=Path, help="trajectory: the file WriteTheInputs wrote")
    parser.add_argument("--vae", type=Path, help="trajectory: the vae folder of ByteDance/Bernini-R-1.3B-Diffusers")
    parser.add_argument("--steps", type=int, default=20, help="trajectory: denoising steps")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weight-dtype", type=lambda name: getattr(torch, name), default=torch.float32,
                        help="real: round the weights to this dtype first (the engine keeps an fp16 file as stored)")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    {"tiny": dump_tiny, "real": dump_real, "bench": bench, "trajectory": trajectory}[args.mode](args)


if __name__ == "__main__":
    main()
