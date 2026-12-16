"""
FLUX.3 Klein on its real weights: Black Forest Labs' own DiT against the engine, and against BFL's published images.

  replay    Runs BFL's src/flux3/dit.py on the inputs the engine recorded, and prints how far the engine's velocities are from it.
            Record them with the CLI: --set diagnostics.denoiserProbe=record --set diagnostics.denoiserProbeDir=<dir>
            --set diagnostics.denoiserProbeSteps=all
  example   Repeats one of BFL's published examples (examples/*/*.json) from its own seed, with BFL's DiT, sampler and
            autoencoder and the engine's recorded text and reference states, and compares the image with the published PNG.
            --alpha takes one or more schedule shifts. --start engine starts from the engine's recorded noise instead, and
            --against compares with other PNGs.

BFL's text encoder needs a newer transformers than the one at hand, so the text states always come from the engine's record; they
are not checked here. Blocks that do not fit on the card are copied to it for each call.
BFL's pipeline keeps timesteps in BF16. --time-dtype f32 keeps them in F32, as the engine does.

Usage: python -I compare_flux3_real.py replay <bfl checkout> <dit .safetensors> <probe dir> --size 1024x1024 [--ref-size 1024x1024]
       python -I compare_flux3_real.py example <bfl checkout> <dit .safetensors> <probe dir> --json <example .json>
              --vae <flux2-vae .safetensors> --out <png> [--ref-size 1024x1024] [--alpha 6.93,16] [--steps N]
Requires: torch with CUDA, safetensors, pillow, numpy. Code read at black-forest-labs/flux-3-image-klein bfc8889 (Apache-2.0).
"""
import argparse
import glob
import json
import os
import re
import struct
import sys
import time
import types

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

GIB = 1024 ** 3
RESERVE = 4 * GIB  # activations at 1024x1024 with one reference, in a CFG pair


class Streamed(nn.Module):
    """A block whose weights live on the host and are on the card only while it runs."""

    def __init__(self, block):
        super().__init__()
        self.inner = [block]  # a list, so .to() on the model leaves the block alone

    def forward(self, *args):
        block = self.inner[0]
        return torch.func.functional_call(block, {k: v.to("cuda") for k, v in block.state_dict().items()}, args)


def load_dit(dit, path):
    state = {}
    for name, value in load_file(path).items():
        if name.endswith(".qkv.weight"):
            for leaf, part in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                state[name.replace(".qkv.", f".{leaf}.")] = part
        elif name.endswith("_norm.weight"):
            state[name.removesuffix("weight") + "scale"] = value
        else:
            state[name] = value
    with torch.device("meta"):
        model = dit.DiT("ref_time_in.in_layer.weight" in state)
    model.load_state_dict(state, strict=True, assign=True)
    if model.txt_in.weight.dtype != torch.bfloat16:
        raise SystemExit(f"{path}: expected the BF16 file")
    model.eval()
    lists = [model.content_mode_blocks["image"], model.content_mode_blocks["image_cond"], model.txt_mode_blocks, model.single_blocks]
    budget = torch.cuda.mem_get_info()[0] - RESERVE
    streamed = 0
    for blocks in lists:
        for i, block in enumerate(blocks):
            size = sum(p.nbytes for p in block.parameters())
            if size <= budget:
                budget -= size
                continue
            blocks[i] = Streamed(block)
            streamed += 1
    model.to("cuda")
    print(f"{path}: flow map {model.flow_map}, {streamed} of {sum(map(len, lists))} blocks streamed", flush=True)
    return model


def image_ids(pipeline, height, width, index):
    from flux3.autoencoder import latent_ids

    ids = pipeline.scaled_ids(latent_ids(height, width, "cuda"))
    ids[:, 3] = index
    return ids


def grid(text):
    width, height = map(int, text.split("x"))
    return height // 16, width // 16


class Record:
    """The engine's denoiser probe: cond-*.safetensors and one step-NNNN.safetensors per recorded step."""

    def __init__(self, folder):
        self.folder = folder
        self.cond, self.uncond, self.reference = (self.condition(name) for name in ("cond", "uncond", "ref"))

    def condition(self, name):
        path = f"{self.folder}/cond-{name}.safetensors"
        return load_file(path)["t"][0].to("cuda") if os.path.exists(path) else None

    def steps(self):
        for path in sorted(glob.glob(f"{self.folder}/step-*.safetensors")):
            with safe_open(path, "pt") as f:
                sigma = struct.unpack(">f", bytes.fromhex(f.metadata()["sigma"]))[0]
                yield int(re.search(r"step-(\d+)", path)[1]), sigma, {k: f.get_tensor(k) for k in f.keys()}


def build_pack(pipeline, record, noise, size, references, time_dtype):
    """BFL's own pack: [uncond, cond] for the guided build, one sample for the flow map."""
    def text(tokens):
        ids = torch.zeros(tokens.shape[0], 4, device="cuda")
        ids[:, 3] = torch.arange(tokens.shape[0], device="cuda")
        return tokens.to(torch.bfloat16), ids

    image = (noise, image_ids(pipeline, *size, 0))
    cond = None
    if record.reference is not None:
        cond = (record.reference.to(torch.bfloat16), torch.cat([image_ids(pipeline, h, w, -(1 + k)) for k, (h, w) in enumerate(references)]))
    packed = pipeline.pack([[text(t), cond, image] for t in (record.uncond, record.cond) if t is not None])
    if time_dtype == "f32":
        packed.timesteps = {m: t.float() for m, t in packed.timesteps.items()}
    return packed


def compare(name, candidate, reference):
    a, b = candidate.double().flatten(), reference.double().flatten()
    print(f"{name}: relL2 {((a - b).norm() / b.norm()).item():.3e}, cos {(torch.dot(a, b) / (a.norm() * b.norm())).item():.7f}, "
          f"max|d| {(a - b).abs().max().item():.3e}, rms {b.pow(2).mean().sqrt().item():.3f}", flush=True)


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def replay(args, dit, pipeline):
    record = Record(args.record)
    model = load_dit(dit, args.dit)
    steps = list(record.steps())
    sigmas = {step: sigma for step, sigma, _ in steps}
    if model.flow_map and sorted(sigmas) != list(range(len(sigmas))):
        raise SystemExit("a flow map needs every step recorded (denoiserProbeSteps=all)")
    for time_dtype in args.time_dtype.split(","):
        for step, sigma, tensors in steps:
            packed = build_pack(pipeline, record, tensors["in.0"][0].float().to("cuda"), grid(args.size),
                                [grid(r) for r in args.ref_size], time_dtype)
            packed.timesteps["image"].fill_(sigma)
            target = torch.tensor([sigmas.get(step + 1, 0.0)], device="cuda") if model.flow_map else None
            parts = model(packed, timesteps_ref=target).chunk(packed.num_samples)
            head = f"step {step:2} sigma {sigma:.4f} time {time_dtype}"
            compare(f"{head} cond  ", tensors["out.cond"][0].to("cuda"), parts[-1])
            if "out.uncond" in tensors:
                compare(f"{head} uncond", tensors["out.uncond"][0].to("cuda"), parts[0])


def load_autoencoder(path):
    """The diffusers-named Flux.2 VAE file in BFL's module names."""
    from flux3.autoencoder import AutoEncoder

    model = AutoEncoder()
    expected = model.state_dict()
    state = {}
    for name, value in load_file(path).items():
        name = re.sub(r"^quant_conv\.", "encoder.quant_conv.", name)
        name = re.sub(r"^post_quant_conv\.", "decoder.post_quant_conv.", name)
        name = re.sub(r"down_blocks\.(\d+)\.resnets\.", r"down.\1.block.", name)
        name = re.sub(r"down_blocks\.(\d+)\.downsamplers\.0\.", r"down.\1.downsample.", name)
        name = re.sub(r"up_blocks\.(\d+)\.resnets\.", lambda m: f"up.{3 - int(m[1])}.block.", name)
        name = re.sub(r"up_blocks\.(\d+)\.upsamplers\.0\.", lambda m: f"up.{3 - int(m[1])}.upsample.", name)
        name = re.sub(r"mid_block\.resnets\.(\d)\.", lambda m: f"mid.block_{int(m[1]) + 1}.", name)
        name = name.replace("mid_block.attentions.0.", "mid.attn_1.").replace("conv_norm_out", "norm_out")
        name = name.replace("conv_shortcut", "nin_shortcut")
        for old, new in (("group_norm", "norm"), ("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "proj_out")):
            name = name.replace(f"attn_1.{old}.", f"attn_1.{new}.")
        state[name] = value.reshape(expected[name].shape).to(expected[name].dtype)
    model.load_state_dict(state, strict=True)
    return model.eval().to("cuda")


def image_difference(name, image, path):
    from PIL import Image

    other = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
    mine = np.asarray(image).astype(np.float64)
    if other.shape != mine.shape:
        print(f"{name}: {path} is {other.shape}, this is {mine.shape}")
        return
    mse = max(((other - mine) ** 2).mean(), 1e-12)
    print(f"{name} against {path}: PSNR {10 * np.log10(255 ** 2 / mse):.2f} dB, mean |d| {np.abs(other - mine).mean():.2f}", flush=True)


@torch.inference_mode()
def example(args, dit, pipeline):
    from flux3.autoencoder import latent_ids
    from flux3.sampling import denoise, denoise_flow_map, timesteps

    with open(args.json, encoding="utf-8") as f:
        settings = json.load(f)
    record = Record(args.record)
    size = grid(f"{settings['width']}x{settings['height']}")
    if args.start == "bfl":
        noise = torch.randn((size[0] * size[1], 128), generator=torch.Generator().manual_seed(settings["seed"])).to(torch.bfloat16).float()
    else:
        noise = next(iter(record.steps()))[2]["in.0"][0].float()
    model = load_dit(dit, args.dit)
    results = {}
    for alpha in map(float, args.alpha.split(",")):
        packed = build_pack(pipeline, record, noise.to("cuda"), size, [grid(r) for r in args.ref_size], args.time_dtype)
        schedule = timesteps(args.steps or settings["steps"], alpha)
        torch.cuda.synchronize()
        start = time.perf_counter()
        results[alpha] = (denoise_flow_map(model, packed, schedule) if model.flow_map
                          else denoise(model, packed, schedule, args.guidance or settings["guidance"])).clone()
        torch.cuda.synchronize()
        print(f"alpha {alpha:g}: {len(schedule) - 1} steps in {time.perf_counter() - start:.1f} s", flush=True)
    del model, packed
    torch.cuda.empty_cache()
    vae = load_autoencoder(args.vae)
    for alpha, tokens in results.items():
        image = pipeline.to_pil(vae.decode(tokens, latent_ids(*size, "cuda")))
        out = args.out.replace(".png", f"_alpha{alpha:g}.png")
        image.save(out)
        for path in args.against or [args.json.replace(".json", ".png")]:
            image_difference(f"alpha {alpha:g} ({out})", image, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["replay", "example"])
    parser.add_argument("bfl")
    parser.add_argument("dit")
    parser.add_argument("record")
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--ref-size", action="append", default=[])
    parser.add_argument("--time-dtype", default="f32", help="f32, bf16, or both with a comma (replay only)")
    parser.add_argument("--json")
    parser.add_argument("--vae")
    parser.add_argument("--out")
    parser.add_argument("--alpha", default="16")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--start", choices=["bfl", "engine"], default="bfl")
    parser.add_argument("--against", action="append")
    args = parser.parse_args()
    sys.path.insert(0, f"{args.bfl}/src")
    # pipeline.py imports the Qwen3-VL text encoder, which needs a recent transformers; nothing here encodes text.
    sys.modules["flux3.text_encoder"] = types.SimpleNamespace(TextEncoder=None)
    from flux3 import dit, pipeline

    (replay if args.mode == "replay" else example)(args, dit, pipeline)


if __name__ == "__main__":
    main()
