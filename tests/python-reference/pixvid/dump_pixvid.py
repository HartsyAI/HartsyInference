"""Reference tensors for PixVid's text-to-video transformer (PixVidParityTests, PixVidRealWeightParityTests).

Runs the unchanged upstream code (Roblox/PixVid, commit 478cfe80, Apache-2.0) on the CPU with PyTorch operators (PIXVID_KERNELS=0);
hooks record the stages. Build the image from the Dockerfile beside this file, then, with the checkout mounted at /up:

    docker run --rm --network none --memory 1500m -v <PixVid>:/up:ro -v <repo>/tests:/tests hartsy-ref:pixvid \
        python /tests/python-reference/pixvid/dump_pixvid.py tiny --out /tests/HartsyInference.Diffusion.Tests/Fixtures/PixVid
    docker run --rm --network none --memory 6g --cpus 4 -e OMP_NUM_THREADS=4 -v <PixVid>:/up:ro -v <weights>:/weights:ro -v <out>:/out hartsy-ref:pixvid \
        python /tests/python-reference/pixvid/dump_pixvid.py real --weights /weights/t2v-1p3b-480p --out /out

`tiny` writes a random two-layer model under the released key names and dtypes, and its stages in F32. `real` runs a released model
(`--model`, the 1.3B by default) on a 96x128, three-frame input at each of `--timesteps`, in F32 and in upstream's own BF16. To fit a
small container it widens one block at a time to F32 and then puts the mapped BF16 weights back, so a 14B model runs in the same 6 GB. Modules that upstream keeps in F32 are never narrowed: upstream's own
`.to(bfloat16)` rounds their weights before it widens them back, which its loader avoids by loading after the cast.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("PIXVID_UPSTREAM", "/up"))

import torch
from safetensors.torch import save_file

from pixvid._arch.wan2p1_pixel.config import config_wan2p1_pixel_t2v_1p3b_480p as RELEASED
from pixvid._arch.wan2p1_pixel.config import config_wan2p1_pixel_t2v_14b_480p, config_wan2p1_pixel_t2v_14b_960p
from pixvid._arch.wan2p1_pixel.model import model_3d_pixel_wan2p1
from pixvid._arch.wan2p2_pixel.lift import oklab_to_srgb, srgb_to_oklab
from pixvid._pipeline.wan2p1_pixel.sampler import gamut_clamp
from pixvid._util.weight import load_state_dict

MODELS = {"t2v-1p3b-480p": RELEASED, "t2v-14b-480p": config_wan2p1_pixel_t2v_14b_480p, "t2v-14b-960p": config_wan2p1_pixel_t2v_14b_960p}
TINY = dataclasses.replace(RELEASED, patch_size=4, dim=256, dim_mlp=64, dim_text=32, num_heads=2, num_layers=2, text_len=8,
                           head_channels=(8, 6), height=8, width=12, num_frames=4)
# The released model's colour statistics.
SCALE, MEAN, STD = 3.782557725906372, (0.5012582540512085, 0.0017895993078127503, 0.007489223964512348), \
    (0.2590807378292084, 0.03746064752340317, 0.05287377908825874)
# Uniform, distinct per frame (the last one under the 0.05 floor), and uniform under the floor.
TINY_TIMESTEPS = {"uniform": (600, 600, 600, 600), "frames": (900, 400, 600, 20), "low": (20, 20, 20, 20)}
DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16}
REAL_TIMESTEPS = (999, 400, 20)


def released_dtypes(config):
    """The dtype the release stores each weight in: F32 where upstream computes in F32, BF16 elsewhere."""
    with torch.device("meta"):
        return {k: v.dtype for k, v in model_3d_pixel_wan2p1(config).to(torch.bfloat16).state_dict().items()}


def cast(module, prefix, stored, dtype):
    """Moves only the weights stored in BF16 to dtype, without upstream's `.to`. BF16 is the tensor as loaded, still mapped from its file."""
    for name, p in module.named_parameters():
        if stored[prefix + name] == torch.bfloat16:
            if not hasattr(p, "released"):
                p.released = p.data
            p.data = p.released.to(dtype)


def tiny_weights(model, rng):
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.data = 1 + 0.1 * torch.randn(p.shape, generator=rng)
        elif "modulation_x" in name or name.endswith("bias"):
            p.data = 0.1 * torch.randn(p.shape, generator=rng)
        else:
            fan_in = p.shape[0] * 4 if "up_list" in name else p[0].numel()
            p.data = torch.randn(p.shape, generator=rng) * fan_in**-0.5
    model.lift.scale.data = torch.tensor(SCALE)
    model.lift.mean.data = torch.tensor(MEAN)
    model.lift.std.data = torch.tensor(STD)


def record(model, store, prefix):
    """Saves every stage's output under prefix, batch axis kept, as upstream produces it."""
    handles = []

    def save(name, module, pick=lambda o: o):
        handles.append(module.register_forward_hook(lambda m, i, o: store.__setitem__(prefix + name, pick(o).detach().float().clone().contiguous())))

    save("patch", model.w_x)
    save("time", model.w_time)
    save("modulation", model.w_modulation)
    for i, blk in enumerate(model.block_list):
        save(f"block.{i}", blk)
    save("head.bottleneck", model.head.bottleneck, lambda o: o[0])
    for i, (up, conv) in enumerate(zip(model.head.up_list, model.head.conv_list)):
        save(f"head.up.{i}", up)
        save(f"head.conv.{i}", conv, lambda o: o[0])
    save("x0", model.head, lambda o: o[0])
    return handles


def tiny(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(20261216)
    built = model_3d_pixel_wan2p1(TINY)
    tiny_weights(built, rng)
    stored = released_dtypes(TINY)
    state = {k: v.detach().to(stored[k]).clone().contiguous() for k, v in built.state_dict().items()}
    save_file(state, str(out / "weights.safetensors"))
    model = model_3d_pixel_wan2p1(TINY).to(torch.float32)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)

    store = {}
    x = torch.randn(1, TINY.num_frames, 3, TINY.height, TINY.width, generator=rng)
    text = torch.randn(1, TINY.text_len, TINY.dim_text, generator=rng)
    text[:, 5:] = 0  # the encoder zeroes the padded rows; all of them are attended
    store["x"], store["text"] = x, text
    with torch.no_grad():
        context = model.encode_context(text)
        for name, steps in TINY_TIMESTEPS.items():
            t = torch.tensor([steps])
            k, tau = model.time_map(t.float() / 1000)
            store[f"{name}.k"], store[f"{name}.tau"] = k, tau
            handles = record(model, store, f"{name}.")
            store[f"{name}.v"] = model(x, t, context)
            for handle in handles:
                handle.remove()
        pooled = model_3d_pixel_wan2p1(dataclasses.replace(TINY, pool=2)).to(torch.float32)
        pooled.load_state_dict(state, strict=True)
        t = torch.tensor([TINY_TIMESTEPS["uniform"]])
        store["pool2.k"], store["pool2.tau"] = pooled.time_map(t.float() / 1000)
        store["pool2.v"] = pooled(x, t, pooled.encode_context(text))

        srgb = torch.rand(1, 3, 4, 8, generator=rng)
        srgb[..., 0, :3] = torch.tensor([0.0, 1.0, 0.02])
        store["srgb"], store["oklab"] = srgb, srgb_to_oklab(srgb, torch.float32)
        store["normalized"] = model.lift.normalize(srgb, torch.float32)
        store["denormalized"] = model.lift.denormalize(store["normalized"], torch.float32)
        # The random model's own prediction is inside the gamut, so the clamp gets a prediction that mostly is not.
        store["wide_x0"] = 2 * torch.randn(x.shape, generator=rng)
        store["clamped_v"] = gamut_clamp(model, x, (x - store["wide_x0"]) / 0.6, 0.6)

    save_file({k: v.detach().float().clone().contiguous() for k, v in store.items()}, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps({
        "upstream": "478cfe80aa6c299253788284b335cde2497bab7b", "torch": torch.__version__, "config": dataclasses.asdict(TINY),
        "timesteps": TINY_TIMESTEPS}, indent=2) + "\n", encoding="utf-8")


def smooth_frames(rng, frames, height, width):
    """A smooth moving colour field in the model's normalised range, so the input is closer to a picture than noise is."""
    coarse = torch.randn(1, 3, frames, 3, 4, generator=rng)
    return torch.nn.functional.interpolate(coarse, size=(frames, height, width), mode="trilinear").permute(0, 2, 1, 3, 4)


def load_released(weights: Path, config=RELEASED):
    """A released model in its stored dtypes, and those dtypes by name."""
    with torch.device("meta"):
        model = model_3d_pixel_wan2p1(config).to(dtype=torch.bfloat16)
    stored = released_dtypes(config)
    # assign keeps one copy of the weights; upstream's loader copies them into an allocated model, with the same values and dtypes.
    model.load_state_dict(load_state_dict(str(weights)), strict=True, assign=True)
    assert {k: v.dtype for k, v in model.state_dict().items()} == stored
    return model.eval().requires_grad_(False), stored


def set_dtype(model, stored, dtype):
    """Runs the model in dtype: the shared modules are cast now, each block around its own forward. Returns the hooks to remove."""
    for name, child in model.named_children():
        if name != "block_list":
            cast(child, f"{name}.", stored, dtype)
    hooks = []
    for i, blk in enumerate(model.block_list):
        at = f"block_list.{i}."
        hooks.append(blk.register_forward_pre_hook(lambda m, x, at=at: cast(m, at, stored, dtype)))
        hooks.append(blk.register_forward_hook(lambda m, x, o, at=at: cast(m, at, stored, torch.bfloat16)))
    return hooks


def encode_context(model, stored, text, dtype):
    """Upstream's encode_context, one block at a time in dtype."""
    projected, context = model.w_text(text), []
    for i, blk in enumerate(model.block_list):
        cast(blk.cross_attn, f"block_list.{i}.cross_attn.", stored, dtype)
        context.append(blk.cross_attn.project_context(projected))
        cast(blk, f"block_list.{i}.", stored, torch.bfloat16)
    return context


def real(weights: Path, out: Path, name: str, timesteps: list[int], dtypes: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(20261216)
    config = MODELS[name]
    model, stored = load_released(weights, config)
    frames, height, width = 3, 96, 128
    clean = smooth_frames(rng, frames, height, width)
    noise = torch.randn(1, frames, 3, height, width, generator=rng)
    text = torch.randn(1, config.text_len, config.dim_text, generator=rng) * 0.1
    text[:, 24:] = 0
    store = {"text": text}

    with torch.no_grad():
        for prefix in dtypes:
            dtype = DTYPES[prefix]
            widen = set_dtype(model, stored, dtype)
            context = encode_context(model, stored, text, dtype)
            for step in timesteps:
                sigma = step / 1000
                x = (1 - sigma) * clean + sigma * noise
                store[f"{step}.x"] = x
                began = time.time()
                handles = record(model, store, f"{prefix}.{step}.")
                store[f"{prefix}.{step}.v"] = model(x.to(dtype), torch.full((1, frames), step), context)
                for handle in handles:
                    handle.remove()
                print(prefix, step, float(store[f"{prefix}.{step}.v"].float().square().mean().sqrt()), f"{time.time() - began:.0f} s", flush=True)
                # After every step: a 14B pass takes 15 minutes on a CPU in F32 and over an hour in BF16, so a run that is stopped keeps the rest.
                save_file({k: v.detach().float().clone().contiguous() for k, v in store.items()}, str(out / f"pixvid_{name}_reference.safetensors"))
            for handle in widen:
                handle.remove()
    for step in timesteps if len(dtypes) == 2 else []:
        for stage in ("block.0", f"block.{config.num_layers - 1}", "x0", "v"):
            a, b = store[f"bf16.{step}.{stage}"].float(), store[f"f32.{step}.{stage}"].float()
            print(f"upstream BF16 against its F32, t={step} {stage}: relative RMS {float((a - b).norm() / b.norm()):.3e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tiny", "real"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, default="t2v-1p3b-480p")
    parser.add_argument("--timesteps", type=int, nargs="+", default=REAL_TIMESTEPS)
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=list(DTYPES))
    args = parser.parse_args()
    tiny(args.out) if args.mode == "tiny" else real(args.weights, args.out, args.model, args.timesteps, args.dtypes)


if __name__ == "__main__":
    main()
