"""Reference tensors for PixVid's camera-controlled world model (PixVidWorldParityTests).

Runs the unchanged upstream code (Roblox/PixVid, commit 478cfe80, Apache-2.0) on the CPU with PyTorch operators (PIXVID_KERNELS=0). Build the
image from the Dockerfile beside this file, then, with the checkout mounted at /up:

    docker run --rm --network none --memory 1500m -v <PixVid>:/up:ro -v <repo>/tests:/tests hartsy-ref:pixvid \
        python /tests/python-reference/pixvid/dump_pixvid_world.py --out /tests/HartsyInference.Diffusion.Tests/Fixtures/PixVidWorld

Writes a random two-layer model under the released key names and dtypes, and upstream's own rollout of ten frames in F32, with and without the
clean pass of each finished frame (`noisy_kv`). The window holds 5 frames, 2 of them for good, so it slides from the sixth frame on. Every
frame has its own camera, turned and moved, so a transform that is transposed or not inverted changes the result. Each model call is recorded
with its inputs. The wrappers only record, except that the fresh noise is drawn with `torch.randn`: the image's PyTorch has no
`randn_like(generator=...)`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/up")

import torch
from safetensors.torch import save_file

from pixvid._arch.wan2p2_pixel.config import config_wan2p2_pixel_5b as RELEASED
from pixvid._arch.wan2p2_pixel.model import model_3d_causal_pixel_wan2p2
from pixvid._pipeline.wan2p2_pixel import sampler

TINY = dataclasses.replace(RELEASED, patch_size=4, dim=256, dim_mlp=64, dim_text=32, num_heads=2, num_layers=2, text_len=8,
                           head_channels=(8, 6), local_attn_frames=5, sink_frames=2)
FRAMES, HEIGHT, WIDTH, STEPS, SHIFT = 10, 8, 12, 2, 5.0


def released_dtypes(config):
    with torch.device("meta"):
        return {k: v.dtype for k, v in model_3d_causal_pixel_wan2p2(config).to(torch.bfloat16).state_dict().items()}


def tiny_weights(model, rng):
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.data = 1 + 0.1 * torch.randn(p.shape, generator=rng)
        elif "modulation_x" in name or name.endswith("bias"):
            p.data = 0.1 * torch.randn(p.shape, generator=rng)
        else:
            fan_in = p.shape[0] * 4 if "up_list" in name else p[0].numel()
            p.data = torch.randn(p.shape, generator=rng) * fan_in**-0.5
    model.lift.scale.data = torch.tensor(3.782557725906372)
    model.lift.mean.data = torch.tensor((0.5012582540512085, 0.0017895993078127503, 0.007489223964512348))
    model.lift.std.data = torch.tensor((0.2590807378292084, 0.03746064752340317, 0.05287377908825874))


def camera_path():
    """One camera-to-world pose per frame: an uneven turn about all three axes and an uneven walk, starting away from the origin."""
    poses = []
    for f in range(FRAMES):
        yaw, pitch, roll = 0.3 + 0.11 * f + 0.02 * f * f, 0.2 * math.sin(0.9 * f), 0.07 * f
        (cy, sy), (cp, sp), (cr, sr) = ((math.cos(a), math.sin(a)) for a in (yaw, pitch, roll))
        ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        rz = torch.tensor([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        pose = torch.eye(4)
        pose[:3, :3] = ry @ rx @ rz
        pose[:3, 3] = torch.tensor([1.5 + 0.21 * f, -0.4 + 0.05 * f * f, 2.0 + 0.17 * f])
        poses.append(pose)
    return torch.stack(poses).unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(20261217)
    built = model_3d_causal_pixel_wan2p2(TINY)
    tiny_weights(built, rng)
    stored = released_dtypes(TINY)
    state = {k: v.detach().to(stored[k]).clone().contiguous() for k, v in built.state_dict().items()}
    save_file(state, str(out / "weights.safetensors"))
    model = model_3d_causal_pixel_wan2p2(TINY).to(torch.float32)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)

    text = torch.randn(1, TINY.text_len, TINY.dim_text, generator=rng)
    text[:, 5:] = 0
    noise = torch.randn(1, FRAMES, 3, HEIGHT, WIDTH, generator=rng)
    noise[:, :1] = 0.5 * torch.randn(1, 1, 3, HEIGHT, WIDTH, generator=rng)  # frame 0 is the input picture
    c2w = camera_path()
    viewmats = sampler.relative_viewmats(c2w)
    intrinsics = sampler.normalized_intrinsics(1, FRAMES, torch.device("cpu"))
    sigmas = sampler.sigma_schedule(STEPS, SHIFT)
    store = {"text": text, "noise": noise, "c2w": c2w, "viewmats": viewmats, "intrinsics": intrinsics,
             "sigmas": torch.tensor(sigmas, dtype=torch.float32)}
    calls = {}
    forward, randn_like = model.forward, torch.randn_like

    for mode, noisy_kv in (("clean", False), ("noisy", True)):
        calls[mode], fresh = [], []

        def recorded(x, t, views, lenses, cache, frame_start, head_end=None):
            at = f"{mode}.{len(calls[mode])}."
            hooks = [blk.register_forward_hook(lambda m, i, o, n=n: store.__setitem__(f"{at}block.{n}", o.detach().clone()))
                     for n, blk in enumerate(model.block_list)]
            v = forward(x, t, views, lenses, cache, frame_start, head_end)
            for hook in hooks:
                hook.remove()
            store[at + "x"], store[at + "v"] = x.clone(), v.clone()
            calls[mode].append({"frame": frame_start, "timesteps": t[0].tolist(), "head_end": head_end, "window": cache.length})
            return v

        def drawn(x, generator=None):
            fresh.append(torch.randn(x.shape, generator=generator, dtype=x.dtype))
            return fresh[-1]

        model.forward, torch.randn_like = recorded, drawn
        try:
            with torch.no_grad():
                store[f"{mode}.clip"] = sampler.rollout(model, noise.clone(), text, viewmats, intrinsics, sigmas, noisy_kv,
                                                        torch.Generator().manual_seed(7))
        finally:
            model.forward, torch.randn_like = forward, randn_like
        store[f"{mode}.fresh"] = torch.cat(fresh, dim=1)

    save_file({k: v.detach().float().clone().contiguous() for k, v in store.items()}, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps({
        "upstream": "478cfe80aa6c299253788284b335cde2497bab7b", "torch": torch.__version__, "config": dataclasses.asdict(TINY), "shift": SHIFT,
        "calls": calls}, indent=1) + "\n", encoding="utf-8")
    for mode in calls:
        print(mode, len(calls[mode]), "calls; window lengths", [c["window"] for c in calls[mode]])


if __name__ == "__main__":
    main()
