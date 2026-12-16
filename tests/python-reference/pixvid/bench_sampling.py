"""Times PixVid's unchanged text-to-video sampler on a CUDA card, for PixVidSamplingSpeedTests.

    PIXVID_KERNELS=0 python -I bench_sampling.py --upstream <PixVid> --weights <t2v-1p3b-480p> --steps 4

Upstream's own arithmetic and size (BF16, 21 frames of 832x480, guidance 4) with PyTorch operators; the text features are zeros, which do
not change the work. Prints the seconds of every step, then those of the model's parts in one more forward, and the peak memory.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--head-chunk", type=int, help="frames the head renders at a time; the release renders all 21, which a 12 GB card may not hold")
    args = parser.parse_args()
    sys.path.insert(0, args.upstream)

    import dataclasses

    import torch
    from pixvid._arch.wan2p1_pixel import load_model_3d_pixel_wan2p1
    from pixvid._arch.wan2p1_pixel.config import config_wan2p1_pixel_t2v_1p3b_480p as released
    from pixvid._pipeline.wan2p1_pixel.sampler import sample, sigma_schedule

    config = dataclasses.replace(released, head_chunk=args.head_chunk or released.head_chunk)
    device = torch.device("cuda")
    model = load_model_3d_pixel_wan2p1(str(args.weights), config, device, torch.bfloat16)
    print(torch.cuda.get_device_name(device), "torch", torch.__version__, "weights", torch.cuda.memory_allocated() >> 20, "MiB, head chunk", config.head_chunk, flush=True)

    def now() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    with torch.inference_mode():
        context = model.encode_context(torch.zeros(1, config.text_len, config.dim_text, device=device, dtype=torch.bfloat16))
        noise = torch.randn(1, config.num_frames, 3, config.height, config.width, device=device, dtype=torch.bfloat16)
        timesteps, sigmas = sigma_schedule(args.steps, config.shift)
        last = [now()]

        def step(i: int) -> None:
            at = now()
            print(f"step {i + 1}: {at - last[0]:.2f} s", flush=True)
            last[0] = at

        sample(model, noise, context, context, timesteps, sigmas, 4.0, step)

        spent, began = {"blocks": 0.0, "head": 0.0}, [0.0]
        for part, modules in (("blocks", model.block_list), ("head", [model.head])):
            for module in modules:
                module.register_forward_pre_hook(lambda m, i: began.__setitem__(0, now()))
                module.register_forward_hook(lambda m, i, o, part=part: spent.__setitem__(part, spent[part] + now() - began[0]))
        start = now()
        model(noise, torch.full(noise.shape[:2], 500, device=device), context)
        print(f"one forward: {now() - start:.2f} s, of it", {k: round(v, 2) for k, v in spent.items()})
    print("peak allocated", torch.cuda.max_memory_allocated() >> 20, "MiB, reserved", torch.cuda.max_memory_reserved() >> 20, "MiB")


if __name__ == "__main__":
    main()
