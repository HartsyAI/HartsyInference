"""torch's CUDA randn for seed 0, as the RMBG 3.0 model card draws its starting noise.

The card calls the pipeline with `generator=torch.Generator("cuda").manual_seed(0)`, so the starting latents are
`torch.randn(shape, generator=<that>, device="cuda", dtype=torch.float32)`. This writes the draws for the shapes below, with the card's device's
multiProcessorCount and maxThreadsPerMultiProcessor (the CUDA kernel caps its grid by them, which changes which Philox stream feeds which element once
the tensor is large), as a small JSON fixture for `TorchCudaNoiseTests` and, with --full, the whole tensors as .npy for a bit comparison.

    python -I dump_cuda_randn.py --out <folder> [--full]

Run in the GPU container (`hartsy-ref:rmbg3-gpu`, `docker run --gpus all`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

SHAPES = {"small_1x32x16x16": (1, 32, 16, 16), "mid_1x32x40x48": (1, 32, 40, 48), "trained_1x32x108x144": (1, 32, 108, 144), "trained_1x32x104x156": (1, 32, 104, 156)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    fixture = {"torch": torch.__version__, "gpu": props.name, "multiProcessorCount": props.multi_processor_count,
               "maxThreadsPerMultiProcessor": props.max_threads_per_multi_processor, "seed": 0, "cases": []}
    for name, shape in SHAPES.items():
        generator = torch.Generator("cuda").manual_seed(0)
        noise = torch.randn(shape, generator=generator, device="cuda", dtype=torch.float32).cpu().numpy().ravel()
        # A second draw from the same generator: the engine must continue the stream as torch's offset bookkeeping does.
        second = torch.randn((1, 32, 16, 16), generator=generator, device="cuda", dtype=torch.float32).cpu().numpy().ravel()
        step = max(1, noise.size // 400)
        fixture["cases"].append({"name": name, "shape": list(shape), "numel": int(noise.size), "head": noise[:32].tolist(), "tail": noise[-32:].tolist(),
                                 "stride": step, "sampled": noise[::step].tolist(), "sum": float(noise.astype(np.float64).sum()),
                                 "sumsq": float((noise.astype(np.float64) ** 2).sum()), "secondDrawHead": second[:32].tolist(),
                                 "secondDrawSum": float(second.astype(np.float64).sum())})
        if args.full:
            np.save(args.out / f"{name}.npy", noise.reshape(shape))
    (args.out / "torch_cuda_randn_fixture.json").write_text(json.dumps(fixture), encoding="utf-8")
    print(props.name, props.multi_processor_count, props.max_threads_per_multi_processor)


if __name__ == "__main__":
    main()
