"""Sequential `torch.randn` draws from one seeded CPU generator, for the engine's stateful noise stream (`TorchCompatibleNoise.Stream`).

MovieRoll's rolling loop draws a chunk's noise, then the context noise, then the next chunk's noise, all from one `torch.Generator`; each draw continues the
stream. This saves a run of draws of different sizes (counts that are and are not multiples of 16) and the seed, so the C# stream is checked draw by draw.

  python -I dump_torch_noise_stream.py --out torch_noise_stream.json   (torch CPU, any recent version: the CPU stream is stable)
"""
import argparse

import torch
import json

SEED = 7
SHAPES = [(1, 2, 5, 3, 7), (1, 2, 4, 3, 7), (1, 2, 4, 2, 8), (1, 32, 4, 3, 5), (1, 2, 5, 3, 7), (1, 3, 2, 2, 5)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    draws = [{"shape": list(shape), "values": torch.randn(shape, generator=generator, dtype=torch.float32).flatten().tolist()} for shape in SHAPES]
    with open(args.out, "w") as handle:
        json.dump({"seed": SEED, "torch": torch.__version__, "draws": draws}, handle)
    print("wrote", args.out, "torch", torch.__version__)


if __name__ == "__main__":
    main()
