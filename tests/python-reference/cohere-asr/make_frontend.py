"""Front-end fixture: a synthetic 0.8 s clip, the reference features with the extractor's dither on and off, a torch.randn draw per seed,
and the symmetric Hann windows. Committed under tests/HartsyInference.Audio.Tests/Fixtures/CohereAsr/.

usage: python make_frontend.py <out_file>
"""
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_dump  # noqa: E402


def main():
    g = torch.Generator().manual_seed(11)
    n = 12800
    t = torch.arange(n, dtype=torch.float32) / 16000
    clip = 0.3 * torch.sin(2 * np.pi * 220 * t) + 0.15 * torch.sin(2 * np.pi * 1330 * t) * (t > 0.3) + 0.01 * torch.randn(n, generator=g)
    clip = (clip * 32768).round() / 32768  # a 16-bit clip, as the test wavs are
    tensors = {"clip": clip}
    for name, dither in (("mel_dithered", 1e-5), ("mel_plain", 0.0)):
        mel, length = ref_dump.features(clip.numpy().copy(), dither)  # features() dithers in place, so it gets a copy
        tensors[name] = mel[0, :length].contiguous().float()
    for count, seed in ((5, 5), (16, 16), (20, 20), (12800, 12800), (37, 12345)):
        gen = torch.Generator()
        gen.manual_seed(seed)
        tensors[f"randn_{count}_seed{seed}"] = torch.randn(count, dtype=torch.float32, generator=gen)
    for width in (1, 2, 7, 400):
        tensors[f"hann_symmetric_{width}"] = torch.hann_window(width, periodic=False)
    save_file(tensors, sys.argv[1])
    print({k: tuple(v.shape) for k, v in tensors.items()})


if __name__ == "__main__":
    main()
