"""Released-weight decode of the HunyuanVideo-1.5 causal VAE with MovieRoll's own code at 0b5f73e, for the engine's real-weight VAE parity test.

Loads `streaming_vae.AutoencoderKLConv3D` exactly as `movieroll.models.autoencoders.vae_loader.load_vae` does (config.json plus the released
safetensors, strict), draws a seeded latent, divides it by the config's scaling factor as `generate.py` does, and decodes it twice on the CPU in F32:
once in one piece (`streaming_mode=False`) and once through the T-cache streaming decode in chunks of `--chunk` latent frames. Saves the latent
(as drawn, before the scale), both decodes and the config scale. The two decodes are the same function in MovieRoll; the file keeps both so the
engine's whole-clip decode is compared with the one upstream's pipeline uses (the streaming one).

This file needs the checkout on the path, so it runs without `-I`:
  PYTHONPATH=<MovieRoll 0b5f73e> python dump_hy15_vae_real.py --vae-config <vae/config.json> --vae-weights <diffusion_pytorch_model.safetensors> \
      --frames 5 --height 17 --width 30 --chunk 2 --seed 7 --out vae_real.safetensors

`--frames/--height/--width` are latent sizes (480x272 pixels, 17 frames is 5 x 17 x 30).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae-config", required=True)
    parser.add_argument("--vae-weights", required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--height", type=int, default=17)
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--chunk", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False

    from movieroll.models.autoencoders.streaming_vae import AutoencoderKLConv3D, decode_latent_chunks_streaming

    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(args.vae_config, os.path.join(folder, "config.json"))
        config = AutoencoderKLConv3D.load_config(folder)
    vae = AutoencoderKLConv3D.from_config(config)
    vae.load_state_dict(load_file(args.vae_weights), strict=True)
    vae.eval()
    scale = float(vae.config.scaling_factor)
    shift = vae.config.shift_factor
    print(f"scaling_factor {scale} shift_factor {shift}", flush=True)

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    latent = torch.randn(1, vae.config.latent_channels, args.frames, args.height, args.width, generator=generator)
    z = latent / scale
    if shift is not None:
        z = z + float(shift)

    start = time.time()
    with torch.no_grad():
        whole = vae.decode(z, return_dict=False, streaming_mode=False)[0]
    print(f"whole decode {time.time() - start:.1f}s {tuple(whole.shape)}", flush=True)

    start = time.time()
    chunks = decode_latent_chunks_streaming(vae, z.split(args.chunk, dim=2), vae_dtype=torch.float32, device=torch.device("cpu"))
    streamed = torch.cat(chunks, dim=2)
    print(f"streaming decode {time.time() - start:.1f}s {tuple(streamed.shape)}", flush=True)

    diff = (whole - streamed).abs().max().item()
    print(f"whole vs streaming max abs {diff:.3e}", flush=True)
    save_file({"latent": latent.contiguous(), "decoded_whole": whole.contiguous(), "decoded_streaming": streamed.contiguous(),
               "scaling_factor": torch.tensor([scale])}, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
