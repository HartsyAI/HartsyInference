"""The VAE decode of the reference's final latent in float32 on the CPU: the precision floor for the decoded picture, and a check of its black level.

The engine's decoded picture sits about 0.013 (1.7 of 255 levels) above diffusers' bf16 decode in the black background, so a mattes' background is not exactly 0. This decodes the
reference's own final latent (`latents_3` of `dump_reference.py`) and the engine's (`step3_latent.npy`) with the same VAE weights in float32 and in bf16, and prints, over the pixels the reference decodes
as background (all channels below -0.9): the mean of each decode, and the mean and RMS of the difference to the engine's `decoded.npy`.

    python -I vae_floor.py --vae-dir <FLUX.2 VAE folder> --reference <x.reference.safetensors> --engine <stage dump folder>

Uses CUDA when it is there (`hartsy-ref:rmbg3-gpu`, `docker run --gpus all`: a float32 decode of a 1152x864 picture fits a 12 GB card); on the CPU container (`hartsy-ref:rmbg3`) it takes far longer than 40 minutes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae-dir", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="write the float32 decode of the engine latent here (diffusers_f32_of_engine_latent.npy) for the engine-side probe")
    args = parser.parse_args()

    from diffusers import AutoencoderKLFlux2, BriaFibo2Pipeline
    from safetensors.numpy import load_file

    ref = load_file(str(args.reference))
    latents0 = torch.from_numpy(ref["latents_3"].copy())
    reference_decoded = ref["decoded"][0]
    engine_decoded = np.load(args.engine / "decoded.npy")[0]
    background = reference_decoded.max(axis=0) < -0.9

    def report(name: str, picture: np.ndarray) -> None:
        d_engine = (engine_decoded - picture)[:, background]
        d_ref = (picture - reference_decoded)[:, background]
        print(f"{name:20s} background mean {picture[:, background].mean():+.4f} | engine minus it: mean {d_engine.mean():+.4f} rms {np.sqrt((d_engine ** 2).mean()):.4f}"
              f" | it minus the GPU bf16 reference: mean {d_ref.mean():+.4f} rms {np.sqrt((d_ref ** 2).mean()):.4f}")

    print(f"background pixels {background.mean():.3f}; GPU bf16 reference mean {reference_decoded[:, background].mean():+.4f}; "
          f"engine mean {engine_decoded[:, background].mean():+.4f}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine_latent = torch.from_numpy(np.load(args.engine / "step3_latent.npy"))
    for dtype, label in ((torch.float32, "float32"), (torch.bfloat16, "bf16")):
        vae = AutoencoderKLFlux2.from_pretrained(str(args.vae_dir), torch_dtype=dtype).eval().to(device)
        for source, latent_name, latent_in in (("reference latent", "ref", latents0), ("ENGINE latent", "eng", engine_latent)):
            latents = BriaFibo2Pipeline._patchify_latents(latent_in.to(device))
            mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.dtype)
            scale = (1 / torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps)).view(1, -1, 1, 1).to(latents.dtype)
            latents = BriaFibo2Pipeline._unpatchify_latents(latents / scale + mean)
            with torch.no_grad():
                picture = vae.decode(latents.to(dtype), return_dict=False)[0]
            report(f"{device} {label} of the {source}", picture[0].float().cpu().numpy())
            if args.out and label == "float32" and latent_name == "eng":
                args.out.mkdir(parents=True, exist_ok=True)
                np.save(args.out / "diffusers_f32_of_engine_latent.npy", picture.float().cpu().numpy())
            del picture
            torch.cuda.empty_cache()
        del vae


if __name__ == "__main__":
    sys.exit(main())
