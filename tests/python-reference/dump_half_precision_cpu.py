"""Reference outputs for models whose published weights are 16-bit, computed by diffusers in F32 on the CPU from the stored values.

Writes one SD 1.5 UNet forward, one SD 1.5 VAE decode and (with --flux2-vae) one FLUX.2 VAE decode, with their inputs, for
HalfPrecisionCpuRealWeightsTests.

    python dump_half_precision_cpu.py --sd15 v1-5-pruned-emaonly-fp16.safetensors --flux2-vae <diffusers vae file> --out ref.safetensors
"""
import argparse

import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline
from diffusers.models.activations import GEGLU
from diffusers.models.attention_processor import AttnProcessor
from safetensors.torch import load_file, save_file


def tanh_geglu(self, hidden, *args, **kwargs):
    value, gate = self.proj(hidden).chunk(2, dim=-1)
    return value * torch.nn.functional.gelu(gate, approximate="tanh")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd15", required=True)
    parser.add_argument("--flux2-vae")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    random = torch.Generator("cpu").manual_seed(7)
    out = {}

    pipe = StableDiffusionPipeline.from_single_file(args.sd15, torch_dtype=torch.float32, safety_checker=None)
    unet, vae = pipe.unet.eval(), pipe.vae.eval()
    unet.set_attn_processor(AttnProcessor())
    latent = torch.randn(1, 4, 32, 32, generator=random)
    text = torch.randn(1, 77, 768, generator=random)
    out["unet.latent"], out["unet.text"] = latent, text
    out["unet.out_exact_gelu"] = unet(latent, 481, encoder_hidden_states=text).sample
    GEGLU.forward = tanh_geglu  # the engine's UNet uses the tanh approximation on every backend
    out["unet.out"] = unet(latent, 481, encoder_hidden_states=text).sample
    z = torch.randn(1, 4, 24, 24, generator=random) * 0.8
    out["vae.latent"] = z
    out["vae.out"] = vae.decode(z / vae.config.scaling_factor).sample

    if args.flux2_vae:
        flux = AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=32, block_out_channels=(128, 256, 512, 512), layers_per_block=2,
            down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4, norm_num_groups=32)
        state = {k: v.float() for k, v in load_file(args.flux2_vae).items() if not k.startswith("bn.")}
        flux.load_state_dict(state, strict=True)
        z = torch.randn(1, 32, 24, 24, generator=random)
        out["flux2.latent"] = z
        out["flux2.out"] = flux.eval().decode(z).sample

    save_file({k: v.contiguous().clone() for k, v in out.items()}, args.out)
    for key, value in out.items():
        print(key, tuple(value.shape), f"std {value.std():.4f}")


if __name__ == "__main__":
    main()
