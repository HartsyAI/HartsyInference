"""L3 oracle for the Duo reference-image encode (HartsyInference phase B2).

Runs upstream inclusionAI/Duo's own code for the assistant portrait: media_features.read_image (EXIF transpose, RGB, ImageOps.fit with
LANCZOS to the output size) and StreamingVideoCodec.encode_reference (duo/models/codecs/video.py: pixels / 255, ImageNet normalisation,
the tiled 3D causal CNN encoder, posterior mean, per-channel latent normalisation, then the codec's feature dtype). The rows the DiT takes
come from duo/data/sequence.py video_rows. Everything runs on the CPU in float32 (no TF32), so the result is the exact F32 reference.

Three modes:
  tiny  A small seeded AutoencoderKLLegacy (channels 32/64, 16x spatial and 4x temporal like the release, a channel change so nin_shortcut
        runs, tiles of 64 with uneven overlaps so the tile blend runs on both axes) and two generated PNG portraits whose aspect ratios
        differ from the output's on each axis. Writes the PNGs, the encoder weights and the expected tensors next to --out.
  real  The released video VAE (only the encoder and quant_conv tensors are read) with the release's own config and tiling, on one image
        at a reduced size. Writes the expected tensors to --out.
  portrait  Writes the 600x700 test portrait the real-weight rows were recorded with (a seeded synthetic face-like pattern) to --out.

Ran on the Windows host's Python 3.12 (torch 2.6.0 CPU path, Pillow 13.0.0, diffusers 0.35.1), not in the hartsy-ref:cpu image, which is
not on that machine. --src is a read-only checkout of the pinned commit; nothing is downloaded here.

  python -I duo_l3_reference_oracle.py tiny --src <duo checkout> --out <dir> --commit <sha>
  python -I duo_l3_reference_oracle.py real --src <duo checkout> --out <file.safetensors> --commit <sha> --weights <model.safetensors> \
      --image <portrait.png> --height 288 --width 384
  python -I duo_l3_reference_oracle.py portrait --src <duo checkout> --out <portrait.png> --commit <sha>
"""

import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402
import torch  # noqa: E402

TINY_CONFIG = dict(
    in_channels=3, out_ch=3, ch=32, embed_dim=24, z_channels=24, use_3d_conv=True, num_res_blocks=1,
    ch_mult=[1, 1, 1, 1, 2], space_down=[2, 2, 2, 2, 1], space_up=[1, 2, 2, 2, 2], time_down=[1, 2, 2, 1, 1],
    padding_mode="reflect", use_t_isolated_gn=True, causal_encoder=True, causal_decoder=False, use_vit_decoder=True,
    vit_decoder_kwargs=dict(dim_head=8, heads=2, num_layers=1, ffn_activation_fn="silu", ffn_use_gated=True, norm_affine=True,
                            norm_type="rms_norm", qk_norm_affine=False, qk_norm_type="rms_norm", rope_dim_ratio=0.75, rope_theta=100.0),
    pixel_norm_type="imagenet",
)
TINY_FORWARD = dict(clip_length=17, token_drop=3, encoder_tiling=True, decoder_tiling=True, parallel_tiling=False, tile_size=64,
                    tile_overlap_min=16)
TINY_HEIGHT, TINY_WIDTH = 96, 224


def portrait(width, height, seed):
    """A smooth gradient with seeded noise, so the LANCZOS taps and the crop offset both show in the result."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    base = np.stack([255 * x / max(width - 1, 1), 255 * y / max(height - 1, 1), 128 + 100 * np.sin((x + 2 * y) / 7.0)], axis=-1)
    return np.clip(base + rng.normal(0, 24, base.shape), 0, 255).round().astype(np.uint8)


def build(src, config, forward):
    sys.path.insert(0, src)
    from duo.models.codecs._vae_runtime.native_vae.video_vae.klvae import AutoencoderKLLegacy
    import yaml

    with open(os.path.join(src, "duo/models/codecs/_vae_runtime/native_vae/video_vae.yaml"), encoding="utf-8") as f:
        released = yaml.safe_load(f)
    model = AutoencoderKLLegacy(**config)
    model.setup_forward(**forward)
    model.register_buffer("latents_mean", torch.tensor(released["latents_mean"]), persistent=False)
    model.register_buffer("latents_std", torch.tensor(released["latents_std"]), persistent=False)
    return model.eval().requires_grad_(False), released


def encode(src, model, rgb):
    """The codec's encode_reference with the model injected, once at its default feature dtype (bfloat16) and once in float32."""
    from duo.models.codecs.video import StreamingVideoCodec
    from duo.data.sequence import video_rows

    bf16 = StreamingVideoCodec(device="cpu", model=model).encode_reference(rgb)
    f32 = StreamingVideoCodec(device="cpu", model=model, feature_dtype=torch.float32).encode_reference(rgb)
    if bf16.dtype != torch.bfloat16 or f32.dtype != torch.float32 or tuple(f32.shape[:2]) != (24, 1):
        raise RuntimeError(f"unexpected reference {bf16.dtype} {f32.dtype} {tuple(f32.shape)}")
    return f32, bf16.float(), video_rows(f32)


def encoder_state(model):
    return {k: v.contiguous() for k, v in model.state_dict().items() if k.startswith("encoder.") or k.startswith("quant_conv.")}


def tiny(args):
    from PIL import Image
    from safetensors.torch import save_file

    torch.manual_seed(5)
    model, _ = build(args.src, TINY_CONFIG, TINY_FORWARD)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            else:
                fan_in = p[0].numel() if p.ndim > 1 else 1
                p.copy_(torch.randn_like(p) / fan_in ** 0.5)
    from duo.models.realization.modules.media_features import read_image

    os.makedirs(args.out, exist_ok=True)
    tensors = {}
    # Wide source (crops top and bottom, fractional box), tall source (crops the sides), and a towering source that Pillow resizes
    # vertical pass first (its height shrinks by more than twice what its width does), fitted to its own 96x128 output.
    for tag, (w, h, seed) in {"wide": (257, 98, 1), "tall": (101, 113, 2), "towering": (150, 500, 3)}.items():
        path = os.path.join(args.out, f"duo_l3_portrait_{tag}.png")
        Image.fromarray(portrait(w, h, seed)).save(path)
        fitted = read_image(path, *((128, 96) if tag == "towering" else (TINY_HEIGHT, TINY_WIDTH)))
        tensors[f"{tag}.fitted"] = torch.from_numpy(np.ascontiguousarray(fitted))
        if tag == "wide":
            f32, bf16, rows = encode(args.src, model, fitted)
            tensors["wide.latent_f32"] = f32.contiguous()
            tensors["wide.latent_bf16"] = bf16.contiguous()
            tensors["wide.rows"] = rows.contiguous()
    save_file(tensors, os.path.join(args.out, "duo_l3_reference_io.safetensors"),
              metadata={"source": "inclusionAI/Duo", "commit": args.commit, "height": str(TINY_HEIGHT), "width": str(TINY_WIDTH)})
    save_file(encoder_state(model), os.path.join(args.out, "duo_l3_reference_weights.safetensors"),
              metadata={"config": json.dumps(TINY_CONFIG), "forward": json.dumps(TINY_FORWARD)})
    print(f"wrote {args.out}: latent {tuple(tensors['wide.latent_f32'].shape)}, rows {tuple(tensors['wide.rows'].shape)}")


def real(args):
    from safetensors import safe_open
    from safetensors.torch import save_file

    sys.path.insert(0, args.src)
    import yaml

    with open(os.path.join(args.src, "duo/models/codecs/_vae_runtime/native_vae/video_vae.yaml"), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config.pop("latents_mean"), config.pop("latents_std")
    forward = config.pop("forward_kwargs", {})
    model, _ = build(args.src, config, forward)
    state = {}
    with safe_open(args.weights, framework="pt") as f:
        for key in f.keys():
            if key.startswith("encoder.") or key.startswith("quant_conv."):
                state[key] = f.get_tensor(key).float()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k.startswith("encoder.") or k.startswith("quant_conv.") for k in missing):
        raise RuntimeError(f"encoder keys differ: missing {missing[:5]}, unexpected {unexpected[:5]}")
    from duo.models.realization.modules.media_features import read_image

    fitted = read_image(args.image, args.height, args.width)
    f32, bf16, rows = encode(args.src, model, fitted)
    save_file({"fitted": torch.from_numpy(np.ascontiguousarray(fitted)), "latent_f32": f32.contiguous(), "latent_bf16": bf16.contiguous(),
               "rows": rows.contiguous()}, args.out,
              metadata={"source": "inclusionAI/Duo", "commit": args.commit, "height": str(args.height), "width": str(args.width)})
    print(f"wrote {args.out}: latent {tuple(f32.shape)}")


def test_portrait(args):
    from PIL import Image

    rng = np.random.default_rng(11)
    h, w = 700, 600
    y, x = np.mgrid[0:h, 0:w].astype(float)
    face = np.hypot(x - 300, y - 330) < 200
    img = np.stack([120 + 80 * np.sin(x / 40) + 60 * face, 90 + 70 * np.cos(y / 55) + 50 * face,
                    140 + 40 * np.sin((x + y) / 30) - 30 * face], -1) + rng.normal(0, 8, (h, w, 3))
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(args.out)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tiny", "real", "portrait"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--image")
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--width", type=int, default=384)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    with torch.no_grad():
        {"tiny": tiny, "real": real, "portrait": test_portrait}[args.mode](args)


if __name__ == "__main__":
    main()
