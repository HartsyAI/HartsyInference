"""L3b oracle for the Duo streamed codec decode on tiny seeded codecs (HartsyInference, Duo close-out P1, second part).

Runs upstream inclusionAI/Duo's own decode code, unmodified:
  video  StreamingVideoCodec (duo/models/codecs/video.py, the `native` backend, the offline codec's default) on a seeded AutoencoderKLLegacy
         with the release's decoder layout at a tiny size (the L3 oracle's TINY_CONFIG: ViT decoder, 16x spatial, 4x temporal, tiles of 64
         with overlap at least 16): start_decode, decode_block per 5-latent chunk (the first returns nothing, each later one publishes the
         previous chunk's 17 frames from a 7- or 12-latent window), finish_decode (the last two latents repeated). A wrapper on the model's
         decode_temporal records each window it receives and the float pixels it returns, before the ImageNet revert and the uint8 rounding.
  audio  AudioVAE.decode_block (duo/models/realization/modules/audio_vae.py) on a seeded DacAudioVAE with the release's BigVGAN layout at a
         tiny width (32 kHz, upsample rates 5,5,2,2,2,2,2, so 800 samples per latent step): each block decoded alone and cut to the clock's
         sample count (serving/common.py clock_block). decode_block moves the model and latent to CUDA; this run is CPU only, so the instance's
         `to` and Tensor.cuda are redirected to the CPU for the call (the arithmetic is upstream's).

Upstream's live server decodes video with the `solarx` backend instead (serving/intent_codec_worker.py); that decoder is not compared here.

The host's diffusers lacks two names upstream's DiT module imports; this oracle imports no DiT, so no shim is needed. Run with -I on a Python
with torch; --src is a checkout of the pinned commit. Nothing is downloaded.

  python -I duo_l3b_codec_stream_oracle.py --src <Duo checkout> --out <dir> --commit <sha>
"""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _knob in ("DUO_MEDIA_VAE_DECODER_TEMPORAL_CAT_DTYPE", "DUO_MEDIA_VAE_DECODER_STREAM_TEMPORAL_CAT"):
    os.environ.pop(_knob, None)  # upstream defaults: streaming temporal concat on, no cast

import torch  # noqa: E402

CHUNKS = 3  # windows of 7 and 12 latents, then the end-of-stream window with the last two latents repeated
LATENT_HW = (4, 5)  # 64x80 pixels: two tiles of 64 across, so the tile blend runs
PIXEL_STRIDE = 4  # the float pixels are stored at every 4th row and column; the published RGB is stored whole
SEED = 20261209
AUDIO_CONFIG = dict(encoder_dim=4, encoder_rates=[2, 4, 4, 5, 5], latent_dim=16, decoder_dim=128, decoder_rates=[5, 5, 2, 2, 2, 2, 2],
                    sample_rate=32000, vae_latent_channels=32, attn_proj=False, decoder_type="bigvgan")


def seed_weights(model, generator):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("original0"):  # weight-norm gains
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=generator))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=generator))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn(p.shape, generator=generator))
            elif name.endswith("alpha") or name.endswith("beta"):  # SnakeBeta, log scale
                p.copy_(0.1 * torch.randn(p.shape, generator=generator))
            else:
                fan_in = p[0].numel() if p.ndim > 1 else 1
                p.copy_(torch.randn(p.shape, generator=generator) / fan_in ** 0.5)


def video(src, generator, tensors):
    from duo_l3_reference_oracle import TINY_CONFIG, TINY_FORWARD, build
    from duo.models.codecs.video import StreamingVideoCodec

    model, _ = build(src, TINY_CONFIG, TINY_FORWARD)
    seed_weights(model, generator)
    for name, value in model.state_dict().items():
        if name.startswith("decoder.") or name.startswith("post_quant_conv."):
            tensors[f"video.w.{name}"] = value.contiguous()

    # Upstream's own blend, observed: how many values of each overlap lie outside [0, 1] after the ImageNet denormalize, per blend axis.
    # A clamp before the blend and one after it differ only there, so each test case asserts a nonzero count before it compares.
    overlaps = {"frames": 0, "tiles": 0}
    original_blend = model.blend
    pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    def counted(a, b, blend_extent, dim):
        extent = min(a.shape[dim], b.shape[dim], blend_extent)
        for part in (a.narrow(dim, a.shape[dim] - extent, extent), b.narrow(dim, 0, extent)):
            unit = part.float() * pixel_std + pixel_mean
            overlaps["frames" if dim in (-3, 2) else "tiles"] += int(((unit < 0) | (unit > 1)).sum())
        return original_blend(a, b, blend_extent, dim)

    model.blend = counted  # instance attribute, as decode_temporal below

    def taken():
        result = dict(overlaps)
        overlaps.update(frames=0, tiles=0)
        return result

    windows = []
    original = model.decode_temporal

    def recorded(z):
        pixels = original(z)
        windows.append((z.detach().clone(), pixels.detach().clone(), taken()))
        return pixels

    model.decode_temporal = recorded  # instance attribute: the class and its file are untouched
    codec = StreamingVideoCodec(device="cpu", model=model, feature_dtype=torch.float32)
    chunks = [torch.randn(24, 5, *LATENT_HW, generator=generator) for _ in range(CHUNKS)]
    codec.start_decode(chunks[0][:, :1])
    calls = []
    # _decode_native opens torch.autocast("cuda", bfloat16). With CUDA hidden, torch's bf16 capability probe fails before the context opens;
    # on CPU tensors a CUDA autocast changes nothing, so the probe is answered and the decode runs in float32. On a GPU upstream decodes in bf16.
    torch.cuda.is_bf16_supported = lambda *args, **kwargs: True
    with torch.no_grad():
        for i, chunk in enumerate(chunks):
            tensors[f"video.chunk{i}"] = chunk.contiguous()
            calls.append(("chunk", codec.decode_block(chunk)))
        calls.append(("end", codec.finish_decode()))
    schedule = []
    for call, (kind, packets) in enumerate(calls):
        schedule.append(dict(call=call, kind=kind, blocks=[p["block"] for p in packets],
                             windows=[int(p["metrics"]["video_window_latents"]) for p in packets]))
        for p in packets:
            tensors[f"video.rgb{p['block']}"] = torch.from_numpy(p["frames"].copy()).contiguous()
    vae = codec._native()
    for k, (z, pixels, _) in enumerate(windows):
        # The window the decoder received, normalized back as the stream holds it, and its raw float pixels (ImageNet space).
        normalized = (z[0] - vae.latents_mean[:, None, None, None]) / vae.latents_std[:, None, None, None]
        tensors[f"video.window{k}.latent"] = normalized.contiguous()
        tensors[f"video.window{k}.pixels"] = pixels[0, :, :, ::PIXEL_STRIDE, ::PIXEL_STRIDE].contiguous()
    # One latent frame through the tiled decode alone (the single-frame branch an image decode takes), on its own seed so the tensors above
    # do not move. The clamp-order check needs overlap columns that hold values outside [0, 1].
    still = torch.randn(24, 1, *LATENT_HW, generator=torch.Generator().manual_seed(SEED + 5))
    with torch.no_grad():
        z = still[None] * vae.latents_std[None, :, None, None, None] + vae.latents_mean[None, :, None, None, None]
        raw = vae._adaptive_decode(z)  # [1, 3, 4, H, W]; the engine keeps the last of the four frames
    tensors["video.still.latent"] = still.contiguous()
    tensors["video.still.pixels"] = raw[0, :, -1:, ::PIXEL_STRIDE, ::PIXEL_STRIDE].contiguous()
    still_overlaps = taken()
    # Twelve latents at 64x64: one spatial tile, three temporal chunks, so only the frame blend separates the two clamp orders.
    temporal = torch.randn(24, 12, 4, 4, generator=torch.Generator().manual_seed(SEED + 6))
    with torch.no_grad():
        z = temporal[None] * vae.latents_std[None, :, None, None, None] + vae.latents_mean[None, :, None, None, None]
        raw = original(z)
    tensors["video.temporal.latent"] = temporal.contiguous()
    tensors["video.temporal.pixels"] = raw[0, :, :, ::PIXEL_STRIDE, ::PIXEL_STRIDE].contiguous()
    temporal_overlaps = taken()
    overlap_counts = dict(windows=[w[2] for w in windows], still=still_overlaps, temporal=temporal_overlaps)
    return dict(chunks=CHUNKS, latent_hw=list(LATENT_HW), pixel_stride=PIXEL_STRIDE, schedule=schedule, windows=len(windows),
                overlap_values_outside_unit=overlap_counts,
                config=TINY_CONFIG, forward=TINY_FORWARD, precision="float32 on the CPU; upstream's GPU decode runs under CUDA bf16 autocast")


def settle_audio(model, generator):
    """Random weights drive the vocoder far past its final clamp to [-1, 1], which would hide any difference. Scales conv_post's weight-norm
    gain so one probe block's output before the clamp has RMS 0.25. Returns the scale."""
    seen = []
    handle = model.decoder.conv_post.register_forward_hook(lambda _m, _i, out: seen.append(out.detach().clone()))  # clamp_ follows in place
    with torch.no_grad():
        latent = torch.randn(2, 32, 29, generator=generator) * model.latents_std[None, :, None] + model.latents_mean[None, :, None]
        model.decode(latent)
    handle.remove()
    scale = 0.25 / float(seen[0].pow(2).mean().sqrt())
    with torch.no_grad():
        model.decoder.conv_post.parametrizations.weight.original0.mul_(scale)
    return scale


@contextmanager
def cpu_for_cuda(audio):
    """AudioVAE.decode_block calls self.to('cuda:0') and latent.cuda(); keep both on the CPU for this CPU-only run."""
    original_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    audio.to = lambda device: audio
    try:
        yield
    finally:
        torch.Tensor.cuda = original_cuda
        del audio.to


def audio(src, generator, tensors):
    import yaml
    from duo.models.realization.modules.native_vae.audio_vae.audio_vae import DacAudioVAE
    from duo.models.realization.modules.audio_vae import AudioVAE
    from duo.serving.common import clock_block

    with open(os.path.join(src, "duo/models/realization/modules/native_vae/audio_vae.yaml"), encoding="utf-8") as f:
        released = yaml.safe_load(f)
    model = DacAudioVAE(**AUDIO_CONFIG)
    model.register_buffer("latents_mean", torch.tensor(released["latents_mean"]), persistent=False)
    model.register_buffer("latents_std", torch.tensor(released["latents_std"]), persistent=False)
    model = model.eval().requires_grad_(False)
    seed_weights(model, generator)
    scale = settle_audio(model, generator)
    # Rounded to bfloat16 values and stored as BF16 to halve the fixture; both sides compute in F32 from the same values.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    # The released file's weight-norm names, which the engine reads (upstream's loader renames them to parametrizations on load).
    renames = ((".parametrizations.weight.original0", ".weight_g"), (".parametrizations.weight.original1", ".weight_v"))
    parameters = {name for name, _ in model.named_parameters()}
    for name, value in model.state_dict().items():
        if name.startswith("dec_in_proj.") or name.startswith("decoder."):
            mapped = next((name[: -len(old)] + new for old, new in renames if name.endswith(old)), name)
            # Parameters hold bfloat16 values; buffers (the anti-alias filters) stay F32 as upstream computes them.
            tensors[f"audio.w.{mapped}"] = (value.bfloat16() if name in parameters else value).contiguous()

    codec = AudioVAE(SimpleNamespace(duo=""), vae_dtype=torch.float32, feature_dtype=torch.float32, model=model, keep_on_gpu=True)
    blocks, clamped = [], 0
    with cpu_for_cuda(codec):
        for i in range(CHUNKS):
            row = clock_block(i)
            samples = row["audio_stop_sample"] - row["audio_start_sample"]
            latent = torch.randn(2, 32, 29, generator=generator)
            wave, metrics = codec.decode_block(latent, samples)
            tensors[f"audio.latent{i}"] = latent.contiguous()
            tensors[f"audio.wave{i}"] = wave.contiguous()
            clamped += int((wave.abs() >= 1).sum())
            blocks.append(dict(block=i, samples=samples, raw_samples=metrics["audio_raw_samples"], peak=metrics["audio_peak"]))
    return dict(config=AUDIO_CONFIG, conv_post_gain_scale=scale, blocks=blocks, clamped_samples=clamped)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", required=True)
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the L3 oracle's tiny video VAE
    sys.path.insert(0, args.src)
    generator = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    tensors = {}
    meta = dict(source="inclusionAI/Duo", commit=args.commit, oracle="tests/python-reference/duo_l3b_codec_stream_oracle.py",
                argv=["--src", "<Duo checkout @ commit>", "--out", "<out dir>", "--commit", args.commit], torch=torch.__version__, seed=SEED)
    meta["video"] = video(args.src, generator, tensors)
    meta["audio"] = audio(args.src, generator, tensors)
    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file

    save_file(tensors, os.path.join(args.out, "duo_l3b_codec_stream.safetensors"))
    with open(os.path.join(args.out, "duo_l3b_codec_stream.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.out}: {len(tensors)} tensors; video schedule {meta['video']['schedule']}; audio clamped {meta['audio']['clamped_samples']}")


if __name__ == "__main__":
    main()
