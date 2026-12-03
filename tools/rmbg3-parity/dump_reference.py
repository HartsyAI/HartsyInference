"""RMBG 3.0 reference run: Bria's diffusers pipeline on saved starting noise, with every stage kept for the engine comparison.

Reference: huggingface/diffusers @ 98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c (pipeline_bria_fibo2.py, image_processor.py,
transformer_bria_fibo2.py), install from that commit; torch >= 2.6; a transformers that has Qwen3VLForConditionalGeneration. RMBG 3.0 is
a transformer only: it is loaded from `briaai/RMBG-3.0` (gated, auto) and run inside the edit-turbo pipeline (`briaai/Fibo-2.0-edit-turbo`,
gated, auto), as the model card does. Log in with `hf auth login` (or HF_TOKEN in the environment) on the machine that runs this; never
write the token anywhere.

    python -I dump_reference.py --images <png|jpg> [<png|jpg> ...] --out <dir> [--mode resident|model|sequential] [--staged]

Per image `<stem>` it writes, in `--out`:
  <stem>.noise.npy         the starting noise, float32 C-order (1, 32, H/8, W/8) at the trained size: what the engine reads through
                           `diagnostics.fibo2NoiseNpy`. Drawn once (torch CPU generator, --seed) and reused if the file exists.
  <stem>.reference.safetensors  float32 stage tensors: prompt_embeds (B,6,T,7680), prompt_embeds_mask (T), image_latents (1,32,H/8,W/8),
                           sigmas, timesteps, velocity_0..3 (the transformer's output each step), latents_0..3 (after each step),
                           decoded (the VAE output before postprocess), picture_u8 (H,W,3), matte_u8 (source H,W)
  <stem>.picture.png, <stem>.matte.png   the 8-bit decoded picture and the matte (`convert("L")` then LANCZOS to the source size)
  <stem>.json              versions, pinned commit, input sha256, trained size, mu, timings (per stage and per step), CUDA peak memory

--staged encodes the prompt first, frees the Qwen3-VL encoder, then loads the transformer: needed when host RAM cannot hold both
(16.3 GB transformer + 8.9 GB encoder in bf16). Results are identical to the unstaged run (same prompt_embeds); it is not a speed number.
--mode picks the transformer placement: resident (whole pipeline on the GPU; the card quotes 28.5 GiB peak, so 32 GB-class cards),
model (enable_model_cpu_offload), sequential (enable_sequential_cpu_offload, for a 12 GB card; slow).

Never run on real weights when this file was written (2026-12-03). The first run is the dry run; read its json before trusting a tensor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

PINNED_COMMIT = "98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c"
INSTRUCTION = ("Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. "
               "Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.")
PROMPT = json.dumps({"edit_instruction": INSTRUCTION})
STEPS = 4
GUIDANCE = 1.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_transformer(args):
    from diffusers import BriaFibo2Transformer2DModel
    t0 = time.perf_counter()
    source = args.transformer_dir or args.transformer_repo
    kwargs = {} if args.transformer_dir else {"subfolder": "transformer"}
    transformer = BriaFibo2Transformer2DModel.from_pretrained(source, torch_dtype=torch.bfloat16, **kwargs)
    return transformer, time.perf_counter() - t0


SCHEDULER_CONFIG = {  # ml-resources/Fibo-2.0-edit-turbo @ fce030b scheduler/scheduler_config.json (the original repo is gated)
    "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 4096, "max_shift": 1.15,
    "num_train_timesteps": 1000, "shift": 3.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False}
FIBO_IMAGE_SIZE = {"longest_edge": 1605632, "shortest_edge": 3136}  # processor_config.json of the same mirror


def local_components(args, with_encoder: bool) -> dict:
    """Scheduler, VAE and (when asked) Qwen3-VL encoder and processor built from local single files and small ungated configs, no gated repo:
    the VAE from --vae-dir (a diffusers-layout folder: black-forest-labs/FLUX.2-klein-4B's ungated vae/, whose 250 float tensors equal the Comfy flux2-vae.safetensors
    rounded to bf16, checked), the encoder from --encoder-file (HF key names) with the config of
    --encoder-config-repo, the processor from that repo with Fibo's image size limits."""
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    from safetensors.torch import load_file
    parts = {"scheduler": FlowMatchEulerDiscreteScheduler(**SCHEDULER_CONFIG)}
    parts["vae"] = AutoencoderKLFlux2.from_pretrained(str(args.vae_dir), torch_dtype=torch.bfloat16)
    if with_encoder:
        from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
        # The processor first: it is the part that fails on a missing package, and the encoder load below takes minutes.
        parts["processor"] = AutoProcessor.from_pretrained(args.encoder_config_repo, size=FIBO_IMAGE_SIZE)
        config = AutoConfig.from_pretrained(args.encoder_config_repo)
        encoder = Qwen3VLForConditionalGeneration._from_config(config, torch_dtype=torch.bfloat16)
        result = encoder.load_state_dict(load_file(str(args.encoder_file)), strict=False)
        print("encoder load: missing", result.missing_keys[:6], "unexpected", result.unexpected_keys[:6], flush=True)
        encoder.tie_weights()
        parts["text_encoder"] = encoder.eval()
    else:
        parts.update(text_encoder=None, processor=None)
    return parts


def load_pipeline(args, transformer, with_encoder: bool):
    from diffusers import BriaFibo2Pipeline
    if args.encoder_file:
        return BriaFibo2Pipeline(transformer=transformer, **local_components(args, with_encoder))
    parts = {"transformer": transformer}
    if not with_encoder:
        parts.update(text_encoder=None, processor=None)
    return BriaFibo2Pipeline.from_pretrained(args.pipeline_repo, torch_dtype=torch.bfloat16, **parts)


def place(pipe, mode: str) -> None:
    if mode == "resident":
        pipe.to("cuda")
    elif mode == "model":
        pipe.enable_model_cpu_offload()
    elif mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        raise SystemExit(f"unknown --mode {mode}")


def trained_size(pipe, source: Image.Image) -> tuple[int, int]:
    # The pipeline's own default for an edit with no height/width: the size trained for the first image's aspect ratio.
    area = (pipe.default_sample_size * pipe.vae_scale_factor) ** 2
    return pipe.image_processor.get_image_size(source.width / source.height, area=area)


def run_image(args, path: Path, out: Path, runner) -> None:
    source = Image.open(path).convert("RGB")
    stem = path.stem
    record: dict = {"input": path.name, "input_sha256": sha256(path), "source_size": list(source.size), "commit": PINNED_COMMIT,
                    "torch": torch.__version__, "mode": args.mode, "staged": args.staged, "seed": args.seed}
    import diffusers, transformers
    record["diffusers"], record["transformers"] = diffusers.__version__, transformers.__version__
    record["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    width, height = trained_size(runner.pipe, source)
    record["trained_size"] = [width, height]
    noise_path = out / f"{stem}.noise.npy"
    shape = (1, runner.pipe.transformer.config.in_channels, height // runner.pipe.vae_scale_factor, width // runner.pipe.vae_scale_factor)
    if noise_path.exists():
        noise = torch.from_numpy(np.load(noise_path))
        if tuple(noise.shape) != shape or noise.dtype != torch.float32:
            raise SystemExit(f"{noise_path} is {tuple(noise.shape)} {noise.dtype}; this image needs float32 {shape}")
    else:
        generator = torch.Generator("cpu").manual_seed(args.seed)
        noise = torch.randn(shape, generator=generator, dtype=torch.float32)
        np.save(noise_path, np.ascontiguousarray(noise.numpy()))
    record["noise_sha256"] = hashlib.sha256(np.ascontiguousarray(noise.numpy()).tobytes()).hexdigest()

    tensors: dict[str, torch.Tensor] = {}
    step_times: list[float] = []
    clock = {"last": None}

    def on_transformer(_module, _args, _kwargs, output):
        sync()
        now = time.perf_counter()
        tensors[f"velocity_{len(step_times)}"] = output[0].detach().float().cpu().contiguous()  # index = this call's step, before it is counted
        if clock["last"] is not None:
            step_times.append(now - clock["last"])
        clock["last"] = None

    def before_transformer(_module, _args, _kwargs):
        sync()
        clock["last"] = time.perf_counter()

    def on_step(_pipe, index, _timestep, callback_kwargs):
        tensors[f"latents_{index}"] = callback_kwargs["latents"].detach().float().cpu().contiguous()
        return callback_kwargs

    pipe = runner.pipe
    handles = [pipe.transformer.register_forward_pre_hook(before_transformer, with_kwargs=True),
               pipe.transformer.register_forward_hook(on_transformer, with_kwargs=True)]
    original_prepare, original_decode, original_encode = pipe.prepare_image_latents, pipe.vae.decode, pipe.encode_prompt

    def encode(*a, **k):
        result = original_encode(*a, **k)
        tensors["prompt_embeds"] = result[0].detach().float().cpu().contiguous()
        if result[1] is not None:
            tensors["prompt_embeds_mask"] = result[1].cpu().to(torch.uint8)
        return result

    def prepare(*a, **k):
        result = original_prepare(*a, **k)
        tensors["image_latents"] = result[0].detach().float().cpu().contiguous()
        return result

    def decode(*a, **k):
        result = original_decode(*a, **k)
        tensors["decoded"] = result[0].detach().float().cpu().contiguous()
        return result

    pipe.prepare_image_latents, pipe.vae.decode, pipe.encode_prompt = prepare, decode, encode
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    try:
        call = dict(image=source, num_inference_steps=STEPS, guidance_scale=GUIDANCE, latents=noise,
                    callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"])
        if runner.prompt_embeds is not None:
            call.update(prompt_embeds=runner.prompt_embeds, prompt_embeds_mask=runner.prompt_embeds_mask)
        else:
            call["prompt"] = PROMPT
        picture = pipe(**call).images[0]
    finally:
        for handle in handles:
            handle.remove()
        pipe.prepare_image_latents, pipe.vae.decode, pipe.encode_prompt = original_prepare, original_decode, original_encode
    sync()
    record["pipeline_seconds"] = time.perf_counter() - t0
    record["encode_seconds"] = runner.encode_seconds
    record["step_seconds"] = step_times
    record["cuda_peak_allocated_mib"] = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    record["sigmas"] = [float(x) for x in pipe.scheduler.sigmas]
    record["timesteps"] = [float(x) for x in pipe.scheduler.timesteps]
    patch = pipe.transformer.config.patch_size
    record["image_seq_len"] = (shape[2] // patch) * (shape[3] // patch)

    matte = picture.convert("L").resize(source.size, Image.LANCZOS)
    tensors["sigmas"] = torch.tensor(record["sigmas"], dtype=torch.float32)
    tensors["timesteps"] = torch.tensor(record["timesteps"], dtype=torch.float32)
    tensors["picture_u8"] = torch.from_numpy(np.array(picture.convert("RGB")))
    tensors["matte_u8"] = torch.from_numpy(np.array(matte))
    save_file(tensors, str(out / f"{stem}.reference.safetensors"))
    picture.save(out / f"{stem}.picture.png")
    matte.save(out / f"{stem}.matte.png")
    (out / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{stem}: trained {width}x{height}, {record['pipeline_seconds']:.1f} s, peak {record['cuda_peak_allocated_mib']} MiB", flush=True)


class Runner:
    """Holds the pipeline and, when staged, the prompt embeddings of the one fixed prompt for each source image."""
    pipe = None
    prompt_embeds = None
    prompt_embeds_mask = None
    encode_seconds = None  # staged runs only: the Qwen3-VL encode of this image's prompt, outside pipeline_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["resident", "model", "sequential"], default="model")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--transformer-repo", default="briaai/RMBG-3.0")
    parser.add_argument("--transformer-dir", help="a local diffusers-layout transformer folder instead of the repo")
    parser.add_argument("--pipeline-repo", default="briaai/Fibo-2.0-edit-turbo")
    parser.add_argument("--encoder-file", type=Path, help="local Qwen3-VL-4B bf16 safetensors (HF key names): builds the pipeline from local files, no gated repo")
    parser.add_argument("--vae-dir", type=Path, help="diffusers-layout FLUX.2 VAE folder (config.json + diffusion_pytorch_model.safetensors); needed with --encoder-file")
    parser.add_argument("--encoder-config-repo", default="Qwen/Qwen3-VL-4B-Instruct", help="ungated repo for the encoder config and the processor")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        sys.exit("no CUDA device: the 8B transformer does not run on this reference's CPU path in useful time")

    runner = Runner()
    transformer, load_seconds = None, 0.0
    for path in args.images:
        if args.staged:
            # Stage 1: encoder + vae only; the prompt embeddings depend on the image (the vision tokens), so this runs per image.
            pipe = load_pipeline(args, None, with_encoder=True)
            pipe.to("cuda")
            source = Image.open(path).convert("RGB")
            width, height = trained_size(pipe, source)
            _vae_images, encoder_images = pipe.image_processor.preprocess(
                [source], height=height, width=width, area=(pipe.default_sample_size * pipe.vae_scale_factor) ** 2,
                text_encoder_image_size=pipe.text_encoder_image_size)
            sync()
            t_encode = time.perf_counter()
            with torch.no_grad():
                runner.prompt_embeds, runner.prompt_embeds_mask = pipe.encode_prompt(PROMPT, encoder_images, torch.device("cuda"))
            sync()
            runner.encode_seconds = time.perf_counter() - t_encode
            runner.prompt_embeds = runner.prompt_embeds.cpu()
            runner.prompt_embeds_mask = None if runner.prompt_embeds_mask is None else runner.prompt_embeds_mask.cpu()
            vae, scheduler = pipe.vae, pipe.scheduler
            del pipe
            torch.cuda.empty_cache()
            if transformer is None:
                transformer, load_seconds = load_transformer(args)
            from diffusers import BriaFibo2Pipeline
            runner.pipe = BriaFibo2Pipeline(transformer=transformer, scheduler=scheduler, vae=vae, text_encoder=None, processor=None)
        else:
            if runner.pipe is None:
                transformer, load_seconds = load_transformer(args)
                runner.pipe = load_pipeline(args, transformer, with_encoder=True)
        place(runner.pipe, args.mode)
        run_image(args, path, args.out, runner)
    print(f"transformer load {load_seconds:.1f} s")


if __name__ == "__main__":
    main()
