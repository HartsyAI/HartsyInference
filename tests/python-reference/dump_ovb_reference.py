"""Dump a diffusers Flux2KleinPipeline reference for Open Vision Banana, for the real-weight C# comparison and the speed table.

The release (OpenVisionBanana/OpenVisionBanana @ d457d3f, common/flux2_runtime.py and the README quickstart) runs
Flux2KleinPipeline with the OVB transformer swapped in: the photo as `image`, guidance_scale 3.5, 28 steps, bf16, the prompt
verbatim. This script makes that same call once per task and captures, from inside the call, what the C# side needs:

    <out>/index.json                  {"tasks": [...]}: what OvbRealWeightParityTests reads
    <out>/<task>/meta.json            versions, settings, sizes, timings, peak VRAM
    <out>/<task>/reference.safetensors
        image_in        [h, w, 3]  f32 0..255   the photo as the pipeline holds it before its own resize-and-crop (area-capped at 1 MP)
        noise           [1, 128, H/16, W/16] f32 the initial latents, drawn once on the CPU, rounded to the run dtype (the
                                                pipeline rounds them so on entry) and passed as `latents=`
        cond, uncond    [1, 512, ctx] f32       the prompt embeddings the call used (uncond is the empty prompt)
        cond_ids, uncond_ids [512] f32          the input_ids the text encoder received, captured by a forward hook
        ref_image       [1, 3, H, W] f32        the preprocessed photo in [-1, 1]
        ref_tokens      [1, N, 128] f32         the packed, BatchNorm-normalized reference latents (posterior mode)
        ref_tokens_sample [1, N, 128] f32       the same with a posterior sample instead of the mode (for the mode check)
        latents_step_XX [1, N, 128] f32         the packed latents after each step
        final_latents   [1, N, 128] f32         the last step's latents, which the pipeline un-normalizes and decodes
        velocity_cond_XX, velocity_uncond_XX [1, N, 128] f32  the transformer's outputs at each step, cut to the target tokens
        sigmas          [steps + 1] f32         the schedule the call stepped through
        image           [H, W, 3]  f32 0..255   the decoded picture

Equal seeds do not give equal noise across implementations, so the C# side injects `noise` (and, in its second lane, `cond`,
`uncond` and `ref_tokens`). diffusers rounds the latents it steps to the run dtype every step, which hides a small velocity error
in the first, short steps; the saved velocities let the comparison score each forward directly.

Floor runs: `--inputs-from <a bf16 dump> --dtype fp32` repeats each task in fp32 with that dump's noise, embeddings and reference
tokens injected (no text encoder is loaded), so it is the C# side's second lane at full precision; the fp32 VAE's own reference
tokens are kept as ref_tokens_computed. `--text-floor` encodes the prompts with the fp32 text encoder on the CPU and writes
<task>/text_fp32.safetensors (cond, uncond).

Needs torch, diffusers, transformers, safetensors, numpy and pillow; the reference uses the release's own pins (see
tools/ovb/PYTHON_COMPARISON.md: diffusers 0.39.0, transformers 4.57.6, torch 2.11.0).

    python dump_ovb_reference.py --base E:/Models/hf/FLUX.2-klein-base-4B \\
        --transformer E:/Models/HartsyInference/Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot \\
        --image photo.jpg --task segment=prompts/segment.txt --task depth=prompts/depth.txt --task normal=prompts/normal.txt \\
        --out ovb_ref_4b --offload model --timed-runs 3
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.utils import load_image
from PIL import Image
from safetensors.numpy import load_file, save_file

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class GpuSampler:
    """Peak device memory in use as nvidia-smi reports it (whole card, every process), sampled every 0.2 s."""

    def __init__(self) -> None:
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                self.peak_mib = max(self.peak_mib, int(used.splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(0.2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().float().cpu().numpy())


def fed_image(pipe, path: str) -> tuple[Image.Image, int, int]:
    """The photo as the pipeline holds it before preprocess (area-capped at 1 MP) and the 16-floored size it generates at.
    The pipeline's own preprocess resizes and centre-crops it to that size, so it is passed uncropped, as the release does."""
    if not Path(path).is_file():
        raise SystemExit(f"--image must be a local file; {path!r} is not one")
    image = load_image(path)
    w, h = image.size
    if w * h > 1024 * 1024:
        image = pipe.image_processor._resize_to_target_area(image, 1024 * 1024)
        w, h = image.size
    multiple = pipe.vae_scale_factor * 2
    return image, (w // multiple) * multiple, (h // multiple) * multiple


def run_once(pipe, image: Image.Image, prompt: str, noise: torch.Tensor, args, capture: bool, injected: dict | None = None) -> dict:
    """One release-settings call. Returns stage times, peaks and, with capture, every tensor the C# side reads. With
    injected, the prompt embeddings and the reference tokens are the given ones instead of the encoders'."""
    record: dict = {"steps": [], "encode": [], "times": {}, "velocity": []}
    target_tokens = noise.shape[2] * noise.shape[3]
    original_encode = pipe.encode_prompt
    original_prepare = pipe.prepare_image_latents
    original_decode = pipe.vae.decode

    def encode_prompt(*a, **k):
        t0 = sync()
        embeds, ids = original_encode(*a, **k)
        record["times"].setdefault("text_encode_s", 0.0)
        record["times"]["text_encode_s"] += sync() - t0
        if capture:
            record["encode"].append(f32(embeds))
        return embeds, ids

    def prepare_image_latents(*a, **k):
        t0 = sync()
        latents, ids = original_prepare(*a, **k)
        record["times"]["vae_encode_s"] = sync() - t0
        if capture:
            record["ref_image"] = f32(k["images"][0])
            record["ref_tokens"] = f32(latents)
        if injected is not None:
            record["ref_tokens_computed"] = f32(latents)
            latents = torch.from_numpy(injected["ref_tokens"]).to(device=latents.device, dtype=latents.dtype)
            record["ref_tokens"] = f32(latents)
        record["denoise_start"] = sync()
        return latents, ids

    def decode(*a, **k):
        t0 = sync()
        out = original_decode(*a, **k)
        record["times"]["vae_decode_s"] = sync() - t0
        return out

    def on_step(_pipe, step, _t, kwargs):
        record["steps"].append(sync())
        if capture:
            record[f"latents_step_{step:02d}"] = f32(kwargs["latents"])
        return kwargs

    def on_forward(_module, _inputs, output):
        record["velocity"].append(f32(output[0][:, :target_tokens]))

    def on_encoder_input(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        record.setdefault("ids", []).append(np.asarray(ids.detach().cpu().numpy()[0], dtype=np.float32))

    text = {"prompt": prompt}
    if injected is not None:
        device, dtype = pipe._execution_device, pipe.transformer.dtype
        text = {"prompt": None,
                "prompt_embeds": torch.from_numpy(injected["cond"]).to(device=device, dtype=dtype),
                "negative_prompt_embeds": torch.from_numpy(injected["uncond"]).to(device=device, dtype=dtype)}
    pipe.encode_prompt, pipe.prepare_image_latents, pipe.vae.decode = encode_prompt, prepare_image_latents, decode
    hook = pipe.transformer.register_forward_hook(on_forward) if capture else None
    ids_hook = (pipe.text_encoder.register_forward_pre_hook(on_encoder_input, with_kwargs=True)
                if capture and pipe.text_encoder is not None else None)
    try:
        torch.cuda.reset_peak_memory_stats()
        with GpuSampler() as sampler:
            t0 = sync()
            result = pipe(
                **text, image=image, guidance_scale=args.guidance, num_inference_steps=args.steps,
                latents=noise, generator=torch.Generator(device="cpu").manual_seed(args.seed), output_type="pil",
                callback_on_step_end=on_step, callback_on_step_end_tensor_inputs=["latents"],
            )
            total = sync() - t0
    finally:
        del pipe.encode_prompt, pipe.prepare_image_latents, pipe.vae.decode
        if hook is not None:
            hook.remove()
        if ids_hook is not None:
            ids_hook.remove()
    steps = record["steps"]
    record["sigmas"] = pipe.scheduler.sigmas.float().cpu().numpy()
    record["times"].update({
        "total_s": total,
        "denoise_s": steps[-1] - record["denoise_start"],
        "first_step_s": steps[0] - record["denoise_start"],
        "steady_step_s": (steps[-1] - steps[0]) / (len(steps) - 1) if len(steps) > 1 else None,
        "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "nvidia_smi_peak_mib": sampler.peak_mib,
    })
    record["image"] = np.asarray(result.images[0], dtype=np.float32)
    return record


def posterior_sample_tokens(pipe, ref_image: np.ndarray, seed: int) -> np.ndarray:
    """The reference tokens with latent_dist.sample() where the pipeline takes .mode(): the encoder must match the mode."""
    with torch.no_grad():
        device = pipe._execution_device
        image = torch.from_numpy(ref_image).to(device=device, dtype=pipe.vae.dtype)
        latent = pipe.vae.encode(image).latent_dist.sample(torch.Generator(device=device).manual_seed(seed))
        latent = pipe._patchify_latents(latent)
        mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latent.device, latent.dtype)
        std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(latent.device, latent.dtype)
        return f32(pipe._pack_latents((latent - mean) / std))


def text_floor(args) -> None:
    """The prompt embeddings at full precision: the fp32 text encoder on the CPU (16 GB does not fit the card)."""
    pipe = Flux2KleinPipeline.from_pretrained(args.base, transformer=None, vae=None, torch_dtype=torch.float32, local_files_only=True)
    for spec in args.task:
        name, prompt_file = spec.split("=", 1)
        prompt = Path(prompt_file).read_text(encoding="utf-8").rstrip("\n")
        start = time.perf_counter()
        ids = []
        hook = pipe.text_encoder.register_forward_pre_hook(
            lambda _m, a, k: ids.append(np.asarray(k.get("input_ids", a[0] if a else None).numpy()[0], dtype=np.float32)),
            with_kwargs=True)
        with torch.no_grad():
            cond, _ = pipe.encode_prompt(prompt=prompt, device=torch.device("cpu"))
            uncond, _ = pipe.encode_prompt(prompt="", device=torch.device("cpu"))
        hook.remove()
        (Path(args.out) / name).mkdir(parents=True, exist_ok=True)
        save_file({"cond": f32(cond), "uncond": f32(uncond), "cond_ids": ids[0], "uncond_ids": ids[1]},
                  str(Path(args.out) / name / "text_fp32.safetensors"))
        print(f"{name}: text floor written in {time.perf_counter() - start:.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="FLUX.2 klein base repo or local snapshot (text encoder, VAE, scheduler)")
    parser.add_argument("--transformer", default=None, help="OVB transformer folder (config.json + shards)")
    parser.add_argument("--image", default=None)
    parser.add_argument("--task", action="append", required=True, help="name=prompt-file, repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument("--offload", choices=["none", "model", "group", "sequential"], default="model")
    parser.add_argument("--timed-runs", type=int, default=0, help="extra warm runs of the first task, timed, not saved")
    parser.add_argument("--inputs-from", default=None, help="a dump whose noise, embeddings and reference tokens to inject")
    parser.add_argument("--text-floor", action="store_true", help="only encode the prompts with the fp32 text encoder on the CPU")
    args = parser.parse_args()
    if args.text_floor:
        text_floor(args)
        return
    if not args.transformer or not args.image:
        parser.error("--transformer and --image are required except with --text-floor")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dtype = DTYPES[args.dtype]

    load_start = time.perf_counter()
    transformer = Flux2Transformer2DModel.from_pretrained(args.transformer, torch_dtype=dtype, local_files_only=True)
    # Injected embeddings need no text encoder, which halves the host memory an fp32 floor run needs.
    extra = {"text_encoder": None} if args.inputs_from else {}
    pipe = Flux2KleinPipeline.from_pretrained(args.base, transformer=transformer, torch_dtype=dtype, local_files_only=True, **extra)
    # The same four modes as the release's load_flux2_pipeline.
    if args.offload == "model":
        pipe.enable_model_cpu_offload()
    elif args.offload == "group":
        # The release's block-level group offload, for the transformer and text encoder only: diffusers 0.39 hooks a
        # group-offloaded VAE on forward(), which vae.encode() never calls, so the VAE (0.3 GB) sits on the card instead.
        from diffusers.hooks import apply_group_offloading

        for module in (pipe.transformer, pipe.text_encoder):
            if module is not None:
                apply_group_offloading(module, onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                       offload_type="block_level", num_blocks_per_group=1)
        pipe.vae.to("cuda")
    elif args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_s = sync() - load_start

    image, w, h = fed_image(pipe, args.image)
    noise = torch.randn((1, 128, h // 16, w // 16), generator=torch.Generator(device="cpu").manual_seed(args.seed), dtype=torch.float32)
    noise = noise.to(dtype).float()

    import diffusers
    import transformers

    versions = {"diffusers": diffusers.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
                "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)}
    tasks = []
    for spec in args.task:
        name, prompt_file = spec.split("=", 1)
        prompt = Path(prompt_file).read_text(encoding="utf-8").rstrip("\n")
        task_dir = out / name
        task_dir.mkdir(exist_ok=True)
        injected = load_file(str(Path(args.inputs_from) / name / "reference.safetensors")) if args.inputs_from else None
        task_noise = torch.from_numpy(injected["noise"]) if injected is not None else noise
        record = run_once(pipe, image, prompt, task_noise, args, capture=True, injected=injected)
        if injected is not None:
            record["encode"] = [injected["cond"], injected["uncond"]]
            record["ids"] = [injected["cond_ids"], injected["uncond_ids"]]
        velocities = record["velocity"]
        tensors = {
            "image_in": np.asarray(image.convert("RGB"), dtype=np.float32),
            "noise": task_noise.numpy(),
            "cond": record["encode"][0],
            "uncond": record["encode"][1],
            "cond_ids": record["ids"][0],
            "uncond_ids": record["ids"][1],
            "ref_image": record["ref_image"],
            "ref_tokens": record["ref_tokens"],
            "ref_tokens_sample": posterior_sample_tokens(pipe, record["ref_image"], args.seed),
            "final_latents": record[f"latents_step_{args.steps - 1:02d}"],
            "image": record["image"],
            "sigmas": record["sigmas"],
        }
        tensors.update({k: v for k, v in record.items() if k.startswith("latents_step_")})
        for i in range(args.steps):
            tensors[f"velocity_cond_{i:02d}"] = velocities[2 * i]
            tensors[f"velocity_uncond_{i:02d}"] = velocities[2 * i + 1]
        if "ref_tokens_computed" in record:
            tensors["ref_tokens_computed"] = record["ref_tokens_computed"]
        save_file(tensors, str(task_dir / "reference.safetensors"))
        Image.fromarray(record["image"].astype(np.uint8)).save(task_dir / "out.png")
        timed = []
        if not tasks:
            for _ in range(args.timed_runs):
                timed.append(run_once(pipe, image, prompt, task_noise, args, capture=False, injected=injected)["times"])
        (task_dir / "meta.json").write_text(json.dumps({
            **versions, "base": args.base, "transformer": args.transformer, "image": args.image, "dtype": args.dtype,
            "offload": args.offload, "steps": args.steps, "guidance": args.guidance, "seed": args.seed, "size": [w, h],
            "prompt": prompt, "inputs_from": args.inputs_from, "load_s": load_s, "capture_run": record["times"],
            "timed_runs": timed,
        }, indent=2))
        print(f"{name}: {record['times']}", flush=True)
        for i, t in enumerate(timed):
            print(f"  timed run {i + 1}: {t}", flush=True)
        tasks.append(name)
    (out / "index.json").write_text(json.dumps({"tasks": tasks}, indent=2))


if __name__ == "__main__":
    main()
