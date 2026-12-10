"""RMBG 3.0 reference for everything that runs before and after the transformer, on the CPU: no weights of the 8B model needed.

Runs diffusers' own `BriaFibo2ImageProcessor` and scheduler at the pinned commit (huggingface/diffusers @ 98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c)
and a Qwen3-VL processor, on saved inputs, and writes what the engine must reproduce:

  sizes        the trained size for each source size (`get_image_size`), mu, image_seq_len and the 4-step sigma list (float32 bits)
  edit prompt  the string `_get_edit_prompt` builds, the chat-templated text, and the token ids with the vision pads expanded
  images       per case: the cover-crop (sha256 of the RGB bytes and a 16x16 block-mean grid), the 768 px vision copy size, the processor's
               image_grid_thw, the processor-resized vision pixels (sha256 and block means)
  matte        luma + LANCZOS on a saved picture, as the model card post-processes

Inputs are synthetic (an integer formula, `synth`, which the C# test repeats) so the fixture is reproducible without photos; `--images` adds
real photos, for the resource-gated pixel test. Run in the reference container (never the Windows venv):

    docker build -f tools/rmbg3-parity/Dockerfile.ref -t hartsy-ref:rmbg3 tools/rmbg3-parity
    MSYS_NO_PATHCONV=1 docker run --rm -v "<worktree>:/wt" -v "<scratch>:/out" hartsy-ref:rmbg3 \
        python -I /wt/tools/rmbg3-parity/prep_reference.py --out /out --fixture /wt/tests/HartsyInference.Engine.Tests/Fixtures/rmbg3_prep_diffusers.json

The scheduler config is read from the public mirror ml-resources/Fibo-2.0-edit-turbo @ fce030b05e455ac1bd800cf67d78c177e846ae10 (the original is gated); the
Qwen3-VL processor is the one of the ungated Qwen/Qwen3-VL-4B-Instruct with its image size limits replaced by the mirror's processor_config.json
(shortest_edge 3136, longest_edge 1605632). Neither was read from the gated original: re-run with `--processor <dir of briaai/Fibo-2.0-edit-turbo/processor>`
once the gate is accepted, and the fixture's `processor.source` says which one produced it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import PIL.Image
import torch

PINNED_COMMIT = "98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c"
INSTRUCTION = ("Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. "
               "Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.")
SCHEDULER_CONFIG = {  # ml-resources/Fibo-2.0-edit-turbo @ fce030b scheduler/scheduler_config.json
    "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 4096, "max_shift": 1.15,
    "num_train_timesteps": 1000, "shift": 3.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
    "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False}
FIBO_IMAGE_SIZE = {"longest_edge": 1605632, "shortest_edge": 3136}  # processor_config.json of the same mirror
SOURCE_SIZES = [(1024, 1024), (640, 480), (480, 640), (640, 427), (427, 640), (500, 333), (1920, 1080), (1000, 3000), (3000, 1000),
                (777, 555), (300, 300), (2048, 1536)]
GRID = 16


def synth(width: int, height: int) -> np.ndarray:
    """The deterministic test picture the C# test regenerates: every sample from integer arithmetic only."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    channels = [(x * 7 + y * 13 + c * 61 + ((x * y) % 97) * 2) % 256 for c in range(3)]
    return np.stack(channels, axis=-1).astype(np.uint8)


def sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def blocks(rgb: np.ndarray) -> list[int]:
    """A 16 x 16 grid of block means per channel (uint8 HWC), flattened: the diagnosis when a hash differs."""
    h, w, _ = rgb.shape
    ys, xs = np.linspace(0, h, GRID + 1).astype(int), np.linspace(0, w, GRID + 1).astype(int)
    return [int(round(rgb[ys[i]:ys[i + 1], xs[j]:xs[j + 1], c].mean())) for i in range(GRID) for j in range(GRID) for c in range(3)]


def bits(values) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in values]


def vision_pixels(pixel_values: torch.Tensor, grid_thw: torch.Tensor, patch: int, merge: int, temporal: int) -> np.ndarray:
    """The processor's flattened patches back to an HWC uint8 picture (undoes normalisation with mean = std = 0.5 and the patch layout)."""
    t, gh, gw = [int(v) for v in grid_thw[0]]
    x = pixel_values.reshape(t, gh // merge, gw // merge, merge, merge, 3, temporal, patch, patch)
    x = x.permute(0, 6, 5, 1, 3, 7, 2, 4, 8)  # t, temporal, C, gh/m, m, patch, gw/m, m, patch
    x = x.reshape(t * temporal, 3, gh * patch, gw * patch)[0]
    rgb = (x.float() * 0.5 + 0.5) * 255.0
    return rgb.round().clamp(0, 255).byte().permute(1, 2, 0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="folder for the arrays (not committed)")
    parser.add_argument("--fixture", type=Path, help="the small JSON the C# tests read")
    parser.add_argument("--images", nargs="*", type=Path, default=[], help="real photos for the gated pixel test")
    parser.add_argument("--processor", default="Qwen/Qwen3-VL-4B-Instruct", help="a processor repo or folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import diffusers, transformers
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.bria_fibo2.image_processor import BriaFibo2ImageProcessor
    from diffusers.pipelines.bria_fibo2.pipeline_bria_fibo2 import PROMPT_TEMPLATE, BriaFibo2Pipeline, calculate_shift
    from transformers import AutoProcessor

    kwargs = {"size": FIBO_IMAGE_SIZE} if args.processor.startswith("Qwen/") else {}
    processor = AutoProcessor.from_pretrained(args.processor, **kwargs)
    image_processor = processor.image_processor
    processor_info = {"source": args.processor, "size_override": kwargs.get("size"), "image_processor_class": type(image_processor).__name__,
                      "patch_size": image_processor.patch_size, "merge_size": image_processor.merge_size,
                      "temporal_patch_size": image_processor.temporal_patch_size, "size": dict(image_processor.size)}
    dproc = BriaFibo2ImageProcessor(vae_scale_factor=16)
    area = 128 * 8 * 128 * 8
    prompt = json.dumps({"edit_instruction": INSTRUCTION})
    edit_prompt = BriaFibo2Pipeline._get_edit_prompt(prompt, 1)
    templated = PROMPT_TEMPLATE.format(edit_prompt)

    cases = []
    sources: list[tuple[str, PIL.Image.Image]] = [(f"synth_{w}x{h}", PIL.Image.fromarray(synth(w, h))) for w, h in SOURCE_SIZES]
    sources += [(p.stem, PIL.Image.open(p).convert("RGB")) for p in args.images]
    for name, source in sources:
        width, height = dproc.get_image_size(source.width / source.height, area=area)
        vae_images, vision_images = dproc.preprocess([source], height=height, width=width, area=area, text_encoder_image_size=768)
        crop = np.asarray(dproc._resize_and_crop(source, width, height))
        # The VAE tensor must be that crop scaled to [-1, 1]: the cover-crop the engine reproduces is the one the pipeline encodes.
        expected = torch.from_numpy(crop).permute(2, 0, 1).float().div(127.5).sub(1.0)[None]
        crop_tensor_gap = float((vae_images[0].float() - expected).abs().max())
        thumb = vision_images[0]
        inputs = processor(text=[templated], images=[thumb], return_tensors="pt", padding="longest")
        grid = inputs["image_grid_thw"]
        vision = vision_pixels(inputs["pixel_values"], grid, processor_info["patch_size"], processor_info["merge_size"],
                               processor_info["temporal_patch_size"])
        ids = inputs["input_ids"][0].tolist()
        tokens = (height // 16) * (width // 16)
        scheduler = FlowMatchEulerDiscreteScheduler(**SCHEDULER_CONFIG)
        mu = calculate_shift(tokens, SCHEDULER_CONFIG["base_image_seq_len"], SCHEDULER_CONFIG["max_image_seq_len"],
                             SCHEDULER_CONFIG["base_shift"], SCHEDULER_CONFIG["max_shift"])
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / 4, 4), mu=mu, device="cpu")
        np.save(args.out / f"{name}.crop.npy", crop)
        np.save(args.out / f"{name}.vision.npy", vision)
        cases.append({
            "name": name, "source": [source.width, source.height], "trained": [width, height], "image_seq_len": tokens, "mu": mu,
            "sigmaBits": bits(scheduler.sigmas), "timestepBits": bits(scheduler.timesteps),
            "crop": {"sha256": sha(crop), "blocks": blocks(crop), "vaeTensorGap": crop_tensor_gap},
            "thumbnail": list(thumb.size), "gridThw": [int(v) for v in grid[0]],
            "vision": {"size": [vision.shape[1], vision.shape[0]], "sha256": sha(vision), "blocks": blocks(vision)},
            "inputIdsSha256": hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest(), "inputIdsLength": len(ids),
        })
        print(f"{name}: trained {width}x{height}, thumb {thumb.size}, grid {tuple(grid[0].tolist())}, ids {len(ids)}, crop-vs-tensor gap {crop_tensor_gap:.2e}", flush=True)

    # Matte post-processing on a saved picture: PIL convert("L") then LANCZOS to the source size, as the model card does.
    picture = PIL.Image.fromarray(synth(1024, 704))
    matte = picture.convert("L").resize((640, 427), PIL.Image.LANCZOS)
    matte_case = {"picture": [1024, 704], "source": [640, 427], "greySha256": sha(np.asarray(picture.convert("L"))),
                  "matteSha256": sha(np.asarray(matte)), "matteBlocks": [int(v) for v in np.asarray(matte)[
                      np.linspace(0, 426, GRID).astype(int)][:, np.linspace(0, 639, GRID).astype(int)].ravel()]}
    fixture = {"commit": PINNED_COMMIT, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
               "torch": torch.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
               "schedulerConfig": SCHEDULER_CONFIG, "processor": processor_info, "instruction": INSTRUCTION,
               "editPrompt": edit_prompt, "templated": templated, "synth": "x*7 + y*13 + c*61 + ((x*y) % 97)*2, mod 256, HWC uint8",
               "cases": cases, "matte": matte_case}
    text = json.dumps(fixture, indent=1)
    (args.out / "rmbg3_prep_diffusers.json").write_text(text, encoding="utf-8")
    if args.fixture:
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        args.fixture.write_text(text, encoding="utf-8")
    print(f"wrote {len(cases)} cases")


if __name__ == "__main__":
    sys.exit(main())
