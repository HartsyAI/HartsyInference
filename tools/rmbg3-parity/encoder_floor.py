"""The diffusers text-bundle (prompt_embeds) of one photo in float32 on the CPU: the precision floor for the encoder stage.

The GPU reference (`dump_reference.py`) encodes in bf16. Comparing the engine's text bundles with that alone cannot say whether a difference is the engine's or
bf16's, so this encodes the same prompt and the same photo with the same Qwen3-VL weights in float32 (a 4.4B-parameter model: about 18 GB of RAM) and writes
`prompt_embeds_f32.npy` in the reference's layout [1, 6, tokens, 7680]. `compare_stages.py` style numbers are then printed for: float32 against the bf16 reference
(bf16's own error), and, with --engine, the engine's `text_bundles.npy` against the float32 one.

    python -I encoder_floor.py --image <photo> --encoder-file <qwen3vl_4b_bf16.safetensors> --reference <x.reference.safetensors> [--engine <stage dump folder>] --out <folder>

Runs in the CPU container (`hartsy-ref:rmbg3`); needs the processor files of Qwen/Qwen3-VL-4B-Instruct (HF_HOME). No GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

INSTRUCTION = ("Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. "
               "Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.")
FIBO_IMAGE_SIZE = {"longest_edge": 1605632, "shortest_edge": 3136}


def stats(a: np.ndarray, b: np.ndarray) -> str:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    diff = a64 - b64
    cosine = float(a64 @ b64 / (np.linalg.norm(a64) * np.linalg.norm(b64)))
    return f"rel_rms={np.sqrt((diff ** 2).mean()) / np.sqrt((b64 ** 2).mean()):.3e} max_abs={np.abs(diff).max():.3e} cosine={cosine:.8f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--encoder-file", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--encoder-config-repo", default="Qwen/Qwen3-VL-4B-Instruct")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import BriaFibo2Pipeline
    from diffusers.pipelines.bria_fibo2.image_processor import BriaFibo2ImageProcessor
    from safetensors import safe_open
    from safetensors.numpy import load_file
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    source = Image.open(args.image).convert("RGB")
    dproc = BriaFibo2ImageProcessor(vae_scale_factor=16)
    area = 1024 * 1024
    width, height = dproc.get_image_size(source.width / source.height, area=area)
    _, encoder_images = dproc.preprocess([source], height=height, width=width, area=area, text_encoder_image_size=768)

    processor = AutoProcessor.from_pretrained(args.encoder_config_repo, size=FIBO_IMAGE_SIZE)
    config = AutoConfig.from_pretrained(args.encoder_config_repo)
    encoder = Qwen3VLForConditionalGeneration._from_config(config, dtype=torch.float32).eval()
    params = dict(encoder.named_parameters())
    with safe_open(str(args.encoder_file), framework="pt") as handle:
        for name in handle.keys():
            if name in params:
                with torch.no_grad():
                    params[name].copy_(handle.get_tensor(name))  # bf16 -> float32, exact
    encoder.tie_weights()
    prompt = json.dumps({"edit_instruction": INSTRUCTION})
    with torch.no_grad():
        embeds, mask = BriaFibo2Pipeline._get_qwen_prompt_embeds(encoder, processor, prompt, encoder_images, None, torch.device("cpu"))
    embeds = embeds.float().numpy()
    np.save(args.out / "prompt_embeds_f32.npy", embeds)
    print("float32 prompt_embeds", embeds.shape, "mask all true:", bool(mask.all()))

    reference = load_file(str(args.reference))["prompt_embeds"]
    print("float32 vs the GPU reference (bf16):", stats(embeds, reference))
    if args.engine:
        engine = np.load(args.engine / "text_bundles.npy")
        engine = engine.reshape(1, engine.shape[1], 6, -1).transpose(0, 2, 1, 3)
        print("engine vs float32 reference:        ", stats(engine, embeds))
        print("engine vs bf16 GPU reference:       ", stats(engine, reference))


if __name__ == "__main__":
    sys.exit(main())
