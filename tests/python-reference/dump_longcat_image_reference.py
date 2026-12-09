"""Real-weight LongCat-Image reference: text-encoder rows, one transformer velocity and a short sampled run.

The tiny fixture (dump_longcat_image_tiny.py) checks the DiT, the position ids, the CFG renorm and the sigma schedule against
diffusers' Flux blocks. This script covers what that cannot: the Qwen2.5-VL prompt path (per-character quoted text, 512-token
padding, mid-sequence padding rows, the post-norm last hidden state) and the released weights, through diffusers' own
`LongCatImagePipeline` (diffusers main, `pip install git+https://github.com/huggingface/diffusers transformers accelerate`).

It needs the original `meituan-longcat/LongCat-Image` repo (about 29 GB: the 12.5 GB bf16 transformer and the 16.6 GB Qwen2.5-VL) and
either a 24 GB GPU (model CPU offload) or about 40 GB of RAM. Run on the GPU box:

    python -I tests/python-reference/dump_longcat_image_reference.py --repo meituan-longcat/LongCat-Image --out <folder>

`<folder>/reference.safetensors` holds, in float32:
  input_ids        [1, L]      the template ids diffusers feeds the encoder (prefix, 512 prompt rows with pads, suffix)
  attention_mask   [1, L]
  prompt_embeds    [1, 512, 3584]   cond rows after the prefix/suffix cut
  negative_embeds  [1, 512, 3584]   the empty negative prompt
  latents          [1, 1024, 64]    packed noise for 512x512 (seed 0)
  velocity         [1, 1024, 64]    transformer(latents, sigma 0.6, prompt_embeds)
  final_latents    [1, 1024, 64]    the sampled latents after STEPS steps with CFG and renorm
and `meta.json` records the versions, the prompt and the settings. Everything is deterministic given the seed except the GPU's own
bf16 rounding, so compare with the bf16 error of the engine's fp8 encoder in mind (see the job text for the bounds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

import diffusers
import transformers

PROMPT = 'A red fox sitting in the snow holding a wooden sign that says "HELLO"'
NEGATIVE = ""
SIZE, STEPS, GUIDANCE, SEED, SIGMA = 512, 4, 4.0, 0, 0.6


def template_ids(pipe, prompt: str):
    """The ids and mask pipeline_longcat_image.py `_encode_prompt` builds, reproduced from its pieces."""
    from diffusers.pipelines.longcat_image.pipeline_longcat_image import split_quotation

    tokens = []
    for part, quoted in split_quotation(prompt):
        if quoted:
            for ch in part:
                tokens.extend(pipe.tokenizer(ch, add_special_tokens=False)["input_ids"])
        else:
            tokens.extend(pipe.tokenizer(part, add_special_tokens=False)["input_ids"])
    tokens = tokens[: pipe.tokenizer_max_length]
    padded = pipe.tokenizer.pad({"input_ids": [tokens]}, max_length=pipe.tokenizer_max_length, padding="max_length",
                                return_attention_mask=True, return_tensors="pt")
    prefix = pipe.tokenizer(pipe.prompt_template_encode_prefix, add_special_tokens=False)["input_ids"]
    suffix = pipe.tokenizer(pipe.prompt_template_encode_suffix, add_special_tokens=False)["input_ids"]
    ids = torch.cat([torch.tensor([prefix]), padded.input_ids, torch.tensor([suffix])], dim=-1)
    mask = torch.cat([torch.ones(1, len(prefix), dtype=padded.attention_mask.dtype), padded.attention_mask,
                      torch.ones(1, len(suffix), dtype=padded.attention_mask.dtype)], dim=-1)
    return ids, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="meituan-longcat/LongCat-Image")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import LongCatImagePipeline

    pipe = LongCatImagePipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()

    ids, mask = template_ids(pipe, PROMPT)
    with torch.no_grad():
        prompt_embeds, text_ids = pipe.encode_prompt(prompt=PROMPT)
        negative_embeds, negative_ids = pipe.encode_prompt(prompt=NEGATIVE)

        generator = torch.Generator("cpu").manual_seed(SEED)
        latents, image_ids = pipe.prepare_latents(1, 16, SIZE, SIZE, torch.float32, "cpu", generator, None)
        timestep = torch.tensor([SIGMA])
        velocity = pipe.transformer(hidden_states=latents.to(pipe.transformer.dtype).to(pipe.transformer.device),
                                    timestep=timestep.to(pipe.transformer.device).to(pipe.transformer.dtype),
                                    encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=image_ids,
                                    return_dict=False)[0]

    final = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=SIZE, width=SIZE, num_inference_steps=STEPS,
                 guidance_scale=GUIDANCE, enable_prompt_rewrite=False, output_type="latent",
                 generator=torch.Generator("cpu").manual_seed(SEED)).images

    def f32(t):
        return t.detach().float().cpu().contiguous()

    save_file({"input_ids": ids.float(), "attention_mask": mask.float(), "prompt_embeds": f32(prompt_embeds),
               "negative_embeds": f32(negative_embeds), "latents": f32(latents), "velocity": f32(velocity),
               "final_latents": f32(final)}, str(args.out / "reference.safetensors"))
    (args.out / "meta.json").write_text(json.dumps({
        "torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
        "repo": args.repo, "prompt": PROMPT, "negative": NEGATIVE, "size": SIZE, "steps": STEPS, "guidance": GUIDANCE,
        "seed": SEED, "sigma": SIGMA, "prompt_rewrite": False,
    }, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
