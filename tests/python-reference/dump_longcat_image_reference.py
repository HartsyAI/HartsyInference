"""Real-weight LongCat-Image reference: text-encoder rows, one transformer velocity and a short sampled run.

The tiny fixture (dump_longcat_image_tiny.py) checks the DiT, the position ids, the CFG renorm and the sigma schedule against
diffusers' Flux blocks. This script covers what that cannot: the Qwen2.5-VL prompt path (per-character quoted text, 512-token
padding, mid-sequence padding rows, the post-norm last hidden state) and the released weights, through diffusers' own
`LongCatImagePipeline`.

Pinned versions: the numbers in the docs come from diffusers 0.39.0 with transformers 4.57.1 and torch 2.6.0
(`pip install "transformers==4.57.1" "huggingface_hub<1.0" diffusers accelerate sentencepiece`). transformers 5.x is a different
convention for the padding rows (padding tokens get sequential rotary positions where 4.57 puts them at position 1), so its rows
are not comparable with the engine's; do not use it for this comparison.

It needs the original `meituan-longcat/LongCat-Image` repo (about 29 GB: the 12.5 GB bf16 transformer and the 16.6 GB Qwen2.5-VL), torch, the pinned transformers and diffusers above and accelerate (a venv with --system-site-packages is enough), and
either about 40 GB of free RAM (--device cpu, the default) or a 24 GB GPU (--device cuda, model CPU offload):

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
    return ids, mask, len(prefix), len(suffix)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="meituan-longcat/LongCat-Image")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cpu needs about 40 GB of RAM; cuda offloads and needs a 24 GB card")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--te-only", action="store_true",
                        help="only the Qwen2.5-VL prompt path (ids, prompt rows, negative rows): loads the encoder alone, spread over the GPU, "
                             "host RAM and --offload-dir, so a 12 GB card and 8 GB of free RAM are enough")
    parser.add_argument("--max-gpu-gib", type=float, default=9.0)
    parser.add_argument("--max-cpu-gib", type=float, default=5.0)
    parser.add_argument("--offload-dir", type=Path, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import LongCatImagePipeline

    if args.te_only:
        from transformers import Qwen2_5_VLForConditionalGeneration

        text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(Path(args.repo) / "text_encoder"), torch_dtype=torch.bfloat16, device_map="auto",
            max_memory={0: f"{args.max_gpu_gib}GiB", "cpu": f"{args.max_cpu_gib}GiB"},
            offload_folder=str(args.offload_dir or args.out / "offload"),
            **({"use_kernels": False} if int(transformers.__version__.split(".")[0]) >= 5 else {}))
        pipe = LongCatImagePipeline.from_pretrained(args.repo, text_encoder=text_encoder, transformer=None, vae=None,
                                                    torch_dtype=torch.bfloat16)
    else:
        pipe = LongCatImagePipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)
        if args.device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cpu")

    ids, mask, prefix_len, suffix_len = template_ids(pipe, PROMPT)
    tensors = {"input_ids": ids.float(), "attention_mask": mask.float()}
    with torch.no_grad():
        prompt_embeds, text_ids = pipe.encode_prompt(prompt=PROMPT)
        negative_embeds, negative_ids = pipe.encode_prompt(prompt=NEGATIVE)
        tensors["prompt_embeds"] = prompt_embeds
        tensors["negative_embeds"] = negative_embeds

        if not args.te_only:
            generator = torch.Generator("cpu").manual_seed(SEED)
            latents, image_ids = pipe.prepare_latents(1, 16, SIZE, SIZE, torch.float32, "cpu", generator, None)
            timestep = torch.tensor([SIGMA])
            velocity = pipe.transformer(hidden_states=latents.to(pipe.transformer.dtype).to(pipe.transformer.device),
                                        timestep=timestep.to(pipe.transformer.device).to(pipe.transformer.dtype),
                                        encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=image_ids,
                                        return_dict=False)[0]
            tensors["latents"] = latents
            tensors["velocity"] = velocity

    if not args.te_only:
        tensors["final_latents"] = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=SIZE, width=SIZE,
                                        num_inference_steps=args.steps, guidance_scale=GUIDANCE, enable_prompt_rewrite=False,
                                        output_type="latent", generator=torch.Generator("cpu").manual_seed(SEED)).images

    save_file({name: t.detach().float().cpu().contiguous() for name, t in tensors.items()}, str(args.out / "reference.safetensors"))
    (args.out / "meta.json").write_text(json.dumps({
        "torch": torch.__version__, "diffusers": diffusers.__version__, "transformers": transformers.__version__,
        "repo": args.repo, "prompt": PROMPT, "negative": NEGATIVE, "size": SIZE, "steps": args.steps, "device": args.device,
        "te_only": args.te_only, "guidance": GUIDANCE, "seed": SEED, "sigma": SIGMA, "prompt_rewrite": False,
        "prefix_len": prefix_len, "suffix_len": suffix_len,
    }, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
