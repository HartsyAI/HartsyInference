"""Reference prompts and sampling runs for PixVid's text-to-video pipeline (PixVidPromptTests, PixVidSamplingParityTests).

Runs the unchanged upstream code (Roblox/PixVid, commit 478cfe80, Apache-2.0) on the CPU; see dump_pixvid.py for the image and the mounts.

    ... dump_sampling.py tokens --tokenizer /tokenizer --out /tests/HartsyInference.Diffusion.Tests/Fixtures/PixVid
    ... dump_sampling.py tiny --out /tests/HartsyInference.Diffusion.Tests/Fixtures/PixVid
    ... dump_sampling.py real --weights /weights/t2v-1p3b-480p --embeds /out/embeds.safetensors --out /out

`tokens` needs the tokenizer files of Wan-AI/Wan2.1-T2V-14B (google/umt5-xxl) and records the token ids of prompts that exercise the cleaning.
`tiny` samples the two-layer model of dump_pixvid.py in F32, with guidance and the gamut clamp, and records the sample after every step.
`real` samples the released 1.3B model on a small clip over the whole released schedule, in F32 and in upstream's own BF16, from one saved noise
and one pair of saved embeddings. BF16 takes minutes a step on a CPU without BF16 instructions, so both runs take a card with --device cuda
(F32 without TF32; PIXVID_UPSTREAM names the checkout outside the image).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_pixvid import RELEASED, TINY, encode_context, load_released, set_dtype

from pixvid._arch.wan2p1_pixel.model import model_3d_pixel_wan2p1
from pixvid._pipeline.wan2p1_pixel.sampler import sample, sigma_schedule

PROMPTS = {
    "plain": "A red fox runs through fresh snow at sunrise, cinematic lighting.",
    "empty": "",
    "whitespace": "  a cat\t\tsits \n\n on  a   mat \u3000 \u00a0 ",
    "curly_quotes": "\u201cHello,\u201d she said \u2014 it\u2019s a dog\u2019s life\u2026",
    "html": "salt &amp; pepper &lt;3 caf&eacute; &amp;amp; tea",
    "ligatures": "\ufb01ne \ufb02our, o\ufb03ce, \u0133s",
    "full_width": "\uff21\uff22\uff23\uff11\uff12\uff13\uff01\uff1f \uff08\u6d4b\u8bd5\uff09",
    "chinese": "\u4e00\u53ea\u718a\u732b\u5728\u7af9\u6797\u91cc\u5403\u7af9\u5b50\uff0c\u9633\u5149\u660e\u5a9a\u3002",
    "japanese": "\u6771\u4eac\u306e\u591c\u666f\u3001\u96e8\u306b\u6fe1\u308c\u305f\u8857",
    "accents_decomposed": "cafe\u0301 nai\u0308ve",
    "emoji": "a \U0001f436 dog and a \U0001f680 rocket",
    "line_breaks": "first line\r\nsecond line\rthird\u2028fourth",
    "controls": "bell\x07 and zero\x00 width\ufeff mark",
    "c1_controls": "smart \x93quote\x94",
    "parentheses": "a man (in a red coat) and [a dog]",
    "long": "A detailed street scene with many people, cars and shops, " * 60,
}


def tokens(tokenizer: Path, out: Path) -> None:
    from pixvid._arch.umt5.tokenizer import clean_text, umt5_tokenizer
    from pixvid._pipeline.wan2p1_pixel.pipeline import NEGATIVE_PROMPT

    tokenize = umt5_tokenizer(str(tokenizer), RELEASED.text_len)
    rows = []
    for name, text in {**PROMPTS, "negative": NEGATIVE_PROMPT}.items():
        ids, mask = tokenize([text])
        count = int(mask.sum())
        assert ids.shape == (1, RELEASED.text_len) and not ids[0, count:].any()
        rows.append({"name": name, "text": text, "cleaned": clean_text(text), "ids": ids[0, :count].tolist()})
        print(name, count)
    (out / "tokens.json").write_text(json.dumps({"length": RELEASED.text_len, "prompts": rows}, indent=1) + "\n", encoding="utf-8")


def recorded(model, store, prefix, *args):
    """Upstream's sample(), with the sample before every step recorded from the model's own input."""
    seen, calls = {}, [0]

    def before(module, inputs):
        step = calls[0] // 2  # the conditional and the unconditional forward of a step
        if calls[0] % 2 == 0:
            seen[step] = inputs[0].clone()
        calls[0] += 1

    handle = model.register_forward_pre_hook(before)
    try:
        final = sample(model, *args)
    finally:
        handle.remove()
    for step, x in seen.items():
        store[f"{prefix}step.{step}"] = x
    store[f"{prefix}final"] = final
    rgb = model.lift.denormalize(final, torch.float32).clamp(0.0, 1.0)
    store[f"{prefix}rgb"] = rgb.mul(255.0).round()
    return {step: str(x.dtype) for step, x in seen.items()}


def tiny(out: Path) -> None:
    model = model_3d_pixel_wan2p1(TINY).to(torch.float32)
    model.load_state_dict(load_file(str(out / "weights.safetensors")), strict=True)
    model.eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(20261217)
    noise = torch.randn(1, TINY.num_frames, 3, TINY.height, TINY.width, generator=rng)
    text = torch.randn(2, TINY.text_len, TINY.dim_text, generator=rng)
    text[0, 5:] = 0
    text[1, 3:] = 0
    store = {"noise": noise, "text": text}
    with torch.no_grad():
        context, negative = model.encode_context(text[:1]), model.encode_context(text[1:])
        # The released shift never takes sigma under the 0.05 floor; without a shift the last of 24 steps does.
        for name, steps, shift in (("released", 12, RELEASED.shift), ("floor", 24, 1.0)):
            timesteps, sigmas = sigma_schedule(steps, shift)
            store[f"{name}.timesteps"], store[f"{name}.sigmas"] = torch.tensor(timesteps), sigmas
            recorded(model, store, f"{name}.", noise, context, negative, timesteps, sigmas, 4.0)
    # (111 steps, shift 11) and (185, 22) hold a timestep that a float32 sigma would cut one lower.
    for steps, shift in ((50, 15.0), (50, 11.0), (50, 22.0), (111, 11.0), (185, 22.0)):
        timesteps, sigmas = sigma_schedule(steps, shift)
        name = f"schedule.{steps}.{shift:g}"
        store[f"{name}.timesteps"], store[f"{name}.sigmas"] = torch.tensor(timesteps), sigmas
    save_file({k: v.detach().float().clone().contiguous() for k, v in store.items()}, str(out / "sampling.safetensors"))


def real(weights: Path, embeds: Path, out: Path, steps: int, device: str) -> None:
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model, stored = load_released(weights)
    model.to(device)
    saved = load_file(str(embeds))
    prompt, negative = (saved[name].float().reshape(1, RELEASED.text_len, RELEASED.dim_text) for name in ("prompt", "negative"))
    noise = torch.randn(1, 5, 3, 96, 160, generator=torch.Generator().manual_seed(20261217))
    timesteps, sigmas = sigma_schedule(steps, RELEASED.shift)
    store = {"noise": noise, "prompt": prompt, "negative": negative, "timesteps": torch.tensor(timesteps), "sigmas": sigmas}
    with torch.no_grad():
        for dtype, prefix in ((torch.float32, "f32."), (torch.bfloat16, "bf16.")):
            hooks = set_dtype(model, stored, dtype)
            contexts = [encode_context(model, stored, text.to(device), dtype) for text in (prompt, negative)]
            began = time.time()
            dtypes = recorded(model, store, prefix, noise.to(device, dtype), *contexts, timesteps, sigmas, 4.0,
                              lambda i: print(prefix, i, f"{time.time() - began:.0f} s", flush=True))
            print(prefix, "sample dtype by step:", sorted(set(dtypes.values())), "step 0", dtypes[0], "step 1", dtypes.get(1))
            for hook in hooks:
                hook.remove()
    for name in [f"step.{i}" for i in range(1, steps)] + ["final", "rgb"]:
        a, b = store[f"bf16.{name}"].float(), store[f"f32.{name}"].float()
        print(f"upstream BF16 against its F32, {name}: relative RMS {float((a - b).norm() / b.norm()):.3e}")
    save_file({k: v.detach().float().cpu().clone().contiguous() for k, v in store.items()}, str(out / "pixvid_1p3b_sampling.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tokens", "tiny", "real"))
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--embeds", type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "tokens":
        tokens(args.tokenizer, args.out)
    elif args.mode == "tiny":
        tiny(args.out)
    else:
        real(args.weights, args.embeds, args.out, args.steps, args.device)


if __name__ == "__main__":
    main()
