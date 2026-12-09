"""Ovis-Image prompt token fixture for the C# tests (OvisImageTextConditioningTests).

Renders each prompt the way diffusers' `OvisImagePipeline._get_messages` does (the Ovis tokenizer's own
`chat_template.jinja`, one user message `system_prompt + prompt`, `add_generation_prompt=True`, `enable_thinking=False`),
tokenizes it with the Hugging Face `tokenizers` library from the model's own `tokenizer.json`
(`tokenizer(..., add_special_tokens=False, truncation=True, max_length=256 + 28)`) and writes the ids and the unpadded length.

    python -I tests/python-reference/dump_ovis_image_tokens.py --tokenizer-dir <ATH-MaaS/Ovis-Image-7B/tokenizer> --out tests/HartsyInference.Diffusion.Tests/Fixtures/ovis_image_tokens.json

Needs `tokenizers` and `jinja2`; no model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

SYSTEM_PROMPT = "Describe the image by detailing the color, quantity, text, shape, size, texture, spatial relationships of the objects and background: "
USER_PROMPT_BEGIN_ID = 28
MAX_SEQUENCE_LENGTH = 256

PROMPTS = [
    "",
    "A red apple on a table",
    'A neon sign that reads "OPEN 24 HOURS" above a rainy street, 4k detail.',
    "  leading spaces and\nnewlines\n\nkept",
    "一个写着“欢迎光临”的木质招牌，背景是雨夜的街道",
    "A creative 3D artistic render where the text \"OVIS-IMAGE\" is written in a bold, expressive handwritten brush style using thick, wet oil paint. The paint is a mix of vibrant rainbow colors (red, blue, yellow) swirling together like toothpaste or impasto art. You can see the ridges of the brush bristles and the glossy, wet texture of the paint. The background is a clean artist's canvas. Dynamic lighting creates soft shadows behind the floating paint strokes. Colorful, expressive, tactile texture, 4k detail.",
    "word " * 400,
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    template_text = (args.tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8")
    template = jinja2.Environment(loader=jinja2.BaseLoader()).from_string(template_text)

    def raise_exception(message):
        raise ValueError(message)

    template.globals["raise_exception"] = raise_exception
    spec = json.loads((args.tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    merges = spec["model"]["merges"]
    if merges and isinstance(merges[0], list):  # tokenizers < 0.20 reads "a b" strings, newer files store [a, b] pairs
        spec["model"]["merges"] = [" ".join(pair) for pair in merges]
    tokenizer = Tokenizer.from_str(json.dumps(spec))
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH + USER_PROMPT_BEGIN_ID)
    # upstream drops the first 28 ids (user_prompt_begin_id): the turn opener plus the system sentence up to "background", so the
    # first kept row is the ":" token, not the prompt's first word. Count them from the rendered text rather than trusting the constant.
    head = template.render(messages=[{"role": "user", "content": SYSTEM_PROMPT}], add_generation_prompt=True, enable_thinking=False).split(":")[0]
    head_ids = tokenizer.encode(head, add_special_tokens=False).ids

    cases = []
    for prompt in PROMPTS:
        text = template.render(messages=[{"role": "user", "content": SYSTEM_PROMPT + prompt}], add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        cases.append({"prompt": prompt, "rendered": text, "ids": ids})

    # padding_side matters: Qwen3 takes rotary positions from the sequence index, so left padding would shift every real token.
    tokenizer_config = json.loads((args.tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    args.out.write_text(json.dumps({
        "padding_side_in_tokenizer_config": tokenizer_config.get("padding_side"),
        "truncation_side_in_tokenizer_config": tokenizer_config.get("truncation_side"),
        "tokenizer_json_sha256": hashlib.sha256((args.tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest(),
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_begin_id": USER_PROMPT_BEGIN_ID,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "tokens_before_the_colon": len(head_ids),
        "cases": cases,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("tokens before the colon:", len(head_ids), [len(c["ids"]) for c in cases])


if __name__ == "__main__":
    main()
