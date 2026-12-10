"""Qwen token ids of MovieRoll's text side: the ids and crop point MovieRoll's own `TextEncoder.text2tokens` produces for a prompt (video template), with the
released Qwen2.5-VL-7B-Instruct tokenizer files. The encoder's model is not loaded (its constructor would load 15 GB of weights): the object is built without
`__init__` and given the tokenizer and the two templates `load_text_encoder` gives it, so `text2tokens`, `apply_text_to_template` and `calculate_crop_start` are
MovieRoll's own code.

  PYTHONPATH=<MovieRoll 0b5f73e> python dump_hy15_token_ids.py --tokenizer <folder with tokenizer.json, tokenizer_config.json, chat_template.json> --out token_ids.json

Needs transformers and torch (any recent version); the tokenizer files are `Qwen/Qwen2.5-VL-7B-Instruct` (tokenizer.json sha256 starts c0382117ea329cdf).
"""
import argparse
import json

CASES = [
    'a red ball bouncing on a wooden table',
    'a cat holds a sign that says "HELLO WORLD" at noon',
    'two signs: "OPEN" and “CLOSED” on a door',
    'multi\nline "one" and\n"two"\n\nthird paragraph',
    '中文 "你好" and “世界”, café, naïve, emoji 🎬 and a tab\there',
    'numbers 12345 and 3.14159 and 2026-12-03, punctuation!?;:()[]{} -- and... end',
    'a very long prompt ' + 'with many repeated words ' * 120,
    '',
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from movieroll.models.text_encoders import PROMPT_TEMPLATE, TextEncoder

    encoder = object.__new__(TextEncoder)
    encoder.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    encoder.prompt_template = dict(PROMPT_TEMPLATE["li-dit-encode-image-json"])
    encoder.prompt_template_video = dict(PROMPT_TEMPLATE["li-dit-encode-video-json"])
    encoder.use_template = True
    encoder.use_video_template = True

    results = []
    for prompt in CASES:
        batch = encoder.text2tokens(prompt, data_type="video", max_length=1000)
        ids = batch["input_ids"][0].tolist()
        mask = batch["attention_mask"][0].tolist()
        valid = ids[: sum(mask)]
        results.append({"prompt": prompt, "ids": valid, "crop_start": encoder.prompt_template_video["crop_start"]})
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"tokenizer": "Qwen/Qwen2.5-VL-7B-Instruct", "cases": results}, handle, ensure_ascii=False)
    print("wrote", args.out, [len(r["ids"]) for r in results])


if __name__ == "__main__":
    main()
