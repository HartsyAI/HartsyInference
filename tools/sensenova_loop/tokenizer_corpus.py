r"""Writes the token ids that the Hugging Face tokenizers give a mixed corpus, for the GGUF tokenizer parity test.

Usage: python tokenizer_corpus.py <tokenizer.json> <output.json>
Run with `python -I` from the tokenizers/transformers environment. Two tokenizer files are used for the committed fixture: the Qwen3.5 base
(`Qwen/Qwen3.5-0.8B`, whose split regex has `\p{M}`, as llama.cpp's `qwen35`) and the SenseNova-Loop-9B release (`sensenova/SenseNova-Loop-9B` @ 3cc220e,
whose regex does not). Special tokens that appear in the text are split out as the chat template relies on.
"""
import json, sys
from tokenizers import Tokenizer

texts = [
    "The Moon orbits the Earth about every 27.3 days.\n\nExplain in two sentences why there are two high tides a day.",
    "Version 2026-12-03: 1,234,567 items, 0.5% and 100% of $3.99.",
    "def add(a, b):\n    return a + b\n\n\nprint(add(2, 3))  # 5\n",
    "line one\r\nline two\r\n\r\nline four\ttabbed   spaced  \n  indented",
    "Trailing spaces   \n\n   and a leading run.",
    "It's we'll they'd I'M YOU'RE don't",
    "你好,世界!今天天气很好。日本語のテキストと한국어 텍스트.",
    "Emoji 😀🎉 and flags 🇳🇴, a family 👨‍👩‍👧 and a key 1️⃣.",
    "Cafe\u0301 and caf\u00e9, na\u00efve, Zoe\u0308. Combining: a\u0300\u0301",
    "हिन्दी में कुछ पाठ और ภาษาไทยตัวอย่าง",
    "<|im_start|>user\nWeather in Oslo?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<tool_response>\n4C, light rain.\n</tool_response>",
    "Mixed: x_1 = y**2 + 3.14159; URL https://example.com/a?b=1&c=2#frag, path C:\\Users\\me\\file.txt",
    "...!!!???---===***",
    "\n\n\n\n",
    " ",
    "a",
]
tok = Tokenizer.from_file(sys.argv[1])
out = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts]
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(out), "texts;", sum(len(o["ids"]) for o in out), "ids")
