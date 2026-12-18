"""Ids of task texts under LeRobot's NewLineTaskProcessorStep rule (add a newline when the text does not end with one), from the
checkpoint's own tokenizer.json through the Hugging Face tokenizers library. Reads a JSON file, runs no model code."""
import json
import sys

from tokenizers import Tokenizer

TOKENIZER = sys.argv[1]
OUT = sys.argv[2]

PROMPTS = [
    "Open the settings menu",
    "Open the settings menu\n",
    "Open the settings menu\n\n",
    "Open the settings menu\r\n",
    "Open the settings menu\r",
    "Open the settings menu  ",
    "  leading spaces",
    "line one\nline two",
    "line one\nline two\n",
    "tab\tinside",
    "Ünïcode 日本語 😀 text",
    "Click <|im_end|> now",
    "<|vision_start|>x<|vision_end|>",
    "Device: Windows 11. Screen: 1920x1080. Task: Click Save",
    "Device: Windows 11. Screen: 1920x1080. Task: Click Save\n",
    "Screen: 768x1366. Task: Type hello",
    "a",
    "x" * 300,
]

tok = Tokenizer.from_file(TOKENIZER)
cases = []
for text in PROMPTS:
    if not text.strip():
        # Task() refuses whitespace-only text, so the fixture leaves it out
        continue
    fed = text if text.endswith("\n") else text + "\n"
    enc = tok.encode(fed, add_special_tokens=True)
    cases.append({"text": text, "fed": fed, "ids": list(enc.ids)})
with open(OUT, "w", encoding="utf-8") as f:
    json.dump({"tokenizers": __import__("tokenizers").__version__, "cases": cases}, f, ensure_ascii=False, indent=1)
print(len(cases), "cases written")
