#!/usr/bin/env python3
"""Builds the Ergo tokenizer fixtures from the HuggingFace `tokenizers` library, the reference implementation of a tokenizer.json.

  tokenizer_tiny.json        a small tokenizer.json with Ergo's layout: Replace(" " -> "▁") normalizer, no pre-tokenizer, BPE with byte fallback,
                             special added tokens (normalized: false) and whitespace/newline/tab/HTML added tokens (normalized: true).
  tokenizer_tiny.cases.json  text -> ids and decoded text for that tokenizer, as `tokenizers` produces them.
  tokenizer_real.cases.json  the same for the released Ergo tokenizer.json (pass its path as --real), ids only; it is small enough to commit and is
                             checked by a test that skips unless the real file is present.

Run with a Python that has `tokenizers` (tested with 0.19.1):
  py -3.12 -I tools/ergo-reference/make_tokenizer_fixtures.py --out tests/HartsyInference.LLM.Tests/Fixtures/Ergo [--real path/to/tokenizer.json]
"""
import argparse
import json
import os

from tokenizers import Tokenizer

SPACE = "▁"

CASES = [
    "",
    " ",
    "  ",
    "   ",
    "hello",
    "the thing",
    " the  thing",
    "the thing ",
    "   leading and trailing   ",
    "a" + " " * 9 + "b",
    "a" + " " * 40 + "b",
    "line one\nline two",
    "line one\n\n\nline two\n",
    "\n" * 35,
    "\t\ttabbed\t\t\tcode",
    "x\n  indented\n    more",
    "<table><tr><td>cell</td></tr></table>",
    "<ctrl0>hello<ctrl1>",
    "<ctrl100>",
    "before<ctrl0>mid<ctrl1>after",
    "<bos>hi<eos>",
    "<ctrl0><ctrl0>",
    "text with <unknown> angle",
    "café",
    "日本語",
    "emoji \U0001F600 here",
    "\U0001F600\U0001F600",
    "mixed 日本 \U0001F600 text\n\n  end",
    "\u0000\u0001 control",
    "a▁b",
    "▁▁ literal meta",
    "ing ing ing",
    "the the the the",
]


def build_tiny():
    chars = list("abcdefghilnoprstuwy.,!?0123456789<>/-:'\"()")
    pieces = ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl100>"]
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    vocab_tokens = pieces + byte_tokens + [SPACE] + chars
    merges = [
        (SPACE, "t"), ("h", "e"), (SPACE + "t", "he"), ("i", "n"), ("in", "g"), ("e", "r"), (SPACE, "a"), ("l", "l"),
        (SPACE, "i"), (SPACE, "ing"), ("t", "h"), ("th", "e"), (SPACE, "the"), (SPACE, SPACE), (SPACE + SPACE, SPACE),
        ("c", "e"), ("o", "n"), ("t", "o"), ("a", "b"), ("<", "t"), (">", ">"),
    ]
    for left, right in merges:
        merged = left + right
        if merged not in vocab_tokens:
            vocab_tokens.append(merged)
    vocab = {token: i for i, token in enumerate(vocab_tokens)}

    added = []

    def add(content, special, normalized):
        nonlocal vocab
        if content not in vocab:
            vocab[content] = len(vocab)
        added.append({"id": vocab[content], "content": content, "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": normalized, "special": special})

    for content in ["<pad>", "<eos>", "<bos>", "<unk>", "<ctrl0>", "<ctrl1>", "<ctrl100>"]:
        add(content, True, False)
    for n in range(1, 9):
        add("\n" * n, False, True)
    for n in range(2, 9):
        add(SPACE * n, False, True)
    for n in range(2, 6):
        add("\t" * n, False, True)
    for content in ["<table>", "</table>", "<tr>", "</tr>", "<td>", "</td>"]:
        add(content, False, True)
    # Appended last, so every id above stays what the older fixtures recorded.
    for content in ["<ctrl2>", "<ctrl3>", "<ctrl4>"]:
        add(content, True, False)
    added.sort(key=lambda t: t["id"])

    document = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": SPACE},
        "pre_tokenizer": None, "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": SPACE}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": True, "byte_fallback": True, "ignore_merges": False, "vocab": vocab,
                  "merges": [f"{a} {b}" for a, b in merges]},
    }
    return document


def load_with_string_merges(path):
    """tokenizers 0.19 reads merges only as "a b" strings; newer files store [a, b] pairs. No Ergo merge piece contains a space (spaces are ▁), so the conversion is lossless."""
    import tempfile
    with open(path, encoding="utf-8") as f:
        document = json.load(f)
    merges = document["model"]["merges"]
    if merges and isinstance(merges[0], list):
        assert all(" " not in a and " " not in b for a, b in merges)
        document["model"]["merges"] = [f"{a} {b}" for a, b in merges]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(document, tmp, ensure_ascii=False)
    try:
        return Tokenizer.from_file(tmp.name)
    finally:
        os.unlink(tmp.name)


def cases_for(tokenizer, texts, with_decoded=True):
    rows = []
    for text in texts:
        encoding = tokenizer.encode(text, add_special_tokens=False)
        row = {"text": text, "ids": encoding.ids}
        if with_decoded:
            row["decoded_skip"] = tokenizer.decode(encoding.ids, skip_special_tokens=True)
            row["decoded_keep"] = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--real")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tiny_path = os.path.join(args.out, "tokenizer_tiny.json")
    with open(tiny_path, "w", encoding="utf-8") as f:
        json.dump(build_tiny(), f, ensure_ascii=False, indent=1)
    tiny = Tokenizer.from_file(tiny_path)
    rows = cases_for(tiny, CASES)
    # Ids that are not in the vocabulary decode to nothing in `tokenizers`; keep decode-only probes too.
    probes = [[1, 2, 3], [10, 11, 12, 13, 14], [4, 4, 4]]
    decode_rows = [{"ids": ids, "decoded_skip": tiny.decode(ids, skip_special_tokens=True), "decoded_keep": tiny.decode(ids, skip_special_tokens=False)} for ids in probes]
    with open(os.path.join(args.out, "tokenizer_tiny.cases.json"), "w", encoding="utf-8") as f:
        json.dump({"tokenizers_version": __import__("tokenizers").__version__, "encode": rows, "decode": decode_rows}, f, ensure_ascii=False, indent=1)

    if args.real:
        real = load_with_string_merges(args.real)
        real_texts = CASES + [
            "The quick brown fox jumps over the lazy dog.",
            "def f(x):\n    return x * 2\n",
            "Assistant<ctrl0><ctrl1>",
            "User\nhello<ctrl0><ctrl100>",
            " " * 31, " " * 32, " " * 33,
            "tab\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tend",
            "\U0001F9D1‍\U0001F4BB developer",
            "العربية עברית",
            "x" * 3000,
        ]
        with open(os.path.join(args.out, "tokenizer_real.cases.json"), "w", encoding="utf-8") as f:
            json.dump({"tokenizers_version": __import__("tokenizers").__version__, "encode": cases_for(real, real_texts, with_decoded=True)}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
