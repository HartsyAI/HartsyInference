"""Normalizer and encoding cases for the Cohere alignment tokenizer (SentencePiece charsmap + BPE), made by the `tokenizers` library of the
hartsy-ref:cpu image (`tokenizers` 0.23.3 with `transformers` 5.25.1, the versions the fixture was made with; the
Python 3.12 on the PC has 0.19.1, which cannot read this file) on `alignment_tokenizer/tokenizer.json`: for each string, `normalize_str` and `encode(...).ids`.

usage (in the container): python make_charsmap_cases.py <tokenizer.json> <out.json>
"""
import json
import sys

from tokenizers import Tokenizer

STRINGS = [
    "hello", "Hello, World!", "ＦＵＬＬＷＩＤＴＨ ｔｅｘｔ １２３", "ﬁnance ﬂow ﬃ", "①②③ ㈱ ㌔ ㎏ ㍿", "ｶﾀｶﾅ ﾊﾝｶｸ ﾎﾞ", "Ｓｔｒａｓｓｅ Straße",
    "café cafe\u0301 Å Å", "한글 ㉠ ㄱ", "مرحبا ﻣﺮﺣﺒﺎ ﷲ", "3.14 ٣٫١٤ 3,14", "a\u00a0b\u2003c\u3000d\t e\n f", "x\u200by\u200dz\ufeffw",
    "…‥ ‼ ⁇ ™ ℃ № ℡", "ǅ Ǆ ǆ ŉ", "日本語のテキスト、です。", "こんにちは世界", "Ελληνικά ΑΒΓ άέή", "Привет мир", "tiếng Việt đây", "10㎞ 5㎏ 2²³",
    "e\u0301\u0302 q\u0323\u0307", "\U0001d400\U0001d41a \U0001f600", "﹝ﾞ︵ ｡｢｣､", "    leading and trailing   ", "", " ",
]


def main():
    tokenizer = Tokenizer.from_file(sys.argv[1])
    cases = []
    for text in STRINGS:
        normalized = tokenizer.normalizer.normalize_str(text)
        encoding = tokenizer.encode(text, add_special_tokens=False)
        cases.append({"text": text, "normalized": normalized, "ids": encoding.ids})
    json.dump(cases, open(sys.argv[2], "w", encoding="utf8"), ensure_ascii=False)
    print(len(cases), "cases", tokenizer.pre_tokenizer, tokenizer.decoder is not None)
    for c in cases[:6]:
        print(repr(c["text"]), "->", repr(c["normalized"]), c["ids"])


if __name__ == "__main__":
    main()
