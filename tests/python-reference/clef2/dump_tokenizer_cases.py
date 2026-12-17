"""Token ids of the Clef-2 release's own tokenizer for the texts its record encoder feeds it.

Pinned reference: Cloudflare/clef-2 @ 0fe0dd34811ce7402715d7f37ea48ae3147394df (tiktoken.model, tokenizer_config.json; its
tokenization_qwen4.py is byte-identical to the q4tok copy next to the Qwen4 chat dumps). Runs in the Docker image hartsy-ref:qwen4-chat,
never on the host. The upstream Qwen4Tokenizer does not construct under that transformers version, so this builds the encoding it builds
(ranks, its pat_str, the added tokens of tokenizer_config.json plus <|reserved_token_N|> to the 276-slot range) and encodes with the
expression its _tokenize / tokenize_segment(allow_special=True) use: encoding.encode(text, allowed_special="all"). That is what
tokenizer(text, add_special_tokens=False) -- the call of encode_record -- returns for text; no NFC step is applied on this path.

  docker run --rm --network none --memory 4g -e PYTHONDONTWRITEBYTECODE=1 -v <repo>/tests/python-reference/qwen4:/work:ro \
    -v <clef-2 dir>:/clef2:ro -v <out dir>:/out hartsy-ref:qwen4-chat python /out/dump_tokenizer_cases.py /clef2 /out/clef2_tokenizer_cases.json
"""

import json
import random
import sys

sys.path.insert(0, "/work")
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from q4tok.tokenization_qwen4 import Qwen4Tokenizer

HAND = [
    "Hello, world!",
    "  leading spaces and trailing  ",
    "multiple   spaces\tand\ttabs\nand\n\nnewlines\r\n",
    "<|im_start|>system\nRead the complete state.<|im_end|>\n<|im_start|>user\nSTATE:\n",
    "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
    "\n\nSCHEMA FIELDS:\n",
    "\nFIELD 1\nID: refund\nTYPE: noul\nINSTRUCTION: ",
    "{\"user\": \"wants a refund\", \"order\": 42, \"price\": 12.5, \"ratio\": 0.1, \"tiny\": 1e-05, \"huge\": 1e+16, \"flags\": [true, false, null]}",
    "caf\u00e9 composed",
    "cafe\u0301 decomposed",
    "\u00c5ngstr\u00f6m and A\u030a",
    "emoji \U0001F600 and \u4e2d\u6587\u6587\u672c and \u0645\u0631\u062d\u0628\u0627",
    "1234567890 and 3.14159 and -0.5",
    "state text with <|im_start|> inside and <think> and </think> and <|endoftext|>",
    "a <|reserved_token_5|> b and <|vision_start|><|image_pad|><|vision_end|>",
    "  \n\n\n   ",
    "def add(a, b):\n    return a + b  # sum\n\tif a:\n\t\tpass\n",
]


POOLS = {
    "english": ["The quick brown fox jumps over the lazy dog.", "Please refund the order and apologise to the customer.", "It's 5 o'clock; we'll see what's next, won't we?",
                "Don't panic: the invoice #4812 was paid on 2026-12-16 (EUR 59.90).", "  indented line\n\tand a tab\n", "ALL CAPS AND lower and MiXeD cAsE", "e.g. i.e. U.S.A. Dr. Smith's 3rd-party API"],
    "japanese": ["\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\uff01", "\u543e\u8f29\u306f\u732b\u3067\u3042\u308b\u3002\u540d\u524d\u306f\u307e\u3060\u7121\u3044\u3002", "\u30ab\u30bf\u30ab\u30ca\u3068\u3072\u3089\u304c\u306a\u3068\u6f22\u5b57\u304c\u6df7\u5728\u3059\u308b\u6587\u7ae0",
                 "\u6ce8\u6587\u756a\u53f7\uff1a\uff14\uff18\uff11\uff12\u3001\u91d1\u984d\uff1a\u00a55,900", "\u6771\u4eac\u90fd\u6e0b\u8c37\u533a\u795e\u5bae\u524d1-2-3"],
    "chinese": ["\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\u8bf7\u9000\u6b3e\u5e76\u5411\u5ba2\u6237\u9053\u6b49\u3002", "\u7e41\u9ad4\u4e2d\u6587\u548c\u7b80\u4f53\u4e2d\u6587\u6df7\u5408", "\u8ba2\u5355\u53f7 4812\uff0c\u91d1\u989d\uff1a\u00a559.9\u5143", "\u6625\u7720\u4e0d\u89c9\u6653\uff0c\u5904\u5904\u95fb\u557c\u9e1f\u3002"],
    "other": ["\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u042d\u0442\u043e \u0442\u0435\u0441\u0442.", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4",
              "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u03b1\u03b2\u03b3 \u0394\u03b5\u03bb\u03c4\u03b1 \u03c0\u2248 3.14159", "Stra\u00dfe, \u00fcber, na\u00efve, fa\u00e7ade, \u0141\u00f3d\u017a, \u00c5ngstr\u00f6m"],
    "code": ["def add(a, b):\n    return a + b  # sum\n", "public sealed class Foo : IDisposable { private int _x; }", "SELECT id, name FROM users WHERE age >= 18 AND city = 'Paris' ORDER BY id DESC;",
             "{\"a\": [1, 2.5, -3e-7, true, null], \"b\": {\"c\": \"d\"}}", "<div class=\"x\" id='y'>text &amp; more</div>", "for (int i = 0; i < n; i++) { sum += arr[i] * 2; }", "# Title\n\n- item one\n- item two\n\n```py\nprint(1)\n```\n",
             "https://example.com/path?x=1&y=%E2%82%AC#frag", "C:\\Users\\me\\file.txt and /usr/local/bin/tool --flag=1", "x = lambda y: y**2 if y else None"],
    "emoji": ["\U0001F600\U0001F601\U0001F602", "\U0001F468\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466 family", "\U0001F44D\U0001F3FD thumbs", "\U0001F1EB\U0001F1F7\U0001F1E9\U0001F1EA flags", "\u2764\ufe0f\u2728\u2b50", "\U0001F9D1\u200d\U0001F4BB coder", "\U0001F3F3\ufe0f\u200d\U0001F308"],
    "marks": ["cafe\u0301", "A\u030a\u0308", "\u1112\u1161\u11ab", "ti\u1ebfng Vi\u1ec7t vs tie\u0302\u0301ng Vie\u0323\u0302t", "\u0915\u094d\u0937 \u0928\u0940", "n\u0303 o\u0302 u\u0308 e\u0301e\u0301e\u0301", "\u0627\u0644\u0652\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u064e\u0651\u0629"],
    "space": ["    ", "\n\n\n", "\t\t", " \n \n ", "\r\n\r\n", "\u00a0\u00a0", "\u2028\u2029", "\u3000\u3000", "    \n    "],
    "numbers": ["1234567890", "3.14159265358979", "-0.5e-10", "1,234,567.89", "007", "0x1F4A9", "1e+16", "12345678901234567890123456789012345678901234567890"],
}


def added_specials(path):
    with open(path + "/tokenizer_config.json", encoding="utf8") as f:
        return {int(k): v["content"] for k, v in json.load(f)["added_tokens_decoder"].items()}


def corpus(specials):
    rng = random.Random(20261216)
    cases = []

    def add(text, category):
        cases.append({"category": category, "text": text})

    for text in HAND:
        add(text, "hand")
    for name, pool in POOLS.items():
        for snippet in pool:
            add(snippet, name)
        for _ in range(6):
            add(" ".join(rng.choice(pool) for _ in range(rng.randint(2, 5))), name)
    for count in (1, 2, 3, 7, 31, 32, 33, 255, 1000, 4097, 5000):
        add(" " * count, "space-run")
        add(" " * count + "x", "space-run")
        add("x" + " " * count + "y", "space-run")
    for count in (1, 2, 5, 40, 1000):
        add("\n" * count, "newline-run")
        add("a" + "\n" * count + "b", "newline-run")
        add("\r\n" * count, "newline-run")
        add(("line\n") * count, "newline-run")
    add("ab" * 3000, "long")
    add("\u4e2d" * 2500, "long")
    add(" ".join(["word"] * 3000), "long")
    for token in sorted(specials.values()):
        add(token, "special-alone")
        add("a" + token + "b", "special-inside")
        add(" " + token + "\n", "special-inside")
        add(token + token, "special-twice")
        add("text before " + token + " text after, \u4e2d\u6587 " + token, "special-inside")
    for n in (5, 100, 248044 + 100, 248044 + 275):
        add(f"x <|reserved_token_{n}|> y", "reserved")
    add("<|reserved_token_999999|> and <|im_start|", "reserved")
    add("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "protocol")
    for _ in range(80):
        kinds = rng.sample(sorted(POOLS), k=rng.randint(2, 5))
        parts = [rng.choice(POOLS[k]) for k in kinds]
        if rng.random() < 0.4:
            parts.insert(rng.randrange(len(parts) + 1), rng.choice(sorted(specials.values())))
        add(rng.choice(["", " ", "\n", "\t", "  "]).join(parts), "mixed")
    for text in ["\x00", "a\x00b", "\x01\x02\x1b[0m", "\ufeffBOM at start", "\u200b\u200b zero width", "\x7f\x80".replace("\x80", "")]:
        add(text, "control")
    cases.append({"category": "lone-surrogate", "cps": [0x61, 0xD800, 0x62]})
    cases.append({"category": "lone-surrogate", "cps": [0xDC00]})
    cases.append({"category": "lone-surrogate", "cps": [0x41, 0xD83D, 0x20, 0xDE00, 0x42]})
    cases.append({"category": "lone-surrogate", "cps": [0xD83D, 0xDE00, 0xD83D]})
    return cases


def text_of(case):
    if "cps" in case:
        return "".join(chr(c) for c in case["cps"])
    return case["text"]


def main(path, out):
    named = added_specials(path)
    ranks = load_tiktoken_bpe(path + "/tiktoken.model")
    with open(path + "/tokenizer_config.json", encoding="utf8") as f:
        added = {int(k): v["content"] for k, v in json.load(f)["added_tokens_decoder"].items()}
    first = len(ranks)
    specials = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + Qwen4Tokenizer.num_reserved_special_tokens)}
    encoding = tiktoken.Encoding(name="clef2", pat_str=Qwen4Tokenizer.pat_str, mergeable_ranks=ranks, special_tokens=specials)
    cases = corpus(named)
    for case in cases:
        text = text_of(case)
        try:
            case["ids"] = encoding.encode(text, allowed_special="all")
        except Exception as error:  # a lone surrogate: tiktoken's own message is the reference, not an id list
            raise SystemExit(f"encode failed for {case['category']}: {error!r}")
    with open(out, "w", encoding="utf8") as f:
        json.dump({"reference": "Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df; tiktoken " + tiktoken.__version__
                   + " encode(text, allowed_special='all') over the release's ranks, pat_str and special map",
                   "base_tokens": first, "cases": cases}, f, ensure_ascii=True, indent=1)
    print("wrote", out, len(cases), "cases; base tokens", first, "added specials", len(named))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
