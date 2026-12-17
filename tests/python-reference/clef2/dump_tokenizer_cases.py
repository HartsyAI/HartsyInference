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
import sys

sys.path.insert(0, "/work")
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from q4tok.tokenization_qwen4 import Qwen4Tokenizer

CASES = [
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


def main(path, out):
    ranks = load_tiktoken_bpe(path + "/tiktoken.model")
    with open(path + "/tokenizer_config.json", encoding="utf8") as f:
        added = {int(k): v["content"] for k, v in json.load(f)["added_tokens_decoder"].items()}
    first = len(ranks)
    specials = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + Qwen4Tokenizer.num_reserved_special_tokens)}
    encoding = tiktoken.Encoding(name="clef2", pat_str=Qwen4Tokenizer.pat_str, mergeable_ranks=ranks, special_tokens=specials)
    cases = [{"text": text, "ids": encoding.encode(text, allowed_special="all")} for text in CASES]
    with open(out, "w", encoding="utf8") as f:
        json.dump({"reference": "Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df; tiktoken " + tiktoken.__version__
                   + " encode(text, allowed_special='all') over the release's ranks, pat_str and special map",
                   "base_tokens": first, "cases": cases}, f, ensure_ascii=True, indent=1)
    print("wrote", out, len(cases), "cases; base tokens", first)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
