"""The real Clef-2 joint head (joint_head.safetensors) and the real tokenizer on a saved request, for the C# head test.

Pinned reference: Cloudflare/clef-2 @ 0fe0dd34811ce7402715d7f37ea48ae3147394df (joint_schema_model.py sha256 below, joint_head.safetensors
sha256 c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55), torch 2.7.1+cpu in hartsy-ref:qwen4-chat, F32 on the CPU,
never on the host. The trunk is NOT run: the hidden rows and the output-embedding rows are deterministic formulas (float64, cast to F32)
that the C# test computes too, so what this checks is the head at its real shape (hidden 2048, width 1024, 16 heads, 4 layers, 2 routing
layers) and the record encoding with the real tokenizer, not the trunk.

  docker run --rm --network none --memory 6g -e PYTHONDONTWRITEBYTECODE=1 -v <repo>/tests/python-reference/qwen4:/work:ro \
    -v <clef-2 dir>:/ref:ro -v <out dir>:/out hartsy-ref:qwen4-chat python /out/dump_real_head.py /ref /out/clef2_real_head.json
"""

import hashlib
import json
import math
import sys
import types

import tiktoken
import torch
from safetensors.torch import load_file
from tiktoken.load import load_tiktoken_bpe

JSM_SHA256 = "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e"

REQUEST = {
    "model": "clef-2",
    "state": {
        "ticket": {"id": 4812, "subject": "Refund for a broken kettle, caf\u00e9 order", "priority": "high", "amount": 59.9, "currency": "EUR"},
        "history": [
            {"from": "customer", "text": "The kettle arrived cracked. I would like my money back."},
            {"from": "agent", "text": "Sorry about that, can you send a photo of the damage?"},
            {"from": "customer", "text": "Photo attached. Please hurry, this is the second time."},
        ],
        "flags": {"repeat_customer": True, "fraud_score": 0.02, "notes": None},
    },
    "questions": {
        "refund": {"type": "noul", "instructions": "Should we refund the order?"},
        "tone": {"type": "choice", "instructions": "Pick the tone of the reply", "criteria": {"apologetic": "Say sorry first", "neutral": "Plain and short", "firm": {"note": "hold the policy", "weight": 0.25}}},
        "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["can wait", "this week", "today", "right now"]},
    },
}


def hidden_rows(count, width):
    i = torch.arange(count, dtype=torch.float64).unsqueeze(1)
    c = torch.arange(width, dtype=torch.float64).unsqueeze(0)
    return (1.5 * torch.sin(0.37 * i + 0.013 * c) + 0.5 * torch.cos(0.071 * c * (1.0 + 0.01 * i))).to(torch.float32)


def embedding_rows(tokens, width):
    t = tokens.to(torch.float64).unsqueeze(-1)
    c = torch.arange(width, dtype=torch.float64).unsqueeze(0)
    return (0.2 * torch.sin(0.0007 * (t + 1.0) * (c + 1.0)) + 0.1 * torch.cos(0.31 * c + 0.002 * t)).to(torch.float32)


class Rows:
    def __init__(self, width):
        self.width = width

    def __getitem__(self, token_ids):
        return embedding_rows(token_ids, self.width)


class Tokenizer:
    pad_token_id = 0

    def __init__(self, encoding):
        self.encoding = encoding

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=self.encoding.encode(text, allowed_special="all"))


def main(ref, out):
    with open(ref + "/joint_schema_model.py", "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == JSM_SHA256
    sys.path.insert(0, ref)
    sys.path.insert(0, "/work")
    import joint_schema_model as jsm
    from q4tok.tokenization_qwen4 import Qwen4Tokenizer

    ranks = load_tiktoken_bpe(ref + "/tiktoken.model")
    with open(ref + "/tokenizer_config.json", encoding="utf8") as f:
        added = {int(k): v["content"] for k, v in json.load(f)["added_tokens_decoder"].items()}
    first = len(ranks)
    specials = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + Qwen4Tokenizer.num_reserved_special_tokens)}
    encoding = tiktoken.Encoding(name="clef2", pat_str=Qwen4Tokenizer.pat_str, mergeable_ranks=ranks, special_tokens=specials)
    tokenizer = Tokenizer(encoding)

    with open(ref + "/joint_head_config.json", encoding="utf8") as f:
        config = json.load(f)
    head = jsm.JointSchemaHead(**config)
    head.load_state_dict({k: v.to(torch.float32) for k, v in load_file(ref + "/joint_head.safetensors").items()}, strict=True)
    head.eval().requires_grad_(False)

    record = jsm.encode_record(tokenizer, REQUEST, max_length=16384)
    count = len(record.input_ids)
    hidden = hidden_rows(count, config["hidden_size"]).unsqueeze(0)
    batch = jsm.collate_records([record], 0, torch.device("cpu"))
    with torch.inference_mode():
        logits = head(hidden, batch["input_ids"], batch["attention_mask"], batch["records"], Rows(config["hidden_size"]))[0]

    result = {
        "reference": "Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df; torch " + torch.__version__ + "; F32 CPU; hidden rows and embedding rows are the formulas of this script",
        "request": REQUEST,
        "input_ids": list(record.input_ids),
        "questions": [{"id": q.question_id, "option_ids": list(q.option_ids), "question_span": list(q.question_span), "option_spans": [list(span) for span in q.option_spans],
                       "logits": [float(x) for x in l.float()]} for q, l in zip(record.questions, logits)],
    }
    with open(out, "w", encoding="utf8") as f:
        json.dump(result, f, indent=1, ensure_ascii=True)
    print("wrote", out, "tokens", count, [[round(x, 4) for x in q["logits"]] for q in result["questions"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
