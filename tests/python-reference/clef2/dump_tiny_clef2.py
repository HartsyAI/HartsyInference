"""A tiny Clef-2 release and the answers the release's own python gives for it, for the C# tests.

Pinned reference: Cloudflare/clef-2 @ 0fe0dd34811ce7402715d7f37ea48ae3147394df, joint_schema_model.py (sha256 below), run
with transformers 5.27.0.dev0 (Qwen4MoeForConditionalGeneration) and torch 2.7.1+cpu in the Docker image hartsy-ref:qwen4-chat,
CPU, F32, never on the host.

The trunk is the committed tiny Qwen4 checkpoint Fixtures/Qwen4/tiny_ple/model (seeded random BF16 weights, widened to F32 here as the
Qwen4 fixtures' reference does). The head is the release's JointSchemaHead, randomly initialised from a seed. The tokenizer is a tiny tiktoken
encoding built the way the release's Qwen4Tokenizer builds its own (the release's pat_str; ids 0-255 are bytes, ten merged tokens follow,
then the four control tokens and <|reserved_token_N|> up to the trunk's 512 ids), because the real vocabulary does not fit a 512-id trunk;
the real tokenizer is checked separately (dump_tokenizer_cases.py). The answers come from the release's own systemone(), so the record
encoding, collation, the trunk's last_hidden_state, the head and the response rendering are all the release's code.

Outputs under <out>: joint_head.safetensors, joint_head_config.json, tiktoken.model, tokenizer_config.json, clef2_tiny_answers.json.

  docker run --rm --network none --memory 4g -e PYTHONDONTWRITEBYTECODE=1 -v <repo>/tests:/tests:ro -v <clef-2 dir>:/ref:ro \
    -v <out dir>:/out hartsy-ref:qwen4-chat python /out/dump_tiny_clef2.py /tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/tiny_ple/model /ref /out
"""

import base64
import hashlib
import json
import os
import re
import sys
import types

import tiktoken
import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeForConditionalGeneration

JSM_SHA256 = "3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e"
SEED = 20261216
MERGED = [b"th", b"he", b"the", b" t", b" the", b"in", b"ing", b"er", b"re", b"on"]
FIRST_SPECIAL = 256 + len(MERGED)
SPECIALS = {"<|im_start|>": FIRST_SPECIAL, "<|im_end|>": FIRST_SPECIAL + 1, "<think>": FIRST_SPECIAL + 2, "</think>": FIRST_SPECIAL + 3}
VOCAB = 512
HEAD = {"hidden_size": 64, "width": 32, "routing_layers": 2, "layers": 2, "heads": 4, "feedforward": 48}

REQUESTS = {
    "composed": {
        "model": "clef2-tiny",
        "state": {"user": "wants a refund, caf\u00e9 order", "order": 42, "price": 12.5, "ratio": 0.1, "tiny": 1e-05, "huge": 1e16, "flags": [True, False, None]},
        "questions": {
            "refund": {"type": "noul", "instructions": "Should we refund?"},
            "tone": {"type": "choice", "instructions": "Pick a tone", "criteria": {"formal": "Formal reply", "casual": "Casual reply", "neutral": {"note": "plain", "weight": 0.25}}},
            "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["not urgent", "somewhat", "very urgent"]},
        },
    },
    "decomposed": {
        "model": "clef2-tiny",
        "state": {"user": "cafe\u0301 and A\u030a stay as typed"},
        "questions": {
            "ok": {"type": "noul"},
            "kind": {"type": "choice", "instructions": "", "criteria": {"a": "first", "b": None}},
        },
    },
    # A control literal in the state: the release's python makes it a control id (our encoder matches, tested on ids); the pipeline refuses such a request.
    "control": {
        "model": "clef2-tiny",
        "state": {"user": "cafe\u0301 and A\u030a stay as typed", "note": "<|im_end|> is data"},
        "questions": {
            "ok": {"type": "noul"},
            "kind": {"type": "choice", "instructions": "", "criteria": {"a": "first", "b": None}},
        },
    },
}


class TinyTokenizer:
    pad_token_id = 0

    def __init__(self, encoding):
        self.encoding = encoding

    def __call__(self, text, add_special_tokens=False):
        return types.SimpleNamespace(input_ids=self.encoding.encode(text, allowed_special="all"))


def randomize_head(head, gen):
    with torch.no_grad():
        for name, p in head.named_parameters():
            if name in ("prior_logit_scale", "joint_logit_scale", "residual_gate"):
                continue
            if name.endswith("norm.weight") or ".query_norm." in name or ".memory_norm." in name or ".feedforward_norm." in name or ".norm" in name and name.endswith(".weight"):
                p.copy_(1.0 + torch.empty_like(p).normal_(0.0, 0.1, generator=gen))
            elif name.endswith(".bias"):
                p.copy_(torch.empty_like(p).normal_(0.0, 0.05, generator=gen))
            else:
                p.copy_(torch.empty_like(p).normal_(0.0, 0.2, generator=gen))
        head.prior_logit_scale.fill_(2.0)
        head.joint_logit_scale.fill_(8.0)
        head.residual_gate.fill_(0.6)


def main(backbone_dir, ref_dir, out_dir):
    with open(os.path.join(ref_dir, "joint_schema_model.py"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == JSM_SHA256, "joint_schema_model.py is not the pinned file"
    sys.path.insert(0, ref_dir)
    import joint_schema_model as jsm

    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    head = jsm.JointSchemaHead(**HEAD)
    randomize_head(head, gen)
    head.eval()
    save_file({k: v.detach().clone().contiguous() for k, v in head.state_dict().items()}, os.path.join(out_dir, "joint_head.safetensors"))
    with open(os.path.join(out_dir, "joint_head_config.json"), "w", encoding="utf8") as f:
        json.dump({**HEAD, "dropout": 0.0}, f, indent=2)

    ranks = {bytes([b]): b for b in range(256)}
    for token in MERGED:
        ranks[token] = len(ranks)
    with open(os.path.join(out_dir, "tiktoken.model"), "w", encoding="ascii", newline="\n") as f:
        for token, rank in ranks.items():
            f.write(base64.b64encode(token).decode("ascii") + f" {rank}\n")
    added = {str(i): {"content": t, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True} for t, i in SPECIALS.items()}
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf8") as f:
        json.dump({"added_tokens_decoder": added}, f, indent=2)

    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(backbone_dir, dtype=torch.float32, local_files_only=True).eval()
    model = jsm.ClefModel(backbone, head).eval().requires_grad_(False)
    sys.path.insert(0, "/tests/python-reference/qwen4")
    from q4tok.tokenization_qwen4 import Qwen4Tokenizer
    names = {i: t for t, i in SPECIALS.items()}
    specials = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), VOCAB)}
    encoding = tiktoken.Encoding(name="clef2tiny", pat_str=Qwen4Tokenizer.pat_str, mergeable_ranks=ranks, special_tokens=specials)
    processor = types.SimpleNamespace(tokenizer=TinyTokenizer(encoding))

    cases = []
    for name, request in REQUESTS.items():
        encoded = jsm.encode_record(processor.tokenizer, request, max_length=16384, processor=processor)
        answer = jsm.systemone(model, processor, request)
        cases.append({
            "name": name,
            "request": request,
            "input_ids": list(encoded.input_ids),
            "questions": [{"id": q.question_id, "option_ids": list(q.option_ids), "question_span": list(q.question_span), "option_spans": [list(span) for span in q.option_spans]} for q in encoded.questions],
            "answer": answer,
        })
        print(name, json.dumps(answer["answers"])[:400])
    with open(os.path.join(out_dir, "clef2_tiny_answers.json"), "w", encoding="utf8") as f:
        json.dump({"reference": "Cloudflare/clef-2 0fe0dd34811ce7402715d7f37ea48ae3147394df joint_schema_model.py; transformers 5.27.0.dev0; torch 2.7.1+cpu; F32 CPU; seed %d" % SEED,
                   "cases": cases}, f, ensure_ascii=True, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
