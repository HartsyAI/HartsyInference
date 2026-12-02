"""Whether two transformers shard folders hold the same weights bit for bit, and how their configs and tokenizers differ.

Checks the claim that FLUX.2 Klein 9B's text encoder is the official Qwen3-8B: every tensor name, dtype, shape and byte, then
the config keys, then (with --tokenizer-a/--tokenizer-b) tokenizer.json byte for byte and the chat template.

    python compare_checkpoint_identity.py --a E:/Models/hf/Qwen3-8B --b <Klein 9B text_encoder folder> \\
        --tokenizer-a E:/Models/hf/Qwen3-8B --tokenizer-b <Klein tokenizer folder>

Exit status 1 when any tensor differs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def weight_map(folder: Path) -> dict[str, str]:
    return json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]


def chat_template(folder: Path) -> str | None:
    """The chat template from chat_template.jinja, or from tokenizer_config.json where older exports keep it."""
    jinja = folder / "chat_template.jinja"
    if jinja.exists():
        return jinja.read_text(encoding="utf-8")
    return json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="shard folder with model.safetensors.index.json")
    p.add_argument("--b", required=True, help="shard folder with model.safetensors.index.json")
    p.add_argument("--tokenizer-a", default=None)
    p.add_argument("--tokenizer-b", default=None)
    args = p.parse_args()
    a, b = Path(args.a), Path(args.b)
    wa, wb = weight_map(a), weight_map(b)
    print(f"tensor names: {len(wa)} and {len(wb)}, equal sets: {set(wa) == set(wb)}")
    only = sorted(set(wa) ^ set(wb))
    if only:
        print("  in one only:", only[:10])
    files_a, files_b, differ = {}, {}, []
    for name in sorted(set(wa) & set(wb)):
        if wa[name] not in files_a:
            files_a[wa[name]] = safe_open(str(a / wa[name]), framework="pt")
        if wb[name] not in files_b:
            files_b[wb[name]] = safe_open(str(b / wb[name]), framework="pt")
        x, y = files_a[wa[name]].get_tensor(name), files_b[wb[name]].get_tensor(name)
        if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
            differ.append((name, str(x.dtype), str(y.dtype), tuple(x.shape), tuple(y.shape)))
    print(f"tensors that differ: {len(differ)}", differ[:10])
    ca, cb = json.loads((a / "config.json").read_text()), json.loads((b / "config.json").read_text())
    print("config keys that differ:", {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)})
    if args.tokenizer_a and args.tokenizer_b:
        ta, tb = Path(args.tokenizer_a), Path(args.tokenizer_b)
        same = (ta / "tokenizer.json").exists() and (ta / "tokenizer.json").read_bytes() == (tb / "tokenizer.json").read_bytes()
        print(f"tokenizer.json: {'byte-identical' if same else 'differs or is missing'}")
        ja, jb = chat_template(ta), chat_template(tb)
        print(f"chat template: {'identical' if ja is not None and ja == jb else 'differs or is missing'}")
    sys.exit(1 if differ or only else 0)


if __name__ == "__main__":
    main()
