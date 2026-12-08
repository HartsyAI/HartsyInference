"""Next-token reference for the Hugging Face Qwen4-35B-A3B release through transformers, in the record format the engine's
Qwen4RealWeightsGpuTests probe writes, so compare_probe.py reads both.

    python dump_real_reference.py <model_dir> (--force-from rec.json | --ids 1,2,3) [--tokens 32] [--dtype bfloat16]
                                  [--device-map auto] [--attn sdpa] --out ref.json [--logits-out ref.f32]

<model_dir> is the BF16 release (Qwen/Qwen4-35B-A3B, about 114 GB: two 80 GB GPUs, or GPU plus host RAM through
--device-map auto) or the official block-FP8 build (Qwen/Qwen4-35B-A3B-FP8, about 58 GB, which transformers runs on a GPU of
compute capability 8.9 or newer). With --force-from it scores another run's continuation teacher-forced, in one forward over
the prompt and that continuation; without it, it decodes --tokens greedily (EOS ignored). Every step's top-20 ids, logits and
log-probabilities go to --out, and with --logits-out every logit as little-endian F32 [steps, vocab].

Pinned reference: transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c (modeling_qwen4_moe.py), the pin of dump_tiny.py. Install it
in a virtual environment on the pod (pip install "transformers @ git+https://github.com/huggingface/transformers@c7dbc44b0166...",
torch with CUDA, accelerate, safetensors); never on a shared host. The weights are read only; nothing is written beside them.
"""
import argparse
import json
import os
import sys
import time

import torch
import transformers
from transformers import Qwen4MoeForConditionalGeneration

TOP = 20


def step_record(k, seq_len, row):
    logprobs = torch.log_softmax(row, dim=-1)
    values, ids = torch.topk(row, TOP)
    return {
        "step": k, "seq_len": seq_len, "token": int(ids[0]), "top_ids": [int(i) for i in ids],
        "top_logits": [float(v) for v in values], "top_logprobs": [float(logprobs[i]) for i in ids],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--force-from")
    source.add_argument("--ids")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32", "auto"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--logits-out")
    args = parser.parse_args()

    forced = None
    if args.force_from:
        with open(args.force_from, encoding="utf-8") as f:
            record = json.load(f)
        prompt = record["prompt_ids"]
        forced = record.get("fed_ids") or record.get("decoded_ids")
        if not forced:
            sys.exit(f"{args.force_from} has no fed_ids or decoded_ids")
    else:
        prompt = [int(x) for x in args.ids.replace(",", " ").split()]
    if not prompt:
        sys.exit("the prompt holds no ids")

    torch.set_grad_enabled(False)
    started = time.time()
    dtype = args.dtype if args.dtype == "auto" else getattr(torch, args.dtype)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_dir, torch_dtype=dtype, device_map=args.device_map,
                                                             attn_implementation=args.attn).eval()
    load_s = time.time() - started
    first = next(model.parameters()).device

    started = time.time()
    if forced is not None:
        n = min(args.tokens, len(forced))
        # Step k sees the prompt and the first k forced ids; one forward over prompt + forced[:n-1] gives every step's row.
        ids = torch.tensor([prompt + forced[:n - 1]], device=first)
        rows = model(input_ids=ids, use_cache=False).logits[0, len(prompt) - 1:, :].float().cpu()
        fed = forced[:n]
    else:
        n = args.tokens
        ids = torch.tensor([prompt], device=first)
        out = model.generate(input_ids=ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, output_logits=True,
                             return_dict_in_generate=True)
        rows = torch.stack([l[0] for l in out.logits]).float().cpu()
        fed = [int(t) for t in out.sequences[0, len(prompt):]]
    run_s = time.time() - started

    steps = [step_record(k, len(prompt) + k, rows[k]) for k in range(n)]
    if args.logits_out:
        rows.numpy().astype("<f4").tofile(args.logits_out)
    result = {
        "source": "transformers", "transformers": transformers.__version__, "torch": torch.__version__,
        "model_dir": os.path.basename(os.path.normpath(args.model_dir)), "dtype": args.dtype, "attn": args.attn,
        "device_map": args.device_map, "load_s": round(load_s, 1), "run_s": round(run_s, 1), "forced_from": args.force_from,
        "vocab": int(rows.shape[1]), "logits_file": os.path.basename(args.logits_out) if args.logits_out else None,
        "prompt_ids": prompt, "decoded_ids": [s["token"] for s in steps], "fed_ids": fed, "steps": steps,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}: {len(prompt)} prompt ids, {n} steps, load {load_s:.0f} s, run {run_s:.0f} s; argmax {result['decoded_ids']}")


if __name__ == "__main__":
    main()
