#!/usr/bin/env python3
"""The real Ergo checkpoint run layer by layer on the reference side, one layer in memory at a time (`layer_stream.run_layer`: transformers' own modules, float32, only the selected routed experts
dequantized), from token ids to logits. The dumps are what `compare.py` and the engine's real-checkpoint test compare against.

  python reference_stack.py --dir <ckpt> --out <dir> --tokens 1,2,3,4,5 [--layers 64]

Writes tokens.json, layer_{i}.npy ([T, hidden] after each layer), topk_{i}.npy (sorted selections, MoE layers), final_hidden.npy, logits.npy ([T, vocab]) and meta.json.
Float32 on the CPU: plan for tens of minutes to a few hours depending on cores (each layer reads its 9.7 GB shard through a memory map).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open

import layer_stream
from transformers.models.ergo.modeling_ergo import ErgoRMSNorm, ErgoRotaryEmbedding


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="1,2,3,4,5")
    ap.add_argument("--layers", type=int)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cfg = layer_stream.load_config(args.dir)
    index = json.load(open(os.path.join(args.dir, "model.safetensors.index.json")))["weight_map"]
    tokens = [int(t) for t in args.tokens.split(",")]
    layers = args.layers or cfg.num_hidden_layers

    shard1_path = os.path.join(args.dir, index["tok_embeddings.weight"])
    with safe_open(shard1_path, framework="pt") as shard1:
        table = shard1.get_slice("tok_embeddings.weight")
        x = torch.stack([table[t:t + 1][0] for t in tokens]).to(torch.float32).unsqueeze(0)
    rotary = ErgoRotaryEmbedding(cfg)
    started = time.time()
    for L in range(layers):
        x, _, indices = layer_stream.run_layer(cfg, args.dir, index, L, x, rotary)
        np.save(os.path.join(args.out, f"layer_{L}.npy"), x.squeeze(0).numpy())
        if indices is not None:
            np.save(os.path.join(args.out, f"topk_{L}.npy"), np.sort(indices.numpy(), axis=-1))
        print(f"layer {L}: max {float(x.abs().max()):.3f}, {time.time() - started:.0f} s", flush=True)
    if layers == cfg.num_hidden_layers:
        with safe_open(shard1_path, framework="pt") as shard1:
            norm = ErgoRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            norm.weight.copy_(shard1.get_tensor("norm.weight").to(torch.float32))
            hidden = norm(x)
            np.save(os.path.join(args.out, "final_hidden.npy"), hidden.squeeze(0).numpy())
            head = shard1.get_slice("output.weight")
            vocab = head.get_shape()[0]
            logits = torch.empty(len(tokens), vocab)
            for start in range(0, vocab, 8192):
                logits[:, start:start + 8192] = hidden.squeeze(0) @ head[start:start + 8192].to(torch.float32).t()
            np.save(os.path.join(args.out, "logits.npy"), logits.numpy())
    import transformers
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"tokens": tokens, "layers": layers, "transformers": transformers.__version__, "seconds": time.time() - started}, f, indent=1)
    with open(os.path.join(args.out, "tokens.json"), "w") as f:
        json.dump(tokens, f)


if __name__ == "__main__":
    main()
