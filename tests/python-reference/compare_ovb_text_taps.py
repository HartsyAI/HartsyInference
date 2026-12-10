"""Scores the engine's Qwen3 prompt features (OvbTextEncoderTapTests) against diffusers' (dump_klein_text_taps.py), per layer,
split into the real rows and the padding rows.

    python compare_ovb_text_taps.py --ref-bf16 taps_bf16.safetensors --ref-fp32 taps_fp32.safetensors \\
        --engine shipped=engine_shipped.safetensors --engine f16=engine_f16.safetensors [--hidden 4096]

Every number is ||a - b|| / ||b|| over the rows named, b the reference named second. The pipeline's taps are layers 9, 18, 27.
Rows: "real" is every prompt token (flat), "content" leaves out the first three template rows (the chat template's user header), whose
massive activations (|x| about 2e4 against an RMS of about 30) dominate the flat figure, and "padding" is the rest.
"""
from __future__ import annotations

import argparse

import numpy as np
from safetensors.numpy import load_file

SINK_ROWS = 3


def rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-30))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref-bf16", required=True)
    p.add_argument("--ref-fp32", default=None)
    p.add_argument("--engine", action="append", default=[], help="name=path, repeatable")
    p.add_argument("--hidden", type=int, default=4096, help="4096 for Qwen3-8B (Klein 9B), 2560 for Qwen3-4B")
    p.add_argument("--taps", default="9,18,27", help="layers to print without --all-layers")
    p.add_argument("--all-layers", action="store_true")
    args = p.parse_args()

    bf = load_file(args.ref_bf16)
    fp = load_file(args.ref_fp32) if args.ref_fp32 else None
    engines = {n: load_file(f) for n, f in (e.split("=", 1) for e in args.engine)}
    h = args.hidden
    taps = {int(x) for x in args.taps.split(",")}
    for prompt in ("cond", "uncond"):
        ids = bf[f"{prompt}_ids"]
        pad = bf["uncond_ids"][-1]
        real = int(np.sum(ids != pad))
        # Right padding: every real token first, then only padding. A left-padded or interleaved dump would score the wrong rows.
        if np.any(ids[:real] == pad) or np.any(ids[real:] != pad):
            raise SystemExit(f"{prompt}: the ids are not right-padded with {pad}")
        for name, en in engines.items():
            mism = int(np.sum(en[f"{prompt}_ids"] != ids))
            print(f"{prompt}: engine {name} ids mismatches {mism}")
        print(f"\n## {prompt} ({real} real rows of {len(ids)})")
        layers = range(1, bf[prompt].shape[-1] // h + 1)
        cols = []
        for name in engines:
            cols += [f"{name}_vs_bf16", f"{name}_vs_fp32"] if fp is not None else [f"{name}_vs_bf16"]
        if fp is not None:
            cols.append("bf16_vs_fp32")
        print("| layer | rows | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for layer in layers:
            if not args.all_layers and layer not in taps:
                continue
            sl = slice((layer - 1) * h, layer * h)
            # "content" leaves out the first three template rows, where Qwen3's massive activations sit and dominate the norm.
            row_sets = [("real", slice(0, real)), ("content", slice(SINK_ROWS, real))]
            if real < len(ids):
                row_sets.append(("padding", slice(real, None)))
            for rows_name, rows in row_sets:
                vals = []
                ref_b = bf[prompt].reshape(-1, bf[prompt].shape[-1])[rows, sl]
                ref_f = fp[prompt].reshape(-1, fp[prompt].shape[-1])[rows, sl] if fp is not None else None
                for name, en in engines.items():
                    e = en[prompt].reshape(-1, en[prompt].shape[-1])[rows, sl]
                    vals.append(rel(e, ref_b))
                    if ref_f is not None:
                        vals.append(rel(e, ref_f))
                if ref_f is not None:
                    vals.append(rel(ref_b, ref_f))
                print(f"| {layer} | {rows_name} | " + " | ".join(f"{v:.2e}" for v in vals) + " |")


if __name__ == "__main__":
    main()
