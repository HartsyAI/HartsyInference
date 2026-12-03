#!/usr/bin/env python3
"""Compares the engine's per-layer dumps with reference_stack.py's: cosine and largest difference per layer and position, the final hidden state and the logits' argmax.
A layer whose cosine falls below the bound is reported with its routing situation when both sides wrote selections, so a near-tie in the router is not read as a layer error.

  python compare.py --reference <dir> --engine <dir> [--bound 0.999]

The engine's dir holds the same file names (layer_{i}.npy, final_hidden.npy, logits.npy). Exit status 1 when any bound fails.
"""
import argparse
import glob
import os
import sys

import numpy as np


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--bound", type=float, default=0.999)
    args = ap.parse_args()
    failed = False
    if not os.path.isdir(args.reference) or not os.path.isdir(args.engine):
        sys.exit("both --reference and --engine must be existing directories")
    layers = sorted(int(os.path.basename(p)[6:-4]) for p in glob.glob(os.path.join(args.reference, "layer_*.npy")))
    if not layers:
        sys.exit(f"no layer_*.npy in {args.reference}: nothing to compare")
    for L in layers:
        ref = np.load(os.path.join(args.reference, f"layer_{L}.npy"))
        path = os.path.join(args.engine, f"layer_{L}.npy")
        if not os.path.exists(path):
            print(f"layer {L}: missing from the engine dump")
            failed = True
            continue
        got = np.load(path)
        if ref.shape != got.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
            print(f"layer {L}: shapes {ref.shape} vs {got.shape} or non-finite values  <-- FAILED")
            failed = True
            continue
        per_position = [cosine(ref[p], got[p]) for p in range(ref.shape[0])]
        worst = min(per_position)
        note = ""
        topk_ref, topk_got = os.path.join(args.reference, f"topk_{L}.npy"), os.path.join(args.engine, f"topk_{L}.npy")
        if os.path.exists(topk_ref) and os.path.exists(topk_got):
            same = bool((np.load(topk_ref) == np.load(topk_got)).all())
            note = f", same selections: {same}"
        ok = worst >= args.bound
        failed |= not ok
        print(f"layer {L}: cosine {worst:.6f} (min over positions), largest difference {float(np.abs(ref - got).max()):.3e}{note}{'' if ok else '  <-- BELOW BOUND'}")
    for name in ("final_hidden", "logits"):
        rp, gp = os.path.join(args.reference, name + ".npy"), os.path.join(args.engine, name + ".npy")
        if os.path.exists(rp) and os.path.exists(gp):
            ref, got = np.load(rp), np.load(gp)
            if ref.shape != got.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
                print(f"{name}: shapes {ref.shape} vs {got.shape} or non-finite values  <-- FAILED")
                failed = True
                continue
            line = f"{name}: cosine {min(cosine(ref[p], got[p]) for p in range(ref.shape[0])):.6f}"
            if name == "logits":
                same = bool((ref.argmax(-1) == got.argmax(-1)).all())
                line += f", argmax equal at every position: {same}"
                failed |= not same
            print(line)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
