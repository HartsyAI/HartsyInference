#!/usr/bin/env python3
"""Checks how Amazon's MXFP4 repo packs its routed experts against the same experts in the BF16 repo, by HTTP range reads of one expert of one MoE layer (no shard is downloaded).

Establishes, for a up_proj and a down_proj expert: which nibble holds the even column, what the E8M0 scale means, and the orientation of the packed bytes and the scales, by dequantizing the
MXFP4 expert under every hypothesis and comparing it with the BF16 expert, and by requantizing the BF16 expert (round to nearest E2M1 under the stored scale) and counting matching nibbles.
Two matrices that merely look close are not accepted: the best hypothesis must reproduce at least 99% of the nibbles and the others must not.

  py -3.12 -I check_packing.py [--layer 1] [--experts 0,137]
"""
import argparse
import json
import struct
import sys

import numpy as np
import requests

MXFP4 = ("Amazon-FMR/Ergo", "746d7568105afa62f08e88f7632cef007897e1be")
BF16 = ("Amazon-FMR/Ergo-bf16", "173c7520f36aca27fd694aeb5835c42b1a182827")
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def url(repo, shard):
    return f"https://huggingface.co/{repo[0]}/resolve/{repo[1]}/{shard}"


def rng(u, start, end):
    r = requests.get(u, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=600)
    r.raise_for_status()
    assert len(r.content) == end - start, (len(r.content), end - start)
    return r.content


def header(u):
    n = struct.unpack("<Q", rng(u, 0, 8))[0]
    return json.loads(rng(u, 8, 8 + n)), 8 + n


def index(repo):
    r = requests.get(f"https://huggingface.co/{repo[0]}/resolve/{repo[1]}/model.safetensors.index.json", timeout=60)
    return r.json()["weight_map"]


def slab(u, hdr, base, name, expert):
    meta = hdr[name]
    shape = meta["shape"]
    itemsize = {"U8": 1, "BF16": 2, "F32": 4}[meta["dtype"]]
    per = int(np.prod(shape[1:])) * itemsize
    start = base + meta["data_offsets"][0] + expert * per
    return rng(u, start, start + per), shape[1:], meta["dtype"]


def bf16_to_f32(raw, shape):
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32).reshape(shape)


def dequant(packed, scales, low_first=True, scale_bias=127):
    """packed [out, in/2] U8, scales [out, in/32] U8 -> [out, in] float32."""
    lo, hi = packed & 0xF, packed >> 4
    nib = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    nib[:, 0::2] = lo if low_first else hi
    nib[:, 1::2] = hi if low_first else lo
    mag = E2M1[nib & 7] * np.power(2.0, scales.astype(np.int32) - scale_bias).astype(np.float32).repeat(32, axis=1)
    return np.where((nib & 8) != 0, -mag, mag), nib


def requantize_matches(w, scales, nib_stored, scale_bias=127):
    """Fraction of nibbles that round-to-nearest E2M1 of w under `scales` reproduces."""
    s = np.power(2.0, scales.astype(np.int32) - scale_bias).astype(np.float32).repeat(32, axis=1)
    q = w / s
    mag = np.abs(q)
    idx = np.abs(mag[..., None] - E2M1).argmin(-1).astype(np.uint8)
    nib = idx | np.where(q < 0, 8, 0).astype(np.uint8)
    same = (nib == nib_stored) | (((nib & 7) == 0) & ((nib_stored & 7) == 0))   # +0 and -0 are one value
    return float(same.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--experts", default="0,137")
    args = ap.parse_args()
    q_map, b_map = index(MXFP4), index(BF16)
    results = []
    for proj in ("up_proj", "down_proj"):
        key = f"layers.{args.layer}.feed_forward.{proj}"
        qu, bu = url(MXFP4, q_map[key]), url(BF16, b_map[key])
        qh, qbase = header(qu)
        bh, bbase = header(bu)
        print(f"{proj}: mxfp4 {qh[key]['dtype']} {qh[key]['shape']} + scale {qh[key + '_scale']['shape']}; bf16 {bh[key]['dtype']} {bh[key]['shape']}")
        for e in [int(x) for x in args.experts.split(",")]:
            packed_raw, pshape, _ = slab(qu, qh, qbase, key, e)
            scale_raw, sshape, _ = slab(qu, qh, qbase, key + "_scale", e)
            bf_raw, bshape, _ = slab(bu, bh, bbase, key, e)
            packed = np.frombuffer(packed_raw, dtype=np.uint8).reshape(pshape)
            scales = np.frombuffer(scale_raw, dtype=np.uint8).reshape(sshape)
            reference = bf16_to_f32(bf_raw, bshape)            # [in, out] in the BF16 repo
            target = reference.T                              # [out, in], what the packed layout stores
            assert target.shape == (pshape[0], pshape[1] * 2), (target.shape, pshape)
            hyp = {}
            for low_first in (True, False):
                w, nib = dequant(packed, scales, low_first)
                err = float(np.abs(w - target).max() / max(np.abs(target).max(), 1e-30))
                match = requantize_matches(target, scales, nib)
                hyp[f"low_first={low_first}"] = (err, match)
            wrong_bias = float(np.abs(dequant(packed, scales, True, 126)[0] - target).max() / np.abs(target).max())
            print(f"  expert {e}: " + "; ".join(f"{k}: max rel err {v[0]:.3e}, nibble match {v[1]:.4f}" for k, v in hyp.items()) + f"; bias 126: {wrong_bias:.3e}")
            results.append({"proj": proj, "expert": e, **{k: {"max_rel_err": v[0], "nibble_match": v[1]} for k, v in hyp.items()}, "bias_126_rel_err": wrong_bias})
    best_ok = all(r["low_first=True"]["nibble_match"] >= 0.99 for r in results)
    other_bad = all(r["low_first=False"]["nibble_match"] < 0.9 for r in results)
    print(json.dumps(results, indent=1))
    print("low nibble = even column, E8M0 bias 127, scales [out, in/32]:", "CONFIRMED" if best_ok and other_bad else "NOT CONFIRMED")
    sys.exit(0 if best_ok and other_bad else 1)


if __name__ == "__main__":
    main()
