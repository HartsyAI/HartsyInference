"""How far a ComfyUI-quantized Qwen3 text encoder's weights are from the bf16 originals, tensor by tensor, at low memory.

Decodes each weight of the quantized file exactly in float64:
  - NVFP4 (U8 `weight`, two e2m1 values per byte; F8_E4M3 `weight_scale`, one per 16 values; F32 `weight_scale_2`):
    value = e2m1 * block_scale * global_scale. The nibble order and the block-scale layout (row-major, or cuBLAS's 128x4 swizzle)
    are not assumed: every combination is decoded and the one closest to the bf16 weight is reported, with the runner-up, so a
    wrong decode cannot pass silently.
  - FP8 (F8_E4M3 `weight`, F32 scalar `weight_scale`): value = fp8 * scale.
  - Anything else: compared as stored.
and reports ||decoded - bf16|| / ||bf16|| per tensor, summarised per projection kind.

    python compare_text_encoder_weights.py --quantized qwen_3_8b.safetensors --bf16 <text_encoder shard folder> [--layers 0,9,18,27,35]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)


def fp8_e4m3(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float32).double().numpy()


def unswizzle(scales: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Inverse of torchao/cuBLAS to_blocked: [rows, cols] scales stored as 128x4 tiles, each tile as (32, 4, 4)."""
    rb, cb = rows // 128, cols // 4
    tiles = scales.reshape(rb, cb, 32, 4, 4)            # tile (r, c): element [i, j, k] holds row r*128 + j*32 + i, col c*4 + k
    out = tiles.transpose(0, 3, 2, 1, 4).reshape(rb * 128, cb * 4)
    return out[:rows, :cols]


def decode_nvfp4(packed: np.ndarray, scales: np.ndarray, global_scale: float, low_first: bool, swizzled: bool) -> np.ndarray:
    rows, half = packed.shape
    lo, hi = packed & 0x0F, packed >> 4
    nib = np.stack([lo, hi] if low_first else [hi, lo], axis=-1).reshape(rows, half * 2)
    vals = E2M1[nib]
    s = scales.reshape(rows, -1) if not swizzled else unswizzle(scales.reshape(-1), rows, half * 2 // 16)
    return vals * np.repeat(s, 16, axis=1) * global_scale


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-30))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quantized", required=True)
    p.add_argument("--bf16", required=True, help="folder with model.safetensors.index.json")
    p.add_argument("--layers", default="0,9,18,27,35")
    args = p.parse_args()
    index = json.loads((Path(args.bf16) / "model.safetensors.index.json").read_text())["weight_map"]
    layers = [int(x) for x in args.layers.split(",")]
    q = safe_open(args.quantized, framework="pt")
    keys = set(q.keys())
    shards = {}
    by_kind = defaultdict(list)
    for layer in layers:
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            name = f"model.layers.{layer}.{proj}.weight"
            shard = index[name]
            if shard not in shards:
                shards[shard] = safe_open(str(Path(args.bf16) / shard), framework="pt")
            ref = shards[shard].get_tensor(name).double().numpy()
            w = q.get_tensor(name)
            if w.dtype == torch.uint8:
                scales = fp8_e4m3(q.get_tensor(name + "_scale"))
                g = float(q.get_tensor(name + "_scale_2"))
                tries = {(lf, sw): rel(decode_nvfp4(w.numpy(), scales, g, lf, sw), ref) for lf in (True, False) for sw in (False, True)}
                best = min(tries, key=tries.get)
                runner = sorted(tries.values())[1]
                kind = "nvfp4"
                err = tries[best]
                note = f"low_first={best[0]} swizzled={best[1]} runner-up {runner:.2e}"
            elif w.dtype == torch.float8_e4m3fn:
                scale = float(q.get_tensor(name + "_scale")) if name + "_scale" in keys else 1.0
                err = rel(fp8_e4m3(w) * scale, ref)
                kind, note = "fp8", f"scale {scale:.3e}"
            else:
                err = rel(w.double().numpy(), ref)
                kind, note = str(w.dtype), ""
            by_kind[(proj, kind)].append(err)
            print(f"layer {layer:2d} {proj:16s} {kind:6s} {err:.3e}  {note}", flush=True)
    print("\nper projection, mean over the layers checked:")
    for (proj, kind), errs in sorted(by_kind.items()):
        print(f"  {proj:16s} {kind:6s} {np.mean(errs):.3e} (max {np.max(errs):.3e})")


if __name__ == "__main__":
    main()
