"""Checks that the Comfy-Org Ovis-Image file (BFL layout) and the official diffusers shards hold the same numbers in the row
orders the engine's converter assumes (FluxCheckpointConverter). It reads a few real tensors from each, byte for byte:

* single_blocks.0.linear1.weight rows [3H, 3H+4H) == single_transformer_blocks.0.proj_mlp.weight rows [0, 4H)  (value half first)
  single_blocks.0.linear1.weight rows [3H+4H, 3H+8H) == proj_mlp.weight rows [4H, 8H)                        (gate half second)
* double_blocks.0.img_mlp.up_proj / gate_proj == transformer_blocks.0.ff.net.0.proj.weight first / second half
* final_layer.adaLN_modulation.1.weight == norm_out.linear.weight with its halves swapped ([shift, scale] vs [scale, shift])

    python -I tests/python-reference/compare_ovis_comfy_layout.py --comfy <ovis_image_bf16.safetensors> --diffusers-url-base https://huggingface.co/ATH-MaaS/Ovis-Image-7B/resolve/<sha>/transformer
"""
from __future__ import annotations

import argparse
import json
import struct
import urllib.request

H = 3072


def reader(src: str):
    remote = src.startswith("http")

    def rng(a: int, b: int) -> bytes:
        if remote:
            return urllib.request.urlopen(urllib.request.Request(src, headers={"Range": f"bytes={a}-{b}"})).read()
        with open(src, "rb") as f:
            f.seek(a)
            return f.read(b - a + 1)

    n = struct.unpack("<Q", rng(0, 7))[0]
    header = json.loads(rng(8, 8 + n - 1))
    base = 8 + n

    def get(name: str) -> bytes:
        info = header[name]
        a, b = info["data_offsets"]
        assert info["dtype"] == "BF16", info["dtype"]
        return rng(base + a, base + b - 1)

    return get, header


def rows(data: bytes, shape_cols: int, start: int, count: int) -> bytes:
    stride = shape_cols * 2
    return data[start * stride:(start + count) * stride]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--diffusers-url-base", required=True)
    args = parser.parse_args()
    comfy, _ = reader(args.comfy)
    index = json.loads(urllib.request.urlopen(args.diffusers_url_base + "/diffusion_pytorch_model.safetensors.index.json").read())["weight_map"]

    def diffusers(name: str) -> bytes:
        get, _ = reader(f"{args.diffusers_url_base}/{index[name]}")
        return get(name)

    results = {}
    linear1 = comfy("single_blocks.0.linear1.weight")
    proj_mlp = diffusers("single_transformer_blocks.0.proj_mlp.weight")
    results["single linear1 value half == proj_mlp first half"] = rows(linear1, H, 3 * H, 4 * H) == rows(proj_mlp, H, 0, 4 * H)
    results["single linear1 gate half == proj_mlp second half"] = rows(linear1, H, 7 * H, 4 * H) == rows(proj_mlp, H, 4 * H, 4 * H)
    fused = diffusers("transformer_blocks.0.ff.net.0.proj.weight")
    results["double up_proj == ff.net.0.proj first half"] = comfy("double_blocks.0.img_mlp.up_proj.weight") == rows(fused, H, 0, 4 * H)
    results["double gate_proj == ff.net.0.proj second half"] = comfy("double_blocks.0.img_mlp.gate_proj.weight") == rows(fused, H, 4 * H, 4 * H)
    norm_out = diffusers("norm_out.linear.weight")
    comfy_final = comfy("final_layer.adaLN_modulation.1.weight")
    results["final adaLN == norm_out with halves swapped"] = comfy_final == rows(norm_out, H, H, H) + rows(norm_out, H, 0, H)
    for k, v in results.items():
        print("OK  " if v else "FAIL", k)
    raise SystemExit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
