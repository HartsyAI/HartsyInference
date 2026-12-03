"""Turns the RMBG 3.0 bf16 file of Bria's ungated ComfyUI repack into a diffusers-layout transformer folder, so the reference needs no gated download.

    python -I convert_comfy_to_diffusers.py --comfy <rmbg3_bf16.safetensors> --config <transformer config.json> --out <folder>

The mapping (Comfy name -> diffusers `BriaFibo2Transformer2DModel` name), every tensor BF16 and copied bit for bit except the slices named here:
  layers.N / noise_refiner.N .attention.qkv.weight   -> .attention.to_q / to_k / to_v .weight   (three equal row blocks, q then k then v: the order the engine's loader uses)
  .attention.out.weight / q_norm / k_norm            -> .attention.to_out.0.weight / norm_q / norm_k
  .feed_forward.w13.weight                           -> .feed_forward.w1 (first half of the rows) and .w3 (second half), each cut to the first 9,536 rows
  .feed_forward.w2.weight                            -> .feed_forward.w2, cut to the first 9,536 columns
  perceiver.layers.N.{cross,self}_attention and layers.N.cross_attention (injection layers) .to_kv -> to_k and to_v (k rows then v rows); .to_out -> to_out.0; the same w13 / w2 cut in `.ffn`
  everything else (x_embedder, t_embedder, final_layer, adaLN_modulation, norms, perceiver.latent_queries, perceiver.norm_out) keeps its name.
The Comfy file pads every SwiGLU hidden width from 9,536 (diffusers, and the Hub parameter count 8,127,342,213) to 9,728 with zeros; the cut is exact only if the padding
is zero, which this script checks on every tensor and refuses otherwise. The result is checked against the diffusers model built from `--config` on the meta device:
same key set, same shapes, and the same parameter count. What it cannot show: that the converted tensors equal the gated original's bit for bit (that file is gated and
was not read); the evidence rows must say the reference ran on this conversion of the Comfy repack.

Writes `<out>/diffusion_pytorch_model-0000N-of-0000M.safetensors` (about 4.5 GB each), the index json and `config.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REAL_FFN = 9536
SHARD_BYTES = 4_500_000_000


def convert_name(name: str):
    """Yields (new_name, slicer) pairs for one Comfy tensor; slicer maps the loaded tensor to the new one."""
    ident = lambda t: t
    m = re.fullmatch(r"(.*)\.attention\.qkv\.weight", name)
    if m:
        for i, part in enumerate(("to_q", "to_k", "to_v")):
            yield f"{m[1]}.attention.{part}.weight", (lambda t, i=i: t.chunk(3, dim=0)[i])
        return
    m = re.fullmatch(r"(.*)\.attention\.out\.weight", name)
    if m:
        yield f"{m[1]}.attention.to_out.0.weight", ident
        return
    m = re.fullmatch(r"(.*)\.attention\.(q|k)_norm\.weight", name)
    if m:
        yield f"{m[1]}.attention.norm_{m[2]}.weight", ident
        return
    m = re.fullmatch(r"(.*)\.(feed_forward|ffn)\.w13\.weight", name)
    if m:
        yield f"{m[1]}.{m[2]}.w1.weight", (lambda t: t[: t.shape[0] // 2][:REAL_FFN])
        yield f"{m[1]}.{m[2]}.w3.weight", (lambda t: t[t.shape[0] // 2:][:REAL_FFN])
        return
    m = re.fullmatch(r"(.*)\.(feed_forward|ffn)\.w2\.weight", name)
    if m:
        yield name, (lambda t: t[:, :REAL_FFN])
        return
    m = re.fullmatch(r"(.*(?:cross|self)_attention)\.to_kv\.weight", name)
    if m:
        yield f"{m[1]}.to_k.weight", (lambda t: t.chunk(2, dim=0)[0])
        yield f"{m[1]}.to_v.weight", (lambda t: t.chunk(2, dim=0)[1])
        return
    m = re.fullmatch(r"(.*(?:cross|self)_attention)\.to_out\.weight", name)
    if m:
        yield f"{m[1]}.to_out.0.weight", ident
        return
    yield name, ident


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from diffusers import BriaFibo2Transformer2DModel
    config = {k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items()}
    with torch.device("meta"):
        expected = BriaFibo2Transformer2DModel(**{k: v for k, v in config.items() if not k.startswith("_")}).state_dict()
    expected_params = sum(v.numel() for v in expected.values())

    shard: dict[str, torch.Tensor] = {}
    shard_bytes, shard_files, weight_map, written = 0, [], {}, {}

    def flush() -> None:
        nonlocal shard, shard_bytes
        if not shard:
            return
        name = f"shard-{len(shard_files):05d}.safetensors"
        save_file(shard, str(args.out / name), metadata={"format": "pt"})
        shard_files.append(name)
        for key in shard:
            weight_map[key] = name
        shard, shard_bytes = {}, 0

    with safe_open(str(args.comfy), framework="pt") as source:
        for name in source.keys():
            tensor = source.get_tensor(name)
            if tensor.dtype != torch.bfloat16:
                sys.exit(f"{name} is {tensor.dtype}, expected bfloat16")
            for new_name, cut in convert_name(name):
                out = cut(tensor).contiguous().clone()
                if re.search(r"(feed_forward|ffn)\.w13\.weight$", name):
                    half = tensor.shape[0] // 2
                    pad = tensor[:half][REAL_FFN:] if new_name.endswith("w1.weight") else tensor[half:][REAL_FFN:]
                    if pad.numel() and bool((pad != 0).any()):
                        sys.exit(f"{name}: the SwiGLU padding beyond {REAL_FFN} rows is not zero; the cut would change the model")
                if name.endswith(("feed_forward.w2.weight", "ffn.w2.weight")) and bool((tensor[:, REAL_FFN:] != 0).any()):
                    sys.exit(f"{name}: the SwiGLU padding beyond {REAL_FFN} columns is not zero; the cut would change the model")
                if new_name in written:
                    sys.exit(f"duplicate output name {new_name}")
                written[new_name] = tuple(out.shape)
                shard[new_name] = out
                shard_bytes += out.numel() * out.element_size()
                if shard_bytes >= SHARD_BYTES:
                    flush()
    flush()

    missing = sorted(set(expected) - set(written))
    extra = sorted(set(written) - set(expected))
    wrong = sorted(k for k in written if k in expected and tuple(expected[k].shape) != written[k])
    params = sum(int(torch.Size(s).numel()) for s in written.values())
    print(f"tensors written {len(written)}, diffusers model {len(expected)}; params {params} vs {expected_params}")
    if missing or extra or wrong or params != expected_params:
        sys.exit(f"MISMATCH missing={missing[:5]} extra={extra[:5]} wrong_shape={wrong[:5]}")

    total = len(shard_files)
    index = {"metadata": {"total_size": sum(int(torch.Size(s).numel()) * 2 for s in written.values())}, "weight_map": {}}
    for i, old in enumerate(shard_files):
        final = f"diffusion_pytorch_model-{i + 1:05d}-of-{total:05d}.safetensors"
        (args.out / old).rename(args.out / final)
        for key, name in weight_map.items():
            if name == old:
                index["weight_map"][key] = final
    (args.out / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    shutil.copy(args.config, args.out / "config.json")
    print(f"ok: {total} shards in {args.out}")


if __name__ == "__main__":
    main()
