"""Compares the engine's LongCat-Image text-encoder rows with diffusers'.

Engine side: run the CLI with `--set diagnostics.denoiserProbe=record --set diagnostics.denoiserProbeDir=<dir>` (one step is enough);
it writes `<dir>/cond-cond.safetensors` (key `t`, [1, 512, 3584]) for the same prompt the reference used.
Reference side: `dump_longcat_image_reference.py` writes `reference.safetensors` (`prompt_embeds`) and meta.json.

    python tests/python-reference/compare_longcat_image_rows.py --reference <ref folder> --engine <probe dir>

Prints, for the real prompt rows and for the padding rows separately, the relative RMS and the mean cosine per row of the engine's
rows against diffusers'. The engine's encoder is the fp8 file, diffusers' is bf16, so a gap of that quantisation is expected; the
point is that no row is wrong by more than it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def stats(engine: torch.Tensor, reference: torch.Tensor) -> dict:
    diff = (engine - reference).pow(2).sum(dim=-1).sqrt()
    norm = reference.pow(2).sum(dim=-1).sqrt()
    rel = diff / norm.clamp_min(1e-12)
    cos = torch.nn.functional.cosine_similarity(engine, reference, dim=-1)
    return {"rows": int(engine.shape[0]), "rel_rms_mean": rel.mean().item(), "rel_rms_max": rel.max().item(),
            "cos_mean": cos.mean().item(), "cos_min": cos.min().item(),
            "overall_rel_rms": ((engine - reference).pow(2).sum() / reference.pow(2).sum()).sqrt().item()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    args = parser.parse_args()
    ref = load_file(str(args.reference / "reference.safetensors"))
    meta = json.loads((args.reference / "meta.json").read_text(encoding="utf-8"))
    mask = ref["attention_mask"][0]
    text_mask = mask[meta["prefix_len"]: mask.shape[0] - meta["suffix_len"]]
    valid = int(text_mask.sum().item())
    result = {}
    for name, key, valid_rows in (("cond", "prompt_embeds", valid), ("uncond", "negative_embeds", 0)):
        path = args.engine / f"cond-{name}.safetensors"
        if not path.exists():
            continue
        engine = load_file(str(path))["t"].float()[0]
        reference = ref[key].float()[0]
        assert engine.shape == reference.shape, (engine.shape, reference.shape)
        entry = {"valid_rows": valid_rows}
        if valid_rows:
            entry["prompt_rows"] = stats(engine[:valid_rows], reference[:valid_rows])
        entry["padding_rows"] = stats(engine[valid_rows:], reference[valid_rows:])
        result[name] = entry
    print(json.dumps(result, indent=2))
    (args.engine / "row_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
