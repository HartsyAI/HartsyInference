"""
Checks the FLUX.3 tiny fixture against Black Forest Labs' own code and dumps BFL's sampling and sizing rules.

dump_flux3_reference.py takes its velocities from ComfyUI's module. This script loads the same tiny weights into
BFL's src/flux3/dit.py (black-forest-labs/flux-3-image-klein on GitHub, Apache-2.0) and prints the difference per
path, so the C# tests that match the fixture also match BFL's DiT. It then writes a JSON file with:
  schedules     timesteps(steps, alpha) for the released step counts and both published shifts
  canvases      reference_canvas(width, height) -> fitted size and padded canvas of a single reference
  multi         the size prepare_multi_reference gives each reference of a multi-reference edit
  boxes         bbox.to_canvas rows and the prompt text generate() builds from them

BFL's DiT takes its sizes from module constants, so they are patched to the fixture's. Timesteps are kept in F32
here; BFL's pipeline holds them in BF16.

Usage: python -I dump_flux3_bfl_reference.py <flux-3-image-klein checkout> <flux3_tiny.safetensors> <output .json>
Requires: torch, safetensors, pillow, numpy.
"""
import json
import sys
import types

import torch
from safetensors.torch import load_file

SIGMA = 0.7
TARGET = 0.3
GRID = (2, 3)
REFERENCE_GRIDS = [(2, 2), (1, 2)]
IMAGE_ROPE_SCALE = 0.5
MAX_DELTA = 2e-5


def build(dit, weights, flow_map):
    model = dit.DiT(flow_map)
    state = {}
    for name, value in weights.items():
        if name.startswith("ref_time_in.") and not flow_map:
            continue
        if name.endswith(".qkv.weight"):
            for leaf, part in zip(("q_proj", "k_proj", "v_proj"), value.float().chunk(3, dim=0)):
                state[name.replace(".qkv.", f".{leaf}.")] = part.contiguous()
        elif name.endswith("_norm.weight"):
            state[name.removesuffix("weight") + "scale"] = value.float()
        else:
            state[name] = value.float()
    model.load_state_dict(state, strict=True)
    return model.eval()


def grid_ids(height, width, index):
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    zeros = torch.zeros_like(rows)
    ids = torch.stack([zeros, rows, cols, zeros], dim=-1).reshape(height * width, 4).float()
    ids[:, 1:3] *= IMAGE_ROPE_SCALE
    ids[:, 3] = index
    return ids


def pack(dit, latent, context, references):
    text = torch.zeros(context.shape[0], 4)
    text[:, 3] = torch.arange(context.shape[0])
    data = {"image": latent, "image_cond": torch.zeros(0, latent.shape[1]), "text": context}
    ids = {"image": grid_ids(*GRID, 0), "image_cond": torch.zeros(0, 4), "text": text}
    if references:
        data["image_cond"] = torch.cat(references)
        ids["image_cond"] = torch.cat([grid_ids(h, w, -(1 + k)) for k, (h, w) in enumerate(REFERENCE_GRIDS)])
    times = {m: torch.full((data[m].shape[0],), SIGMA if m == "image" else 0.0) for m in dit.MODES}
    return dit.Packed(data=data, ids=ids, timesteps=times, mode_indices={m: [(0, data[m].shape[0])] for m in dit.MODES})


def check_dit(dit, fixture):
    weights = {k.removeprefix("weights."): v for k, v in fixture.items() if k.startswith("weights.")}
    hidden = weights["emb_in.image.weight"].shape[0]
    dit.HIDDEN, dit.HEADS = hidden, hidden // 128
    dit.DEPTH = sum(k.startswith("txt_mode_blocks.") and k.endswith("attn_out.weight") for k in weights)
    dit.DEPTH_SINGLE = sum(k.startswith("single_blocks.") and k.endswith("attn_out.weight") for k in weights)
    dit.IN_CHANNELS["text"] = weights["txt_in.weight"].shape[1]
    latent, context = fixture["inputs.latent"][0], fixture["inputs.context"][0]
    references = [fixture["inputs.ref0"][0], fixture["inputs.ref1"][0]]
    guided, flow_map = build(dit, weights, False), build(dit, weights, True)
    with torch.no_grad():
        results = {
            "guided": guided(pack(dit, latent, context, None)),
            "edit": guided(pack(dit, latent, context, references)),
            "flowmap": flow_map(pack(dit, latent, context, None), timesteps_ref=torch.tensor([TARGET])),
        }
    for name, velocity in results.items():
        delta = (velocity - fixture[f"{name}.velocity"][0]).abs().max().item()
        print(f"{name}.velocity: BFL vs fixture max |delta| = {delta:.2e}")
        if delta > MAX_DELTA:
            raise SystemExit(f"{name}: BFL's DiT disagrees with the fixture by {delta}")


def main():
    root, fixture_path, output = sys.argv[1:4]
    sys.path.insert(0, f"{root}/src")
    # pipeline.py imports the Qwen3-VL text encoder, which needs a recent transformers; nothing here encodes text.
    sys.modules["flux3.text_encoder"] = types.SimpleNamespace(TextEncoder=None)
    from PIL import Image

    from flux3 import bbox, dit, pipeline, sampling

    check_dit(dit, load_file(fixture_path))
    sizes = [(1024, 1024), (1000, 700), (17, 900), (4096, 4096), (6000, 4000), (2049, 2047), (50, 40), (8000, 100), (1365, 768)]
    boxes = [
        {"id": "obj_1", "desc": "a \"red\" balloon", "bbox": [0.08, 0.10, 0.45, 0.42]},
        {"desc": "the dog", "from": "ref_image_0", "src_bbox": [0.1, 0.2, 0.5, 0.6], "tgt_bbox": None},
        {"id": "lamp", "desc": "a lamp", "from": "target", "tgt_bbox": [0.0005, 0.0015, 1.2, 0.9995]},
    ]
    result = {
        "alpha": 16.0,
        "schedules": [{"steps": s, "alpha": a, "sigmas": sampling.timesteps(s, a).tolist()}
                      for s in (4, 16, 50) for a in (6.93, 16.0)],
        "canvases": [{"size": size, "fit": fit, "canvas": canvas}
                     for size in sizes for fit, canvas in [pipeline.reference_canvas(*size)]],
        "multi": [{"size": size, "prepared": pipeline.prepare_multi_reference(Image.new("RGB", size)).size}
                  for size in sizes if min(size) >= 16],
        "boxes": {"input": boxes, "rows": json.dumps(bbox.to_canvas(boxes), ensure_ascii=False)},
    }
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
