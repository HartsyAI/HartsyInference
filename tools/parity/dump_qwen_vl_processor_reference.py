"""Reference for the Qwen-VL image processor and the Qwen3.5 vision tower on one large picture, from the Hugging Face code unchanged.

Runs transformers' own image processor (the checkpoint's `preprocessor_config.json`, the "fast" and, when the install has it, the PIL "slow"
class) on one picture with a pixel budget set on the command line, then runs transformers' own `Qwen3_5VisionModel` on the real checkpoint's
`model.visual.*` weights in float32 over each processor's pixel values. Written to the output file:
    pixels_fast  [N, 1536]  pixel values of the fast processor (torchvision resize)
    pixels_slow  [N, 1536]  pixel values of the slow processor (PIL resize), when available
    rows_fast    [M, out_hidden]  the tower's merged rows over pixels_fast
    rows_slow    [M, out_hidden]  the tower's merged rows over pixels_slow
Metadata: grid (t, h, w), the picture's size and sha256, the pixel budget, library versions.

    python -I dump_qwen_vl_processor_reference.py <checkpoint dir with config.json and shards> <processor dir with preprocessor_config.json> \
        <picture> <max_pixels> <out.safetensors>

Nothing from the checkpoint repositories is executed: only transformers' own classes, on CPU, offline.
"""
import hashlib
import json
import sys
import time

import torch
import transformers
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoImageProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel

checkpoint_dir, processor_dir, picture, max_pixels_arg, out_path = sys.argv[1:6]
max_pixels = int(max_pixels_arg)
torch.set_grad_enabled(False)

image = Image.open(picture).convert("RGB")
sha = hashlib.sha256(image.tobytes()).hexdigest()
size = {"shortest_edge": 65536, "longest_edge": max_pixels}


def run_processor(use_fast):
    try:
        processor = AutoImageProcessor.from_pretrained(processor_dir, use_fast=use_fast, size=size)
    except Exception as ex:  # an install without that class
        print(f"use_fast={use_fast}: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
        return None
    print(f"use_fast={use_fast}: {type(processor).__name__} resample={getattr(processor, 'resample', None)}", flush=True)
    start = time.time()
    batch = processor(images=image, return_tensors="pt")
    print(f"  {tuple(batch['pixel_values'].shape)} grid {batch['image_grid_thw'].tolist()} in {time.time() - start:.1f}s", flush=True)
    return batch["pixel_values"].float(), batch["image_grid_thw"]


fast = run_processor(True)
slow = run_processor(False)

config = json.load(open(f"{checkpoint_dir}/config.json"))["vision_config"]
tower = Qwen3_5VisionModel(Qwen3_5VisionConfig(**config)).float().eval()
index = json.load(open(f"{checkpoint_dir}/model.safetensors.index.json"))["weight_map"]
state = {}
for shard in sorted(set(index[k] for k in index if k.startswith("model.visual."))):
    with safe_open(f"{checkpoint_dir}/{shard}", framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("model.visual."):
                state[key[len("model.visual."):]] = handle.get_tensor(key).float()
result = tower.load_state_dict(state, strict=False)
print("tower weights: missing", result.missing_keys[:5], "unexpected", result.unexpected_keys[:5], flush=True)


def tower_rows(pixels, grid):
    start = time.time()
    output = tower(pixels, grid_thw=grid)
    rows = output.pooler_output if hasattr(output, "pooler_output") else output[1] if isinstance(output, tuple) else output
    print(f"  tower rows {tuple(rows.shape)} in {time.time() - start:.1f}s", flush=True)
    return rows.contiguous()


tensors = {}
grids = {}
for name, pair in (("fast", fast), ("slow", slow)):
    if pair is None:
        continue
    pixels, grid = pair
    tensors[f"pixels_{name}"] = pixels.contiguous()
    tensors[f"rows_{name}"] = tower_rows(pixels, grid)
    grids[name] = grid.tolist()
save_file(tensors, out_path, metadata={
    "grid": json.dumps(grids), "picture_size": json.dumps(image.size), "picture_sha256": sha, "max_pixels": str(max_pixels),
    "transformers": transformers.__version__, "torch": torch.__version__,
})
print("wrote", out_path)
