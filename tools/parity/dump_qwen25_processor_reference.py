"""The pixel values of transformers' own Qwen2-VL image processor (the Qwen2.5-VL checkpoints' `preprocessor_config.json`), un-patchified.

The processor's patch rows are put back into a planar `[3, H, W]` picture so the engine's `Qwen25VlImageProcessor` (which returns that form)
can be compared value by value. Runs the fast (torchvision) and the slow (PIL) class. Written: `pixels_fast`, `pixels_slow` as float32
`[3, H, W]`; metadata `grid` (t, h, w in patches), picture size and sha256, pixel budget.

    python -I dump_qwen25_processor_reference.py <processor dir> <picture> <max_pixels> <out.safetensors>
"""
import hashlib
import json
import sys

import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoImageProcessor

processor_dir, picture, max_pixels_arg, out_path = sys.argv[1:5]
image = Image.open(picture).convert("RGB")
pixel_limits = {"min_pixels": 3136, "max_pixels": int(max_pixels_arg)}   # this config names its limits min_pixels and max_pixels
tensors, grids = {}, {}
for name, fast in (("fast", True), ("slow", False)):
    processor = AutoImageProcessor.from_pretrained(processor_dir, use_fast=fast, **pixel_limits)
    batch = processor(images=image, return_tensors="pt")
    flat, thw = batch["pixel_values"].float(), batch["image_grid_thw"][0].tolist()
    t, h, w = thw
    patch, merge, temporal = processor.patch_size, processor.merge_size, processor.temporal_patch_size
    # the processor's order: [t, h/m, w/m, m, m, C, T, P, P] flattened per patch; undo it to [C, H, W] of the first temporal frame
    x = flat.reshape(t, h // merge, w // merge, merge, merge, 3, temporal, patch, patch)
    x = x.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t * temporal, 3, h * patch, w * patch)
    tensors[f"pixels_{name}"] = x[0].contiguous()
    grids[name] = thw
    print(name, type(processor).__name__, getattr(processor, "resample", None), thw, flush=True)
save_file(tensors, out_path, metadata={"grid": json.dumps(grids), "picture_size": json.dumps(image.size),
                                       "picture_sha256": hashlib.sha256(image.tobytes()).hexdigest(), "max_pixels": max_pixels_arg})
print("wrote", out_path)
