"""One question about one picture, answered greedily by transformers' own Qwen3.5 on the same prompt with different pixel values.

Loads the real checkpoint with `Qwen3_5ForConditionalGeneration` (bfloat16, offline; CPU, or CUDA when `QWENVL_DEVICE=cuda`) and answers with the pixel values of
  hf_fast / hf_slow      transformers' own image processor, torchvision and PIL resize (the checkpoint's `preprocessor_config.json`),
  engine_<filter>        raw float32 files the engine wrote (`QWENVL_DUMP` of QwenVlResampleRealWeightsTests), one per resize filter,
so the only thing that differs between answers is the resize. Writes a JSON file with each answer and its token ids.

    python -I run_qwen_vl_generate_reference.py <checkpoint dir> <processor dir> <picture> <max_pixels> <engine pixel dir> <question> <out.json>

Nothing from the checkpoint repository is executed: transformers' own classes only.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

checkpoint_dir, processor_dir, picture, max_pixels_arg, pixel_dir, question, out_path = sys.argv[1:8]
torch.set_grad_enabled(False)
device = os.environ.get("QWENVL_DEVICE", "cpu")
config = json.load(open(f"{checkpoint_dir}/config.json"))
image_token, start_token, end_token = config["image_token_id"], config["vision_start_token_id"], config["vision_end_token_id"]
size = {"shortest_edge": 65536, "longest_edge": int(max_pixels_arg)}
image = Image.open(picture).convert("RGB")
tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

variants = {}
for name, fast in (("hf_fast", True), ("hf_slow", False)):
    batch = AutoImageProcessor.from_pretrained(processor_dir, use_fast=fast, size=size)(images=image, return_tensors="pt")
    variants[name] = (batch["pixel_values"].float(), batch["image_grid_thw"])
grid = variants["hf_fast"][1]
for path in sorted(glob.glob(f"{pixel_dir}/pixels_*.f32")):
    name = "engine_" + os.path.basename(path)[len("pixels_"):-len(".f32")]
    pixels = torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(-1, variants["hf_fast"][0].shape[1]))
    assert pixels.shape == variants["hf_fast"][0].shape, (name, pixels.shape)
    variants[name] = (pixels, grid)

merged = int(grid[0, 0] * grid[0, 1] * grid[0, 2]) // 4
prompt = ("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * merged + "<|vision_end|>" + question
          + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
assert int((input_ids == image_token).sum()) == merged, (int((input_ids == image_token).sum()), merged)
print(f"prompt {input_ids.shape[1]} tokens, {merged} image tokens, grid {grid.tolist()}", flush=True)

with torch.device(device):   # the weights land on the card as they are read, so the host needs little memory
    model = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, local_files_only=True).eval()
answers = {}
for name, (pixels, thw) in variants.items():
    start = time.time()
    out = model.generate(input_ids=input_ids.to(device), attention_mask=torch.ones_like(input_ids).to(device),
                         pixel_values=pixels.to(torch.bfloat16).to(device), image_grid_thw=thw.to(device), max_new_tokens=100, do_sample=False)
    ids = out[0, input_ids.shape[1]:].cpu().tolist()
    answers[name] = {"text": tokenizer.decode(ids, skip_special_tokens=True), "ids": ids}
    print(f"[{name}] {time.time() - start:.0f}s: {answers[name]['text']!r}", flush=True)
json.dump({"device": device, "question": question, "picture": os.path.basename(picture), "max_pixels": int(max_pixels_arg), "answers": answers}, open(out_path, "w"), indent=1)
