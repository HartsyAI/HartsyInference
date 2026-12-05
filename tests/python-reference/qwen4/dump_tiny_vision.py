"""Writes a tiny Qwen4 checkpoint with an image input and its reference activations for the C# vision tests.

Pinned reference: transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c (modeling_qwen4_moe.py), the same pin as dump_tiny.py.
Runs inside the Docker reference image (hartsy-ref:qwen4-c7dbc44), CPU only, never on the host. It reuses tiny_config and
randomize from dump_tiny.py, so the text trunk is the one the PLE fixture uses, with the image and vision token ids set.

Outputs, under the directory given as argv[1]:
  model/                save_pretrained output (BF16, several shards) the engine loads
  expected.safetensors  rgb (the image in [0, 1], F32), patches (the processor's flattened patch rows, F32),
                        vision_features (the merged tower output, the rows spliced in), prefill_logits (the full prompt's
                        logits), generated (the greedy continuation ids, I64), and rope_positions (the reference's
                        get_rope_index for the prompt, axis-major [3, L], I64)
  meta.json             the ids, the image grid and the seed, for the tests to read

The processor's patch layout is reproduced here (Qwen2-VL's reshape and transpose, one still frame repeated over the two
temporal slots), so the C# tower gets the same rows the reference tower got.
"""

import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeForConditionalGeneration

from dump_tiny import SEED, randomize, tiny_config

IMAGE_TOKEN = 400          # <|image_pad|> stand-in for the tiny vocabulary (below 512)
VISION_START = 401
VISION_END = 402
VIDEO_TOKEN = 403
HEIGHT, WIDTH = 256, 384   # 16 x 24 patches of 16 px: 96 merged tokens, a grid that differs from the 8 x 8 position grid
PATCH, MERGE, TEMPORAL = 16, 2, 2
PROMPT_TEXT = [10, 11]
PROMPT_TAIL = [20, 21, 22]
NEW_TOKENS = 4


def image_pixels(gen):
    """A deterministic RGB image in [0, 1], quantized to 8-bit levels so the C# side reads the same values."""
    levels = torch.randint(0, 256, (3, HEIGHT, WIDTH), generator=gen, dtype=torch.int64)
    return levels.to(torch.float32) / 255.0


def processor_patches(rgb):
    """The image as the processor's pixel_values: normalized with mean and std 0.5, then the Qwen2-VL patch layout."""
    x = (rgb - 0.5) / 0.5                                            # [C, H, W]
    x = x.unsqueeze(0).repeat(TEMPORAL, 1, 1, 1)                     # [tp, C, H, W]: one still frame in both slots
    gh, gw = HEIGHT // PATCH, WIDTH // PATCH
    x = x.reshape(1, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    return x.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH), (1, gh, gw)


def main(out_dir):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    cfg = tiny_config(ple=True)
    cfg.image_token_id = IMAGE_TOKEN
    cfg.vision_start_token_id = VISION_START
    cfg.vision_end_token_id = VISION_END
    cfg.video_token_id = VIDEO_TOKEN
    model = Qwen4MoeForConditionalGeneration(cfg)
    randomize(model, gen)
    model = model.to(torch.bfloat16)

    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir, max_shard_size="40KB", safe_serialization=True)

    ref = model.float().eval()
    rgb = image_pixels(gen)
    patches, grid = processor_patches(rgb)
    grid_thw = torch.tensor([grid], dtype=torch.long)
    n_merged = (grid[1] // MERGE) * (grid[2] // MERGE)

    with torch.no_grad():
        feats = ref.model.get_image_features(patches, grid_thw).pooler_output
        vision_features = torch.cat(list(feats), dim=0).contiguous()
    assert vision_features.shape == (n_merged, cfg.vision_config.out_hidden_size), vision_features.shape

    prompt = PROMPT_TEXT + [VISION_START] + [IMAGE_TOKEN] * n_merged + [VISION_END] + PROMPT_TAIL

    def forward(ids):
        mm = torch.zeros(1, len(ids), dtype=torch.long)
        mm[0, [i for i, t in enumerate(ids) if t == IMAGE_TOKEN]] = 1
        return ref(input_ids=torch.tensor([ids], dtype=torch.long), pixel_values=patches,
                   image_grid_thw=grid_thw, mm_token_type_ids=mm, use_cache=False)

    # The reference's own M-RoPE positions for the prompt, [3, L] axis-major: the width and height axes the C# side must match.
    mm_prompt = torch.zeros(1, len(prompt), dtype=torch.long)
    mm_prompt[0, [i for i, t in enumerate(prompt) if t == IMAGE_TOKEN]] = 1
    with torch.no_grad():
        rope_positions, _ = ref.model.get_rope_index(torch.tensor([prompt], dtype=torch.long), mm_prompt, image_grid_thw=grid_thw)
    rope_positions = rope_positions[:, 0, :].contiguous().to(torch.int64)

    with torch.no_grad():
        prefill = forward(prompt).logits[0].detach().clone()
        ids = list(prompt)
        generated = []
        for _ in range(NEW_TOKENS):
            nxt = int(forward(ids).logits[0, -1].argmax())
            generated.append(nxt)
            ids.append(nxt)

    tensors = {
        "rgb": rgb.contiguous(),
        "patches": patches.contiguous(),
        "vision_features": vision_features,
        "prefill_logits": prefill,
        "generated": torch.tensor(generated, dtype=torch.int64),
        "rope_positions": rope_positions.reshape(-1).contiguous(),
    }
    save_file(tensors, os.path.join(out_dir, "expected.safetensors"))

    meta = {
        "reference": "transformers c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c",
        "seed": SEED,
        "image_token_id": IMAGE_TOKEN,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": VISION_END,
        "video_token_id": VIDEO_TOKEN,
        "height": HEIGHT,
        "width": WIDTH,
        "patch_size": PATCH,
        "spatial_merge_size": MERGE,
        "grid_thw": list(grid),
        "merged_tokens": int(n_merged),
        "prompt_ids": prompt,
        "generated_ids": generated,
        "ple": True,
        "note": "rgb is [3, H, W] in [0, 1]; patches are the processor's rows; the tower runs F32 on the BF16-rounded weights",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
    print("wrote", out_dir, "merged", n_merged, "generated", generated, "max|feat|", float(vision_features.abs().max()))


if __name__ == "__main__":
    main(sys.argv[1])
