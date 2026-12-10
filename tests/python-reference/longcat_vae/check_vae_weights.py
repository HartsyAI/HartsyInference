"""Checks that the Wan 2.1 VAE the engine loads for LongCat (Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/vae/wan_2.1_vae.safetensors,
BF16, original Wan key names) holds the same weights as the VAE LongCat's reference loads (meituan-longcat/LongCat-Video vae/
diffusion_pytorch_model.safetensors, F32, diffusers AutoencoderKLWan names) once that is cast to BF16, as the reference's demos load it
(torch_dtype=torch.bfloat16, run_demo_avatar_single_audio_to_video.py line 98 at 58eb336).

The two files name their tensors differently, so tensors are paired by value: every BF16 tensor of the Comfy file must equal, bit for bit and in
shape, a distinct tensor of the diffusers file rounded to BF16. It also compares the diffusers config's latents_mean and latents_std with the
engine's Wan 2.1 constants (src/HartsyInference.Diffusion/Models/Vae/Wan21VaeLatentNorm.cs), read from that file.

    python -I check_vae_weights.py <LongCat-Video/vae folder> <wan_2.1_vae.safetensors> <Wan21VaeLatentNorm.cs>

Exits 0 when every tensor pairs and the constants agree; prints the counts either way. Reads only; needs torch and safetensors.
"""

import hashlib
import json
import os
import re
import sys
from collections import defaultdict

import torch
from safetensors.torch import load_file


def bits(tensor):
    flat = tensor.to(torch.bfloat16).contiguous().view(-1)
    return hashlib.sha256(flat.view(torch.int16).numpy().tobytes()).hexdigest()


def engine_constants(path):
    text = open(path, encoding="utf-8").read()
    arrays = re.findall(r"\[\s*((?:-?\d+\.\d+f?\s*,\s*)+-?\d+\.\d+f?)\s*,?\s*\]", text, re.S)
    if len(arrays) < 2:
        arrays = re.findall(r"\{\s*((?:-?\d+\.\d+f?\s*,\s*)+-?\d+\.\d+f?)\s*,?\s*\}", text, re.S)
    return [[float(v.strip().rstrip("f")) for v in a.split(",") if v.strip()] for a in arrays[:2]]


def main():
    vae_dir, comfy_path, norm_path = sys.argv[1:4]
    diffusers = load_file(os.path.join(vae_dir, "diffusion_pytorch_model.safetensors"))
    comfy = load_file(comfy_path)
    by_bits = defaultdict(list)
    for name, tensor in diffusers.items():
        by_bits[(bits(tensor), tuple(tensor.shape))].append(name)
    used, unmatched = set(), []
    for name, tensor in comfy.items():
        if tensor.dtype != torch.bfloat16:
            unmatched.append((name, "dtype " + str(tensor.dtype)))
            continue
        candidates = [n for n in by_bits.get((bits(tensor), tuple(tensor.shape)), []) if n not in used]
        if not candidates:
            unmatched.append((name, tuple(tensor.shape)))
            continue
        used.add(candidates[0])
    print(f"comfy tensors {len(comfy)}, diffusers tensors {len(diffusers)}, paired {len(comfy) - len(unmatched)}, unpaired {len(unmatched)}, "
          f"diffusers tensors left over {len(diffusers) - len(used)}")
    for name, why in unmatched[:20]:
        print("UNPAIRED", name, why)

    config = json.load(open(os.path.join(vae_dir, "config.json"), encoding="utf-8"))
    mean, std = engine_constants(norm_path)
    constants_equal = mean == config["latents_mean"] and std == config["latents_std"]
    print(f"latents_mean and latents_std equal the engine's constants: {constants_equal}")
    ok = not unmatched and len(used) == len(diffusers) and constants_equal
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
