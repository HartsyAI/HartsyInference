"""One whole AuraFlow v0.3 denoiser call as diffusers makes it, against the engine's one-step CPU run.

    python auraflow_step_reference.py CHECKPOINT ENGINE_DUMP_DIR CONDITIONING.f32 HEIGHT WIDTH

ENGINE_DUMP_DIR is `diagnostics.auraflowDebugDir` of an engine run with one step, CFG 1 and the host loop
(`numerics.auraflowPacked=false`). With one step the Euler update goes from sigma 1 to 0, so the engine's starting latent
is final_latent + velocity. diffusers' AuraFlowTransformer2DModel (from auraflow_picture_reference.py) runs on that
latent at timestep 1.0 with CONDITIONING (diffusers' own encode_prompt output, [1, 256, 2048]), and its patch
embedding, time embedding and velocity are compared with the engine's. Unlike auraflow_layerwise_reference.py nothing
of the engine's is fed in, so this covers patchify, the positional crop, the time embedding, every block and unpatchify.
"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auraflow_picture_reference import transformer  # noqa: E402


def report(name, actual, expected):
    diff = (actual - expected).abs()
    rel = (diff.pow(2).mean().sqrt() / expected.pow(2).mean().sqrt()).item()
    print(f'{name:16s} max|diff| {diff.max().item():.3e}  max|ref| {expected.abs().max().item():.3e}  rel rms {rel:.3e}')


def main():
    checkpoint, dump, conditioning = sys.argv[1:4]
    height, width = int(sys.argv[4]), int(sys.argv[5])
    torch.set_grad_enabled(False)

    def load(path, *shape):
        return torch.from_numpy(np.fromfile(path, dtype=np.float32).reshape(*shape))

    shape = (1, 4, height // 8, width // 8)
    velocity = load(os.path.join(dump, 'output_velocity.bin'), *shape)
    final = load(os.path.join(dump, 'layers', 'final_latent.bin'), *shape)
    latent = final + velocity
    cond = load(conditioning, 1, 256, 2048)
    with safe_open(checkpoint, 'pt') as f:
        model = transformer(f)
    captured = {}
    model.pos_embed.register_forward_hook(lambda m, i, o: captured.__setitem__('patch_embed', o))
    model.time_step_proj.register_forward_hook(lambda m, i, o: captured.__setitem__('time_text_embed', o))
    out = model(latent, encoder_hidden_states=cond, timestep=torch.tensor([1.0]), return_dict=False)[0]
    tokens = (height // 16) * (width // 16)
    report('patch_embed', load(os.path.join(dump, 'layers', 'patch_embed.bin'), 1, tokens, 3072), captured['patch_embed'])
    report('time_text_embed', load(os.path.join(dump, 'layers', 'time_text_embed.bin'), 1, 3072),
           captured['time_text_embed'])
    report('velocity', velocity, out)


if __name__ == '__main__':
    main()
