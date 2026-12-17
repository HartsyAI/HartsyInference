"""AuraFlow v0.3 layer by layer: every transformer block of diffusers, run in F32 on the CPU on the engine's own block inputs.

    python auraflow_layerwise_reference.py CHECKPOINT.safetensors ENGINE_DUMP_DIR [BLOCKS]

ENGINE_DUMP_DIR is the `diagnostics.auraflowDebugDir` of one engine step (host loop, `numerics.auraflowPacked=false`, CFG
1 so the batch is one): `layers/patch_embed.bin`, `time_text_embed.bin`, `context_with_registers.bin`,
`joint_block_{i}_{image,text}.bin`, `single_block_{i}.bin`, `norm_out.bin` and `proj_out.bin`, raw F32. Each diffusers block
is built alone with the checkpoint's weights (the ComfyUI layout, renamed by diffusers' own
`convert_auraflow_transformer_checkpoint_to_diffusers`, cast to F32), fed the engine's input to that block, and its output
compared with the engine's output of the same block, so the error of one block does not carry into the next. BLOCKS limits
the run, for example `joint0,joint3,single0,single31,final`. Peak memory is one block (about 1 GB). Runs in
hartsy-ref:auraflow.
"""
import os
import sys

import numpy as np
import torch
from safetensors import safe_open
from diffusers.loaders.single_file_utils import convert_auraflow_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.auraflow_transformer_2d import (AuraFlowJointTransformerBlock, AuraFlowPreFinalBlock,
                                                                   AuraFlowSingleTransformerBlock)

DIM, HEADS, HEAD_DIM, JOINT, SINGLE = 3072, 12, 256, 4, 32


def key_map(names):
    """diffusers name -> checkpoint name, from diffusers' converter run on the names alone."""
    prefix = 'model.'
    stub = {k[len(prefix):]: k for k in names if k.startswith(prefix)}
    probe = {k: v for k, v in stub.items()}
    probe['modF.1.weight'] = torch.zeros(2, 1)
    converted = convert_auraflow_transformer_checkpoint_to_diffusers(probe)
    return {k: v for k, v in converted.items() if isinstance(v, str)}


def main():
    checkpoint, dump = sys.argv[1], os.path.join(sys.argv[2], 'layers')
    wanted = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None
    torch.set_grad_enabled(False)
    with safe_open(checkpoint, 'pt') as f:
        names = list(f.keys())
        mapping = key_map(names)

        def weights(prefix):
            return {k[len(prefix):]: f.get_tensor(v).float() for k, v in mapping.items() if k.startswith(prefix)}

        def load(name, *shape):
            return torch.from_numpy(np.fromfile(os.path.join(dump, name + '.bin'), dtype=np.float32).reshape(*shape))

        temb = load('time_text_embed', 1, DIM)
        image = load('patch_embed', 1, -1, DIM)
        text = load('context_with_registers', 1, -1, DIM)
        image_len, text_len = image.shape[1], text.shape[1]
        print(f'image tokens {image_len}, text tokens {text_len}')

        def report(name, ours, ref):
            diff = (ours - ref).abs()
            rel = float(diff.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
            print(f'{name:12s} max|diff| {float(diff.max()):.3e}  max|ref| {float(ref.abs().max()):.3e}  rel rms {rel:.3e}', flush=True)

        for i in range(JOINT):
            if wanted is None or f'joint{i}' in wanted:
                block = AuraFlowJointTransformerBlock(DIM, HEADS, HEAD_DIM)
                block.load_state_dict(weights(f'joint_transformer_blocks.{i}.'))
                ref_text, ref_image = block(image, text, temb)
                report(f'joint{i} img', load(f'joint_block_{i}_image', 1, image_len, DIM), ref_image)
                report(f'joint{i} txt', load(f'joint_block_{i}_text', 1, text_len, DIM), ref_text)
                del block
            image = load(f'joint_block_{i}_image', 1, image_len, DIM)
            text = load(f'joint_block_{i}_text', 1, text_len, DIM)

        combined = torch.cat([text, image], dim=1)
        for i in range(SINGLE):
            if wanted is None or f'single{i}' in wanted:
                block = AuraFlowSingleTransformerBlock(DIM, HEADS, HEAD_DIM)
                block.load_state_dict(weights(f'single_transformer_blocks.{i}.'))
                report(f'single{i}', load(f'single_block_{i}', 1, text_len + image_len, DIM), block(combined, temb))
                del block
            combined = load(f'single_block_{i}', 1, text_len + image_len, DIM)

        if wanted is None or 'final' in wanted:
            final = AuraFlowPreFinalBlock(DIM, DIM)
            norm = f.get_tensor('model.modF.1.weight').float()
            shift, scale = norm.chunk(2, dim=0)
            final.linear.weight.copy_(torch.cat([scale, shift], dim=0))
            normed = final(combined[:, text_len:], temb)
            report('norm_out', load('norm_out', 1, image_len, DIM), normed)
            proj = f.get_tensor('model.final_linear.weight').float()
            report('proj_out', load('proj_out', 1, image_len, -1), normed @ proj.T)


if __name__ == '__main__':
    main()
