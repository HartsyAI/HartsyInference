"""One AuraFlow denoiser step on a tiny random-weight diffusers AuraFlowTransformer2DModel.

    python auraflow_tiny_denoiser_reference.py CONDITIONING.f32 OUT_DIR
    python auraflow_tiny_denoiser_reference.py --fixture OUT_DIR

With CONDITIONING, a [1, 256, 2048] F32 file (the zeroed Pile-T5-XL states from auraflow_conditioning_reference.py), the
model keeps the real joint_attention_dim 2048 and 8 register tokens, with 1 joint and 1 single block of 2 x 32 heads.
With --fixture it is smaller still (joint_attention_dim 32, a 64-position embedding) and the conditioning is seeded
random [1, 12, 32], small enough to keep in the repository as the engine test fixture. Both write weights.safetensors,
latent.f32 ([1, 4, 16, 16], seeded), out.f32 and meta.json; --fixture also writes conditioning.f32 and BF16 weights.
diffusers takes the timestep as sigma (the pipeline divides by 1000 and Timesteps scales by 1000); the engine takes
sigma * 1000. Runs in hartsy-ref:auraflow.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from diffusers import AuraFlowTransformer2DModel

SIGMA = 0.6
# Small weights keep the step well conditioned.
SCALE = 0.05


def main():
    fixture = sys.argv[1] == '--fixture'
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    context_dim, positions = (32, 64) if fixture else (2048, 256)
    model = AuraFlowTransformer2DModel(sample_size=16, patch_size=2, in_channels=4, num_mmdit_layers=1,
                                       num_single_dit_layers=1, attention_head_dim=32, num_attention_heads=2,
                                       joint_attention_dim=context_dim, caption_projection_dim=64, out_channels=4,
                                       pos_embed_max_size=positions).float().eval()
    with torch.no_grad():
        # Random register tokens and output layers: the released init leaves some at zero, which would hide errors.
        # BF16-representable values: the engine rounds DiT weights to BF16, so both sides run the same numbers.
        for name, p in model.named_parameters():
            # The AdaLN modulation projections (the only parameters named *norm*) near 1, so the blocks are not near
            # identity and the text measurably reaches the image; everything else small.
            base = 1.0 if 'norm' in name else 0.0
            p.copy_((base + torch.randn_like(p) * SCALE).bfloat16().float())
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if fixture:
        state = {k: v.bfloat16() for k, v in state.items()}
    save_file(state, os.path.join(out_dir, 'weights.safetensors'))
    if fixture:
        cond = torch.randn(1, 12, context_dim, generator=torch.Generator().manual_seed(2))
        cond.numpy().tofile(os.path.join(out_dir, 'conditioning.f32'))
    else:
        cond = torch.from_numpy(np.fromfile(sys.argv[1], dtype=np.float32).reshape(1, 256, context_dim))
    latent = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    latent.numpy().tofile(os.path.join(out_dir, 'latent.f32'))
    with torch.no_grad():
        out = model(latent, encoder_hidden_states=cond, timestep=torch.tensor([SIGMA]), return_dict=False)[0]
    out.numpy().tofile(os.path.join(out_dir, 'out.f32'))
    mlp = model.joint_transformer_blocks[0].ff.linear_1.weight.shape[0]
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump({'scale': SCALE, 'sigma': SIGMA, 'engine_timestep': SIGMA * 1000, 'mlp_dim': mlp,
                   'context_dim': context_dim, 'pos_embed_max_size': positions, 'conditioning': list(cond.shape),
                   'shape': list(out.shape)}, f)
    print('out', list(out.shape), 'mlp', mlp, 'abs mean', float(out.abs().mean()))


if __name__ == '__main__':
    main()
