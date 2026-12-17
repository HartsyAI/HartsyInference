"""One AuraFlow denoiser step on a tiny random-weight diffusers AuraFlowTransformer2DModel, fed real conditioning.

    python auraflow_tiny_denoiser_reference.py CONDITIONING.f32 OUT_DIR [--engine-norms]

CONDITIONING is a [1, 256, 2048] F32 file (the zeroed Pile-T5-XL states from auraflow_conditioning_reference.py). The
model keeps the real joint_attention_dim 2048 and 8 register tokens, with 1 joint and 1 single block of 2 x 32 heads,
so the engine's AuraFlowTransformer can load the same weights under the same diffusers names. Writes weights.safetensors,
latent.f32 ([1, 4, 16, 16], seeded), out.f32 and meta.json. diffusers takes the timestep as sigma (the pipeline
divides by 1000 and Timesteps scales by 1000); the engine takes sigma * 1000. Runs in hartsy-ref:auraflow.

--engine-norms also writes out_engine_norms.f32: the same step with the block norms the engine uses today (AdaLN
LayerNorm eps 1e-6 where diffusers has 1e-5, RMSNorm QK-norm where diffusers has a non-affine LayerNorm), so the rest
of the step can be compared exactly while those two differences stay open.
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


class RmsNorm(torch.nn.Module):
    """Non-affine RMSNorm, as the engine's QK-norm."""

    def __init__(self, eps):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)


def use_engine_norms(model):
    for module in list(model.modules()):
        if type(module).__name__ == 'FP32LayerNorm' and not module.elementwise_affine:
            if module.normalized_shape == (model.config.num_attention_heads * model.config.attention_head_dim,):
                module.eps = 1e-6
        for name in ('norm_q', 'norm_k', 'norm_added_q', 'norm_added_k'):
            norm = getattr(module, name, None)
            if norm is not None and not isinstance(norm, RmsNorm):
                setattr(module, name, RmsNorm(norm.eps))


def main():
    conditioning, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    model = AuraFlowTransformer2DModel(sample_size=16, patch_size=2, in_channels=4, num_mmdit_layers=1,
                                       num_single_dit_layers=1, attention_head_dim=32, num_attention_heads=2,
                                       joint_attention_dim=2048, caption_projection_dim=64, out_channels=4,
                                       pos_embed_max_size=256).float().eval()
    with torch.no_grad():
        # Random register tokens and output layers: the released init leaves some at zero, which would hide errors.
        # BF16-representable values: the engine rounds DiT weights to BF16, so both sides run the same numbers.
        for name, p in model.named_parameters():
            # The AdaLN modulation projections (the only parameters named *norm*) near 1, so the blocks are not near
            # identity and the text measurably reaches the image; everything else small.
            base = 1.0 if 'norm' in name else 0.0
            p.copy_((base + torch.randn_like(p) * SCALE).bfloat16().float())
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(out_dir, 'weights.safetensors'))
    cond = torch.from_numpy(np.fromfile(conditioning, dtype=np.float32).reshape(1, 256, 2048))
    latent = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    latent.numpy().tofile(os.path.join(out_dir, 'latent.f32'))
    with torch.no_grad():
        out = model(latent, encoder_hidden_states=cond, timestep=torch.tensor([SIGMA]), return_dict=False)[0]
    out.numpy().tofile(os.path.join(out_dir, 'out.f32'))
    if '--engine-norms' in sys.argv[3:]:
        use_engine_norms(model)
        with torch.no_grad():
            engine_norms = model(latent, encoder_hidden_states=cond, timestep=torch.tensor([SIGMA]), return_dict=False)[0]
        engine_norms.numpy().tofile(os.path.join(out_dir, 'out_engine_norms.f32'))
    mlp = model.joint_transformer_blocks[0].ff.linear_1.weight.shape[0]
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump({'scale': SCALE, 'sigma': SIGMA, 'engine_timestep': SIGMA * 1000, 'mlp_dim': mlp, 'shape': list(out.shape)}, f)
    print('out', list(out.shape), 'mlp', mlp, 'abs mean', float(out.abs().mean()))


if __name__ == '__main__':
    main()
