"""An AuraFlow v0.3 picture from diffusers' own AuraFlowPipeline on the CPU, started from the engine's noise.

    python auraflow_picture_reference.py CHECKPOINT CONDITIONING_DIR INITIAL_LATENT.f32 OUT.png STEPS CFG HEIGHT WIDTH

CONDITIONING_DIR is the output of auraflow_conditioning_reference.py for the prompt and negative (ref_prompt.f32,
ref_negative.f32 and the masks in ref_meta.json): diffusers' own encode_prompt, so the text encoder need not be in memory
with the transformer. INITIAL_LATENT is the engine's starting noise ([1, 4, H/8, W/8] F32, `initial_latent.bin` from
`diagnostics.auraflowDebugDir`), passed as `latents=` so the picture differs from the engine's only by the computation.

The transformer comes from the single-file CHECKPOINT (ComfyUI layout, renamed by diffusers' own converter). Its F8 weights
stay F8 in memory, about 7 GB, and every Linear casts its weight to F32 for its own call, so the arithmetic is F32 as in
the engine's CPU path. The VAE is the checkpoint's own (SDXL layout, scaling factor 0.13025). The scheduler is
FlowMatchEulerDiscreteScheduler with shift 1.73 (fal/AuraFlow-v0.3 scheduler_config.json). Runs in hartsy-ref:auraflow.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from diffusers import AuraFlowPipeline, AuraFlowTransformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers.loaders.single_file_utils import convert_auraflow_transformer_checkpoint_to_diffusers


def f8_linear_forward(module):
    def forward(x):
        bias = None if module.bias is None else module.bias.float()
        return F.linear(x, module.weight.float(), bias)
    return forward


def transformer(f):
    state = {k[len('model.'):]: f.get_tensor(k) for k in f.keys() if k.startswith('model.')}
    state = {k: v if v.dtype == torch.float8_e4m3fn else v.float() for k, v in state.items()}
    converted = convert_auraflow_transformer_checkpoint_to_diffusers(state)
    with torch.device('meta'):
        model = AuraFlowTransformer2DModel(sample_size=64, patch_size=2, in_channels=4, num_mmdit_layers=4,
                                           num_single_dit_layers=32, attention_head_dim=256, num_attention_heads=12,
                                           joint_attention_dim=2048, caption_projection_dim=3072, out_channels=4,
                                           pos_embed_max_size=9216)
    model.load_state_dict(converted, assign=True, strict=True)
    # The pipeline casts embeddings and latents to `transformer.dtype`, which would read the F8 storage type.
    type(model).dtype = property(lambda self: torch.float32)
    # forward() casts the time embedding to the dtype of next(model.parameters()). The patch projection is widened to
    # F32 so that cast can never be F8; the printed dtype below records what it was.
    model.pos_embed.proj.weight = torch.nn.Parameter(model.pos_embed.proj.weight.float(), requires_grad=False)
    if model.pos_embed.proj.bias is not None:
        model.pos_embed.proj.bias = torch.nn.Parameter(model.pos_embed.proj.bias.float(), requires_grad=False)
    print('time embedding cast to', next(model.parameters()).dtype)
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.weight.dtype == torch.float8_e4m3fn:
            module.forward = f8_linear_forward(module)
    return model.eval()


def vae(f):
    state = {k[len('vae.'):]: f.get_tensor(k).float() for k in f.keys() if k.startswith('vae.')}
    model = AutoencoderKL(down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
                          block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=4,
                          sample_size=1024, scaling_factor=0.13025)
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    checkpoint, cond_dir, initial, out_png = sys.argv[1:5]
    steps, cfg, height, width = int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
    torch.set_grad_enabled(False)
    meta = json.load(open(os.path.join(cond_dir, 'ref_meta.json')))

    def embeds(name):
        return torch.from_numpy(np.fromfile(os.path.join(cond_dir, f'ref_{name}.f32'), dtype=np.float32).reshape(1, 256, 2048))

    def mask(name):
        # As encode_prompt returns it: [1, 256 * 2048], the token mask expanded over the hidden size.
        return torch.tensor([meta[name]['mask']], dtype=torch.long)

    with safe_open(checkpoint, 'pt') as f:
        pipe = AuraFlowPipeline(tokenizer=None, text_encoder=None, vae=vae(f), transformer=transformer(f),
                                scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.73))
    latents = torch.from_numpy(np.fromfile(initial, dtype=np.float32).reshape(1, 4, height // 8, width // 8))
    image = pipe(prompt_embeds=embeds('prompt'), prompt_attention_mask=mask('prompt'),
                 negative_prompt_embeds=embeds('negative'), negative_prompt_attention_mask=mask('negative'),
                 latents=latents, num_inference_steps=steps, guidance_scale=cfg, height=height, width=width).images[0]
    image.save(out_png)
    print('saved', out_png)


if __name__ == '__main__':
    main()
