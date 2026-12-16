"""Reference forward of VGGT-Omega (the vendored copy in facebookresearch/grog3d, third_party/vggt-omega) on the CPU in float32.

Licence: VGGT-Omega and the Grog3D code it ships in are released for non-commercial research only (FAIR Noncommercial Research License). This script is a research
tool for checking the engine against them; nothing it produces is for a hosted service.

Runs the upstream modules unchanged (no flash-attn or xformers is involved: the attention is torch's scaled_dot_product_attention), calling the
aggregator and the two heads the way `VGGTOmega.forward` does, but without its CUDA autocast, so the numbers are the float32 contract.

  python -I vggt_omega_reference.py tiny  <upstream dir> <out.safetensors> [seed]
  python -I vggt_omega_reference.py real  <upstream dir> <checkpoint.pt> <out.safetensors> <image> [<image> ...]

<upstream dir> holds the `vggt_omega` package (grog3d/third_party/vggt-omega). `tiny` builds the same modules at a small width and depth with random
weights (a unit-test fixture: the weights are saved under the checkpoint's own key names, next to the inputs and every tapped tensor); `real`
loads the released `vggt_omega_1b_512.pt` and runs it on the given photos resized to 512 tall like grog3d does. The checkpoint is read with
`torch.load(weights_only=True)`, which refuses everything but tensors.

Saved tensors: `in.images` (V, 3, H, W); `ref.patch_embed` (V, P, D); `ref.frame{i}` / `ref.inter{i}` (blocks 0..n); `ref.tap{layer}` (V, T, 2D)
for every cached layer; `ref.pose_enc` (V, 9); `ref.camera_token` (V, 2D); `ref.depth` (V, H, W); `ref.depth_conf` (V, H, W);
`ref.dense_project{i}` and `ref.dense_fused`.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

mode, upstream, *rest = sys.argv[1:]
sys.path.insert(0, upstream)
torch.set_grad_enabled(False)
from vggt_omega.models import aggregator as agg_module  # noqa: E402
from vggt_omega.models.heads import CameraHead, DenseHead  # noqa: E402
from vggt_omega.models.layers.vision_transformer import DinoVisionTransformer  # noqa: E402
from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: E402


def tiny_config(embed_dim=128, depth=4):
    # head width 64 like the released model, two heads; one ViT block and a camera trunk of two keep the fixture small
    return dict(embed_dim=embed_dim, depth=depth, vit_depth=1, heads=2, registers=3, register_blocks=[1], taps=(0, 1, 2, 3),
                features=8, out_channels=[4, 8, 8, 8], camera_depth=2)


def build(config, cuda_free=True):
    embed_dim = config["embed_dim"]

    def tiny_patch_embed(patch_size, embed_dim):
        model = DinoVisionTransformer(
            img_size=224, patch_size=patch_size, in_chans=3, pos_embed_rope_base=100, pos_embed_rope_normalize_coords="max",
            pos_embed_rope_dtype="fp32", embed_dim=embed_dim, depth=config["vit_depth"], num_heads=config["heads"], ffn_ratio=4,
            qkv_bias=True, drop_path_rate=0.0, layerscale_init=1.0e-5, norm_layer="layernormbf16", ffn_layer="mlp", ffn_bias=True,
            proj_bias=True, n_storage_tokens=4, mask_k_bias=True)
        model.init_weights()
        return model

    original = agg_module._build_patch_embed
    agg_module._build_patch_embed = tiny_patch_embed
    try:
        aggregator = agg_module.Aggregator(
            patch_size=16, embed_dim=embed_dim, depth=config["depth"], num_heads=config["heads"], num_register_tokens=config["registers"],
            register_attention_block_indices=config["register_blocks"], cached_layer_indices=config["taps"])
    finally:
        agg_module._build_patch_embed = original
    if config.get("aggregator_only"):
        return aggregator, None, None
    camera = CameraHead(dim_in=2 * embed_dim)
    if config.get("camera_depth"):
        camera.trunk = torch.nn.ModuleList(list(camera.trunk)[:config["camera_depth"]])
    dense = DenseHead(dim_in=2 * embed_dim, patch_size=16, features=config["features"], out_channels=config["out_channels"],
                      intermediate_layer_idx=list(config["taps"]))
    return aggregator, camera, dense


def randomize(model, generator, zero_masks):
    """Random weights that keep activations finite, with the released file's constants: the key-bias masks of the aggregator (ViT, frame and inter-frame
    blocks) are all zero, so those blocks run without any q, k or v bias although the biases are stored; the camera trunk's masks are 1/0/1; the ViT's rope periods
    are rounded to bfloat16 (a buffer the file stores) and the aggregator's are float32."""
    for name, p in model.named_parameters():
        if p.dim() >= 2:
            fan_in = p.shape[1] * (p[0, 0].numel() if p.dim() > 2 else 1)
            p.copy_(torch.randn(p.shape, generator=generator) / np.sqrt(fan_in))
        elif name.endswith("gamma"):
            p.copy_(0.5 + 0.1 * torch.randn(p.shape, generator=generator))
        elif name.endswith("norm.weight") or "norm1.weight" in name or "norm2.weight" in name or name.endswith("_norm.weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
        else:
            p.copy_(0.1 * torch.randn(p.shape, generator=generator))
    for name, b in model.named_buffers():
        if name.endswith("bias_mask"):
            n = b.numel() // 3
            if zero_masks:
                b.zero_()
            else:
                b.copy_(torch.cat([torch.ones(n), torch.zeros(n), torch.ones(n)]))  # q and v biases kept, the key bias masked
        elif name.endswith("patch_embed.rope_embed.periods"):
            b.copy_(b.to(torch.bfloat16).float())


def forward(aggregator, camera, dense, images, taps):
    """The two stages of VGGTOmega.forward in float32. images: (1, V, 3, H, W) in [0, 1]."""
    out = {}
    hooks = []

    def keep(name):
        def hook(_module, _inputs, output):
            out[name] = (output["x_norm_patchtokens"] if isinstance(output, dict) else output).detach().clone()
        return hook

    hooks.append(aggregator.patch_embed.register_forward_hook(keep("ref.patch_embed")))
    for i in range(min(len(aggregator.frame_blocks), taps)):
        hooks.append(aggregator.frame_blocks[i].register_forward_hook(keep(f"ref.frame{i}")))
        hooks.append(aggregator.inter_frame_blocks[i].register_forward_hook(keep(f"ref.inter{i}")))
    if dense is not None:
        hooks.append(dense.projects[0].register_forward_hook(keep("ref.dense_project0")))
        hooks.append(dense.scratch.refinenet1.register_forward_hook(keep("ref.dense_fused")))
    t0 = time.perf_counter()
    aggregated, start = aggregator(images)
    t1 = time.perf_counter()
    for i, tokens in enumerate(aggregated):
        if tokens is not None:
            out[f"ref.tap{i}"] = tokens[0].clone()
    if camera is None:
        for h in hooks:
            h.remove()
        print(f"aggregator {t1 - t0:.2f} s")
        return out
    final = aggregated[-1]
    pose = camera(aggregated, patch_token_start=start)
    depth, conf = dense(aggregated, images=images, patch_token_start=start, frames_chunk_size=None)
    t2 = time.perf_counter()
    for h in hooks:
        h.remove()
    out["ref.pose_enc"] = pose[0].clone()
    out["ref.camera_token"] = final[0, :, 0].clone()
    out["ref.depth"] = depth[0, ..., 0].clone()
    out["ref.depth_conf"] = conf[0].clone()
    extrinsics, intrinsics = encoding_to_camera(pose, images.shape[-2:])
    out["ref.extrinsics"] = extrinsics[0].clone()
    out["ref.intrinsics"] = intrinsics[0].clone()
    print(f"aggregator {t1 - t0:.2f} s, heads {t2 - t1:.2f} s")
    return out


def main():
    if mode == "tiny":
        out_path = rest[0]
        seed = int(rest[1]) if len(rest) > 1 else 7
        config = tiny_config()
        config["aggregator_only"] = False
        aggregator, camera, dense = build(config)
        gen = torch.Generator().manual_seed(seed)
        for module in (aggregator, camera, dense):
            if module is not None:
                randomize(module, gen, zero_masks=module is aggregator)
                module.eval()
        # a 2-view scene of 3 x 4 patches (48 x 64 pixels), the second view a shifted copy of a smooth random field plus noise
        h, w = 48, 64
        base = torch.rand(1, 3, h // 8, w // 8, generator=gen)
        view0 = torch.nn.functional.interpolate(base, size=(h, w), mode="bilinear", align_corners=False)
        view1 = torch.roll(view0, shifts=(3, 5), dims=(2, 3)) + 0.05 * torch.rand(1, 3, h, w, generator=gen)
        images = torch.cat([view0, view1]).clamp(0, 1)[None]
        taps = 2
        result = forward(aggregator, camera, dense, images, taps)
        weights = {f"aggregator.{k}": v for k, v in aggregator.state_dict().items()}
        if camera is not None:
            weights.update({f"camera_head.{k}": v for k, v in camera.state_dict().items()})
            weights.update({f"dense_head.{k}": v for k, v in dense.state_dict().items()})
        result["in.images"] = images[0]
        result.update(weights)
    else:
        checkpoint, out_path, *image_paths = rest
        from PIL import Image
        config = dict(embed_dim=1024, depth=24, vit_depth=24, heads=16, registers=16, register_blocks=[2, 6, 9, 14, 20], taps=(4, 11, 17, 23),
                      features=256, out_channels=[256, 512, 1024, 1024])
        aggregator, camera, dense = build(config)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        agg_state = {k[len("aggregator."):]: v for k, v in state.items() if k.startswith("aggregator.")}
        print("aggregator", aggregator.load_state_dict(agg_state, strict=True))
        print("camera_head", camera.load_state_dict({k[len("camera_head."):]: v for k, v in state.items() if k.startswith("camera_head.")}, strict=True))
        print("dense_head", dense.load_state_dict({k[len("dense_head."):]: v for k, v in state.items() if k.startswith("dense_head.")}, strict=True))
        for module in (aggregator, camera, dense):
            module.eval()
        pixels = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in image_paths])
        pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2)
        height = 512
        width = max(16, round(height * pixels.shape[3] / pixels.shape[2] / 16) * 16)
        images = torch.nn.functional.interpolate(pixels, size=(height, width), mode="bilinear", antialias=True, align_corners=False)[None]
        result = forward(aggregator, camera, dense, images, 2)
        result["in.images"] = images[0]
    save_file({k: v.contiguous().float() for k, v in result.items()}, out_path)
    print("saved", out_path, len(result), "tensors")


main()
