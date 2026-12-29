# Grog3D scene meshes

Meta Reality Labs `facebook/grog3d` (arXiv 2612.16782). See [3D status](../Checklists/MODEL_STATUS_3D.md) for coverage of `Grog3DPipeline`
and `Grog3DTexturePipeline`. Header facts below come from restricted reads of `data.pkl` and ZIP metadata.

## Pins and licence

| Item | Revision |
|---|---|
| Code `facebookresearch/grog3d` (GitHub, default branch `main`) | commit `0522624e62ed656937bc6124c1ad338ef4ed14f0` (2026-12-11), the head read on 2026-12-16 |
| Weights `facebook/grog3d` (Hugging Face, not gated, 24.8 GB) | `cd266d849fcde16b141d33b156cf7b60841634c9` |

- Grog3D code and weights: FAIR Noncommercial Research License (`LICENSE`; Hugging Face id `fair-noncommercial-research-license`). The repository
  vendors VGGT-Omega (same licence), TRELLIS.2 (MIT), CuMesh, FlexGEMM, trellis2_cuda (MIT/Apache-2.0) and nvdiffrast (NVIDIA non-commercial);
  the weights repository ships `licenses/DINOv3-LICENSE.md`, `TRELLIS-LICENSE.txt` and `VGGT-Omega-LICENSE.txt`.
- **Non-commercial research use only.** Local testing is fine; the catalog rows and docs say so, and hosting on hartsy.ai is not covered.

## Weights

| File | Size | Notes |
|---|---:|---|
| `vggt_omega_1b_512.pt` | 4.6 GB | 1.144 B parameters, 1411 F32 tensors, torch zip, plain state dict. **New model** |
| `ss_flow.pt`, `geo_flow.pt`, `tex_flow.pt` | 5.4 GB each | 1.350 B parameters each, F32, plain state dicts, strict load. `ss_flow` also stores `rope_phases` (4096 x 64, complex64), a derived buffer that is recomputed |
| `ss_dec_conv3d_16l8_fp16.safetensors` (+json) | 148 MB | sha256 `1c76d4a4...`: **identical** to the TRELLIS.2 / Pixal3D catalog pin |
| `shape_dec_next_dc_f16c32_fp16.safetensors` (+json) | 948 MB | sha256 `e3b718d3...`: **identical** to the pin we have |
| `tex_dec_next_dc_f16c32_fp16.safetensors` (+json) | 948 MB | sha256 `97ea69ad...`: **identical** to the Pixal3D pin |
| `shape_enc_next_dc_f16c32_fp16.safetensors` (+json) | 709 MB | used only for texture: `texture.py` encodes the repaired mesh back to a shape latent that the texture DiT is conditioned on (`ShapeVaeEncoder` exists) |
| `dinov3-vitl16-pretrain-lvd1689m/model.safetensors` | 1.2 GB | sha256 `dcb2e451...`: **identical** to the DINOv3 pin (Hugging Face transformers layout) |

## Pipeline

```
photos (V views, same size, view 0 = reference)
  -> VGGT-Omega @ height 512 (aspect kept, 16 px patches): depth, confidence, cameras, one camera token per view
  -> confident points (conf > 2) in camera 0's frame (optional gravity frame, optional point filters)
  -> cube = padded bound of the confident points (2 % per side)
  -> DINOv3 ViT-L/16 tokens of every view at height 512 (final layer norm only), 5 prefix tokens each
  -> per-voxel packing: farthest-point sampling to 1024 points per voxel, features RGB(3)+confidence(1)+position(3+24)=31
  -> SS flow (dense DiT on 16^3 x 8 latent, 12 Euler steps, CFG 7.5 on [0.6, 1.0], rescale 0.7, t-shift 5)
  -> ss_dec decoder -> 64^3 occupancy -> max-pool 2 -> Geo lattice coords (32^3)
  -> Geo flow (sparse DiT on the occupied cells, 32 latent channels, 12 steps, CFG 7.5, rescale 0.5, t-shift 3)
  -> shape decoder at 512 -> mesh (vertices in [-0.5, 0.5]^3) -> scene frame -> repair (hole fill, remesh, <= 1 M faces)
  -> optional: Tex flow (sparse DiT on the repaired mesh's cells, shape latent concatenated, CFG 3.0 on [0.6, 0.9]) -> PBR decoder -> bake -> GLB
```

Large scenes use N x 1 x N chunking (`chunks.py`, `tile_views.py`): overlapping tiles with their own views; not in the first geometry PR.

## What Grog3D changes in TRELLIS.2

Both flows are TRELLIS.2's own DiTs (`SparseStructureFlowModel`, `SLatFlowModel`: 1536 channels, 30 blocks, 12 heads, MLP ratio 5.3334, QK RMS-norm,
shared adaLN modulation, RoPE) with two additions, both in the checkpoints:

1. **Multi-view image context.** The cross-attention context is the DINOv3 tokens of all V views (1024 channels), each view offset by an embedding of its
   VGGT-Omega camera token (`view_camera.mlp`: 2048 -> 1024, tanh-GELU, 1024 -> 1024), packed without padding. An all-zero view (the CFG null condition)
   gets no offset.
2. **Per-voxel point Perceiver.** Each voxel of the DiT lattice has a query (NeRF-style sinusoidal embedding of its cell centre, 16 frequencies, linear to 1024)
   that cross-attends (4 blocks, 16 heads, `nn.MultiheadAttention` weights, varlen over the voxel's packed points) to `input_projection(points)`.
   Empty voxels are zero. A zero-initialised adapter (`LayerNorm(no affine) -> Linear 1024 -> SiLU -> Linear 1024 -> SiLU -> Linear 1536`, one adapter,
   `point_residual_blocks = 1`) turns the result into a residual added to the tokens before **block 0 only**.

Tex flow is the Geo architecture with `in_channels = 64` (noisy PBR latent concatenated with the standardised shape latent).

## Validation boundaries

Compare the camera tokens and packed per-voxel features separately before testing either flow.
A synthetic attention or sparse-convolution replacement can isolate a stage, but it cannot establish
end-to-end reference agreement. Upstream's 48 GB recommendation assumes all networks are resident.
With staged loads, estimate VGGT global attention over `V × (17 + patches)` tokens (768 patches per
512×384 view) and budget Geo separately by sparse occupancy.
