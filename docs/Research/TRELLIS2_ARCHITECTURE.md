# TRELLIS.2 image to mesh

For measured coverage see [3D status](../Checklists/MODEL_STATUS_3D.md). For the CPU oracle see
[stage parity](../../tests/python-reference/trellis2_stage_parity/README.md).

## Pins

| Item | Revision |
|---|---|
| Upstream code `microsoft/TRELLIS.2` | commit `75fbf0183001ed9876c8dbb35de6b68552ee08bd` (2026-06-05); every file below was read at this commit |
| Weights `microsoft/TRELLIS.2-4B` | `af44b45f2e35a493886929c6d786e563ec68364d` (MIT, not gated) |
| Structure decoder `microsoft/TRELLIS-image-large` | `25e0d31ffbebe4b5a97464dd851910efc3002d96` (MIT, not gated) |
| DINOv3 `facebook/dinov3-vitl16-pretrain-lvd1689m` | `ea8dc2863c51be0a264bab82070e3e8836b02d51` (DINOv3 License, gated) |
| RMBG-2.0 `briaai/RMBG-2.0` | `2fd7b4b0f2393ddb39a267fb62df6c010928a6c6` (CC BY-NC 4.0, gated; not used here) |

Source files read: `trellis2/models/{sparse_structure_flow,structured_latent_flow}.py`, `models/sc_vaes/{fdg_vae,sparse_unet_vae}.py`,
`modules/transformer/{blocks,modulated}.py`, `modules/attention/{modules,rope,full_attn}.py`, `modules/sparse/attention/{modules,rope}.py`,
`modules/sparse/transformer/modulated.py`, `modules/sparse/basic.py`, `modules/image_feature_extractor.py`,
`pipelines/trellis2_image_to_3d.py`, `pipelines/samplers/*`, `pipelines/rembg/BiRefNet.py`, `o-voxel/o_voxel/postprocess.py`.
Texture sampling and baking also read `JeffreyXiang/FlexGEMM` commit `6dd94a859c26ee8246888502eada3dd8ad85532e`
(`flex_gemm/kernels/cuda/grid_sample/grid_sample.cu`, `flex_gemm/ops/grid_sample/*`).

## Licences (from the sources read; not legal advice)

- TRELLIS.2 code and weights, TRELLIS-image-large: MIT.
- DINOv3: Meta DINOv3 License (custom; gated, manual approval). Non-exclusive, royalty-free; trade-control and end-use limits; no
  non-commercial clause was found in the text read.
- RMBG-2.0: CC BY-NC 4.0 (gated). Not used; upstream uses it for background removal.
- BiRefNet-matting (the stand-in matter): MIT per Hugging Face metadata.
- nvdiffrast and nvdiffrec (upstream texture baking): NVIDIA Source Code License, research and non-commercial. Not used in this port.
- CuMesh, flex_gemm, o-voxel: MIT.

## Flow block, from source

`ModulatedTransformerCrossBlock` (dense) and `ModulatedSparseTransformerCrossBlock` (sparse) are the same computation:

- Shared modulation: the model computes `adaLN_modulation(t_emb) = Linear(SiLU(.))`, 6C wide. Each block adds its own `modulation`
  parameter `[6C]` and chunks the sum into shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp.
- `norm1` and `norm3` have no affine parameters (eps 1e-6); `norm2` (before the cross-attention) is affine, eps 1e-6.
- Self-attention input `norm1(x) * (1 + scale_msa) + shift_msa`; output gated by `gate_msa`. Cross-attention has no gate and no
  modulation. The MLP input is `norm3(x) * (1 + scale_mlp) + shift_mlp`, output gated by `gate_mlp`.
- QK RMS norm is `F.normalize(x) * gamma * sqrt(head_dim)` with `gamma [heads, head_dim]`, on self- and cross-attention (cross-attention
  has no RoPE). The MLP is `Linear, GELU(tanh), Linear`, hidden `int(1536 * 5.3334) = 8192`.
- Timestep: sinusoidal embedding of `1000 t`, 256 wide, cosines then sines, max period 10000, `Linear, SiLU, Linear`.
- Final: `F.layer_norm` (eps 1e-5, no affine) then `out_layer`.
- RoPE: `freq_dim = head_dim // 2 // 3 = 21`; `phases = outer(coord, 1 / 10000^(i / 21))` for x, y, z concatenated (63 phases) and padded to 64
  with a zero phase; complex multiplication over adjacent channel pairs `(2j, 2j + 1)`. The 2 trailing channels pass through.
  The dense flow's tokens are the `[C, 16, 16, 16]` grid flattened x-major; the sparse flow reads each voxel's integer coordinates, not
  scaled by the grid, so the 1024 flow serves a 96 grid unchanged.
- The checkpoint holds 640 tensors per flow (10 model-level, 21 per block), all BF16; `Trellis2FlowKeyMap` lists them and the loader
  rejects missing, extra and mis-shaped tensors.

## Sampler, from source

`FlowEulerGuidanceIntervalSampler`: `t = linspace(1, 0, steps + 1)`, `t = rescale_t t / (1 + (rescale_t - 1) t)`, the model gets `1000 t`,
`x -= (t - t_prev) v`. Inside `[low, high]` the prediction is `s pos + (1 - s) neg` (strength exactly 1 skips the second call, exactly 0
uses the negative only). With `guidance_rescale r > 0`: `x0 = (1 - sigma_min) x - (sigma_min + (1 - sigma_min) t) pred` for the conditional and
the guided prediction, the guided `x0` is scaled by `std(x0_pos) / std(x0_cfg)` over all elements, blended with weight `r`, and converted back.
Upstream's sparse path computes a population std and its dense path an unbiased one; the ratio is the same, and the port uses one.

## Texture path

Read from source at the pins above. Each of the 512 and 1024 flows has a texture twin; the shape flows are unchanged.

| Item | Value |
|---|---|
| Texture flows | `slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16`: `SLatFlowModel`, grid 32 / 64, 64 input channels, 32 output, otherwise the shape flow's architecture (width 1536, 30 blocks, 12 heads, `mlp_ratio` 5.3334) |
| Input | `sparse_cat([x_t, concat_cond], dim=-1)` at every call: 32 noise channels then the 32 shape-latent channels |
| `concat_cond` | the sampled shape latent re-normalized: `(shape_slat - shape_mean) / shape_std`; the noise is `randn` over the same coordinates |
| Conditioning | the 512 type uses the 512-token DINOv3 conditioning with the 512 texture flow; both cascades use the 1024-token conditioning with the 1024 texture flow, over the fine shape latent's voxels. There is no 1536 texture flow |
| Sampler | `FlowEulerGuidanceIntervalSampler`, 12 steps, strength 1.0 (one conditional pass; the interval is never used), rescale 0.0, interval [0.6, 0.9], `rescale_t` 3.0, `sigma_min` 1e-5 |
| Output | `slat * tex_std + tex_mean` with `tex_slat_normalization` from `pipeline.json` (32 values each) |
| Decoder | `tex_dec_next_dc_f16c32_fp16`: `SparseUnetVaeDecoder`, the shape decoder's body (channels 1024-512-256-128-64, blocks 4-16-8-4-0), `out_channels` 6, `pred_subdiv` false, so no `to_subdiv` weights |
| Guidance | each `SparseResBlockC2S3d` takes `subdiv = guide_subs[i]` from the shape decode's `return_subs` and keeps the children whose logit is `> 0`; `ShapeVaeSubdivisions` records those logits per level, and a guide from other coordinates is rejected |
| Head | `F.layer_norm` (eps 1e-5), `output_layer`, then `* 0.5 + 0.5`; channels base color 0..2, metallic 3, roughness 4, alpha 5 |
| Volume | `MeshWithVoxel(origin = -0.5, voxel_size = 1 / resolution, coords = voxel coords, attrs = decoded features)` |

`hartsy 3d <image.png> -m trellis2 --texture [--texture-size N]` opts into PBR.
Match the 512 or cascade flow, JSON sidecar and decoder beside the shape files.
The CUDA trilinear sampler uses `floor(q−0.5)` and normalizes occupied neighbours by
`max(w_sum,1e-12)`. Torch's integer truncation differs near minimum faces.
Keep voxels and bake in the Z-up unit cube until GLB export.

| File | Size | sha256 |
  |---|---|---|
  | `ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors` | 2,584,672,728 | `8371aa1c5d13be79dcd5ddfd2cf3835e902e204dc34427169a1c702828e1a94d` |
  | `ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors` | 2,584,672,728 | `580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686` |
  | `ckpts/tex_dec_next_dc_f16c32_fp16.safetensors` | 948,458,812 | `97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c` |

  Each flow has a small `.json` sidecar next to it (the 1024 flow is required for the cascades, the 512 flow only for `--grid 512`).
  `Trellis2ModelFiles` finds them beside the shape flows; without them `GenerateTextured` fails before any stage runs.

### Real-weight run (RTX 3060 12 GB, CUDA, seed 1, 2026-11-11)

Header check: the 512 and 1024 texture flows (640 BF16 tensors each, in 64, out 32) and the texture decoder (no `to_subdiv` keys) match
`Trellis2FlowKeyMap` and `ShapeVaeKeyMap.Decoder(ShapeVaeDecoderConfig.Texture)` exactly (`Trellis2RealWeightsTests`). Files were fetched from
`microsoft/TRELLIS.2-4B` at the pin, sizes and sha256 as in the table above, sidecars by size (458, 458, 705 bytes).

A real example image (a marble bust, 1052 px RGBA) and a flat synthetic mug, full 12-step samplers, `--texture`, default 2048 texels and
1,000,000 faces. Stage times come from the progress stamps of one process per run; peak VRAM is the card's `memory.used`, which includes about
1.3 to 1.8 GB held by other processes.

| Stage | `--grid 512` bust | `--grid 1024` bust (cascade) |
|---|---|---|
| conditioning and structure flow | 190 s (cold file cache; 60 s warm) | 71 s |
| coarse shape flow (12 steps) | 28 s | 29 s |
| upsample, fine conditioning and fine shape flow (12 steps, 10,955 tokens) | | 227 s |
| shape decode and meshing | | 23 s |
| texture flow (12 steps, one pass each) | 23 s | 133 s |
| texture decode (guided) | 7 s | 27 s |
| decimate, unwrap, bake, inpaint (CPU) | 21 to 29 s | 46 to 54 s |
| total | 269 s (140 s warm) | 564 s |
| peak VRAM (whole card) | 7.7 to 11.8 GB (see note) | 9.3 GB |

The 512 peak of 11.8 GB belongs to the run that also had other processes resident; the whole-card figure includes about 1.3 to 1.8 GB that is
not ours, and the two 512 runs (7.7 GB and 11.8 GB) differ by what else held the card.

## Comparison boundaries

Use saved noise across implementations. The same seed can produce different latents.
Upstream flow weights run in BF16 and the VAE in FP16. Distinguish precision error from
sampler or sparse-kernel layout errors. With no alpha, BiRefNet-matting replaces RMBG-2.0.
See [post-processing](MESH_POSTPROCESS.md) for winding, holes, UVs and texture baking.
Stage checks on a 512 bust do not cover the complete texture sampler or all cascades.
