# SAM 3D Objects

Use `hartsy 3d image.png --mask mask.png -m sam3d-objects` for splats, or add `--mesh` for GLB.
The object pose comes from the generator. The optional upstream layout optimizer is outside the port.
[3D status](../Checklists/MODEL_STATUS_3D.md) tracks product support.

## Pins (source snapshot, 2026-11-11)

| Item | Revision |
|---|---|
| Upstream code `facebookresearch/sam-3d-objects` | commit `f91db411c50efee93d8db7aeb323885650f6f722` (2026-06-02, "SA-3DAO Release - README Update (#190)"); every source file below was read at this commit |
| Weights and configs `facebook/sam-3d-objects` | revision `2e73555018d2741ccd486e56c24fac41155a1dc6` (last modified 2026-06-12), `gated: manual`, tag `license:other`. The unauthenticated file listing (names, sizes, LFS sha256 and git blob ids) was read directly; the seven text files were read from the mirror below |
| Config mirror `jetjodh/sam-3d-objects` | revision `f29e43c1`, ungated. `LICENSE` and the six YAMLs have the same git blob ids as Meta's listing (so identical bytes); its six `.ckpt` files also list the same sizes and LFS sha256 as Meta's. |
| MoGe (pointmap model) | code pinned by `requirements.txt` at `microsoft/MoGe@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b`; `pipeline.yaml` loads `Ruicheng/moge-vitl` through `moge.model.v1.MoGeModel.from_pretrained`; that repository's licence and files were not read |

## Licence (from the text of `LICENSE`, "SAM License", last updated 2025-11-19; not legal advice)

- **Grant (1.a):** non-exclusive, worldwide, non-transferable, royalty-free, limited licence to use, reproduce, distribute, copy, create
  derivative works of and modify the SAM Materials (documentation, model code, weights, inference, training and fine-tuning code). There is
  **no non-commercial clause and no field-of-use limit other than 1.b.v**. The text carries no territory carve-out beyond "worldwide".
- **Patent grant (1.a.i):** terminates if you sue anyone alleging the materials infringe a patent. The paragraph refers to "the Work" and to
  "SAM 3 Materials", wording carried over from the SAM 3 licence; it reads as a template artefact and the text is taken as written.
- **Redistribution (1.b.i):** any distribution of the materials *or derivative works* must be under this Agreement and ship a copy of it.
  A repacked checkpoint (for example safetensors) therefore needs the `LICENSE` file beside it.
- **Research publication (1.b.ii):** work submitted for publication that uses the materials must acknowledge them.
- **Compliance (1.b.iii):** applicable law, including trade-control, privacy and data-protection law.
- **No reverse engineering (1.b.iv):** "will not involve or encourage others to reverse engineer, decompile or discover the underlying
  components". The public source is not covered by that wording in any obvious way, but a clean reimplementation should be built from the
  public Python only and must not probe the weights for undocumented structure beyond loading them.
- **Trade controls (1.b.v):** the licensee must not be the target of Trade Controls (sanctions, export and import controls of the US, UN, EU
  and UK); no use "for any activities subject to" ITAR; no end uses "prohibited by Trade Controls, including those related to military or
  warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons". The end-use list
  binds every downstream user of an app that ships this model, so it belongs in any user-facing model card or download prompt.
- **Warranty and liability (2, 3, 4):** as is; the disclaimer covers "any output and results".
- **Ownership (5.a):** you own your derivative works and modifications, subject to Meta's ownership of the materials. The text says nothing
  explicit about who owns generated outputs: unresolved, do not state it either way.
- **Litigation and indemnity (5.b):** suing Meta over the materials or outputs ends your licence; you indemnify Meta against third-party
  claims arising from your use or distribution.
- **Term (6):** ends on breach; then delete and stop using the materials (3, 4 and 7 survive).
- **Law (7):** California law, California courts. **Changes (8):** Meta may amend the Agreement and continued use is acceptance.

**Access terms outside the licence text.** The Hugging Face repository is `gated: manual`: the access form asks for first and last name,
date of birth, country, affiliation, job title, IP-derived geolocation, and acceptance of the licence and Meta's privacy policy.
`doc/setup.md` adds that the weights are "available via HuggingFace globally, **except** in comprehensively sanctioned jurisdictions", and
that requests from there are rejected. Approval is per Hugging Face account and is Meta's decision, not ours.

**Licences of other code in the upstream tree** (headers read):

| File or dependency | Licence found | Consequence for this port |
|---|---|---|
| `sam3d_objects/**` (most files) | "Copyright Meta Platforms", under the SAM License | the architecture is implemented from this source |
| `representations/gaussian/gaussian_model.py` | Meta header only | the activation formulas (see below) may be ported |
| `renderers/gaussian_render.py`, `representations/gaussian/general_utils.py` | Inria GRAPHDECO header: "free for non-commercial, research and evaluation use" | **do not port these files**; the repository has no splat rasteriser (see [MODEL_STATUS_3D.md](../Checklists/MODEL_STATUS_3D.md)) and any future one must come from the published method, not this code |
| `representations/mesh/flexicubes/flexicubes.py` | Apache-2.0, NVIDIA | portable with attribution; the tables come from `nv-tlabs/FlexiCubes` `tables.py` at `4cc7d6c3` (Apache-2.0, copyright 2025 NVIDIA, licence text carried in `Models/Sam3dObjects/`) |
| MoGe, DINOv2 (via `torch.hub`), spconv, kaolin, gsplat, pytorch3d, nvdiffrast | not read | check each before port; unverified |

## Checkpoint identities

Official listing. Use the restricted `SamCheckpoint` reader for Lightning files.

| File | Size | sha256 | Needed for |
|---|---|---|---|
| `checkpoints/pipeline.yaml` | 3,548 | (not LFS) | read; every pipeline-level value |
| `checkpoints/ss_generator.yaml` | 5,076 | (not LFS) | read; structure generator and condition-embedder config |
| `checkpoints/ss_generator.ckpt` | 6,690,136,964 | `225f40479e4cff4f39d6fa14c55be3abad1475bf55b61af3bec1e19ed2f6c146` | structure generator + condition embedders |
| `checkpoints/slat_generator.yaml` | 1,986 | (not LFS) | read; SLAT flow config |
| `checkpoints/slat_generator.ckpt` | 4,906,537,684 | `91529bde8e7daa12d09618a66c319e3a5a6398db6b23b958cedcb1c3f28faabb` | SLAT flow + its condition embedder |
| `checkpoints/ss_decoder.yaml` / `.ckpt` | 244 / 147,609,242 | `6dac1cd7b7fda5a38e0614fadae441f1794f80e39ea2981f1ac8aff0a7e99340` | occupancy decoder |
| `checkpoints/slat_decoder_gs.yaml` / `.ckpt` | 576 / 171,476,155 | `f8077c36a06eaf890dd93cda1937411f793dea1eb80b3dd9329f2038ba84a111` | Gaussian decoder (the default output) |
| `checkpoints/slat_decoder_mesh.yaml` / `.ckpt` | 300 / 363,726,862 | `85907b37b67d8ce5b099a96629bdcfbd873eb407dee6b3aa9a75deb15038db33` | mesh decoder (second pass; `slat_decoder_mesh.pt` is a 363,728,714-byte duplicate, skip it) |
| `LICENSE` | 8,204 | (not LFS) | ship with any repack |

| File | Tensors | dtype | Key layout |
|---|---|---|---|
| `ss_generator.ckpt` | 1741 | all F32 | envelope `state_dict.`, then `_base_models.generator.reverse_fn.backbone.` (the flow: 945 tensors), `_base_models.condition_embedder.` (722) and `_base_models.decoder.` (the occupancy decoder, bundled; `ss_decoder.ckpt` has the same layout; the two were not compared tensor by tensor) |
| `slat_generator.ckpt` | 1225 | all F32 | same envelope: `generator.reverse_fn.backbone.` (526) and `condition_embedder.` (699: two DINO towers plus `idx_emb` and two `projection_nets`; no pointmap embedder) |
| `ss_decoder.ckpt` | 74 | 38 F32 (norms), 36 F16 (convolutions) | no envelope, no prefix: `input_layer`, `middle_block.i`, `blocks.i`, `out_layer.{0,2}` |
| `slat_decoder_gs.ckpt` | 101 | 5 F32, 96 F16 | no envelope, no prefix: `blocks.i.{attn,mlp,...}` |

- Structure flow keys equal what `SamMotBlock`, `SamLatentProjection` and `SamTimestepEmbedder` read (streams `shape` and `6drotation_normalized`, `latent_mapping.{name}.pos_emb` of `[4096, 1024]` for the shape grid and `[1, 1024]` per pose latent, `d_embedder`, per-head `gamma` `[16, 64]`, `adaLN_modulation` per block so `share_mod` is false). `SamMotFlow`, `SamEmbedderFuser` (hidden 2816, `idx_emb` `[3, 1024]`) and `SamPointPatchEmbed` (under `condition_embedder.module_list.2.`) construct from the real tensors with the released configs, which checks every key and shape they read.
- The condition embedders sit under `condition_embedder.module_list.{0,1}.backbone.` (the two DINOv2-L towers, F32, `torch.hub` names with `ls1`/`ls2` layer scale, registers, `pos_embed` `[1, 1370, 1024]`) and `module_list.2.` (the pointmap embedder). The DINO weights are therefore in the checkpoint and need no `torch.hub` fetch.
- The SLAT flow keys (`input_layer`, `input_blocks.i`, `blocks.i`, `out_blocks.i`, `out_layer`, `t_embedder`; spconv convolutions `[out, 3, 3, 3, in]`; no `d_embedder`, no position-embedder weights) load into the existing `Trellis/SlatFlowModel`; `Trellis/SparseStructureDecoder` and `Trellis/SlatGaussianDecoder` load `ss_decoder.ckpt` and `slat_decoder_gs.ckpt` without a key map. This shows the keys are present; it does not show the outputs agree.
- A conversion to safetensors should keep or drop the envelope and prefixes (`SamCheckpointKeys` accepts both); the generators are F32 and the decoders mixed, so only the decoders need widening before an F32-only module reads them.

### The safetensors set (`apozz/sam-3d-objects-safetensors`, revision `cbb995af`, fetched 2026-11-11)

| File | Bytes | sha256 | Tensors, dtypes |
|---|---|---|---|
| `ss_generator.safetensors` | 6,689,521,984 | `9f0fd0a7e288eadf7e51b6ead30f70aea0cd2ac4fe4160ee1deb412916bcfa0d` | 1741, F32 |
| `slat_generator.safetensors` | 4,906,129,160 | `ee0c1601f3259f61cb22030bad839a3fe30a95b5f78bc9451babdbd8836fd06d` | 1225, F32 |
| `ss_decoder.safetensors` | 147,591,972 | `f192156b047dc467f82f8efa851157c32ad9d7a008f01bc92c846f5ef0a4293f` | 74, 38 F32 + 36 F16 |
| `slat_decoder_gs.safetensors` | 171,450,952 | `48a3dc3271f56efe9c8b1e601d0350d9ab7914fec0e635048682aa8f7c9e86be` | 101, 5 F32 + 96 F16 |
| `slat_decoder_mesh.safetensors` | 363,718,540 | `51f27a1c7a7892eff9576cf73bb888a255d4a184a76a9bfd9675f0d9ba464f5a` | 120, F32 |
| `dinov2_vitl14_reg.safetensors` | 1,217,523,408 | `30e20dce587ad621a8dfc20e4ed66198d2998974928d44f06a6baf7732503dcc` | 344, F32 |
| `moge_vitl.safetensors` | 1,256,740,032 | `dbdf89d1f7651b9213a507923b4f100fed87489bb7425fda7f7d430bcb31d8a9` | 421, F32 |

Compared against Meta's `.ckpt` files (the four above that exist locally, loaded through `SamCheckpoint`, nothing executed): every tensor of `ss_generator`, `slat_generator`, `ss_decoder` and `slat_decoder_gs` is present with the same shape and dtype and **byte-identical contents** (3141 tensors). The generators drop the Lightning envelope (`state_dict._base_models.`), the decoders keep their unprefixed names. `dinov2_vitl14_reg.safetensors` is byte-identical to **both** DINO towers bundled in `ss_generator.ckpt` (`condition_embedder.module_list.{0,1}.backbone.`, 344 tensors each), so the two towers hold the same weights. This shows the conversion is lossless for those files; it says nothing about whether the C# forward matches upstream.

Not compared with a Meta file: `slat_decoder_mesh.safetensors` (the `.ckpt` was not fetched; header names match the `blocks.i.attn`, `blocks.i.mlp`, `input_layer`, `out_layer` and `upsample.i` layout of the YAML's 12 swin blocks at width 768) and `moge_vitl.safetensors` (backbone plus a multi-scale head, with `image_mean` and `image_std`; its licence is not recorded yet).

## Constants and rules read from the source

### Time, sampler and guidance (`flow_matching/model.py`, `classifier_free_guidance.py`, `shortcut/model.py`, `inference_pipeline.py`)

- Interpolant `x_t = (1 - (1 - sigma_min) t) x0 + t x1` with `x0` noise and `t = 1` the data; `sigma_min` default 0 (rectified flow). The
  velocity target is `x1 - (1 - sigma_min) x0`. Inference integrates `t` from 0 to 1, the opposite of TRELLIS.2's `1 to 0`.
- Schedule: `t = linspace(0, 1, steps + 1)`, then if `rescale_t`: `t = t / (1 + (rescale_t - 1)(1 - t))`. The model receives `1000 t`
  (`time_scale` 1000). Solver `euler` (`x += v dt`); `midpoint`, `rk4` and an `sde` solver exist and are not used by the pipeline defaults
  (the `sde` code references an undefined `variance` and is unusable as published).
- Values that run: see "Configs read" (structure: 25 steps, `rescale_t` 3, strength 7; SLAT: 25 steps, `rescale_t` 1, strength 1; interval [0, 500]
  for both; `dtype` float16). The public `Inference` wrapper passes `stage1_inference_steps=None`, so the constructor values stand.
- CFG: `(1 + s) y_cond - s y_uncond`, applied by a pytree map to **every tensor of the latent dict** with the same scalar strength, so the four pose
  latents are guided as well as `shape`. The strength applies only while `interval[0] <= t <= interval[1]` with `t` the **scaled** time (0 to 1000);
  outside it only the conditional pass runs. Structure, `rescale_t` 3: `t = 500` is reached at `u = 0.75` of the uniform grid, so guidance covers the
  first 19 of 25 steps (`u = k / 25`, `k = 0 .. 18`). SLAT, `rescale_t` 1: scaled `t = 40 k`, so `k = 0 .. 12`, 13 steps.
- The unconditional branch is `unconditional_handling = "add_flag"`: the backbone receives `cfg=True`. Both generator YAMLs set `force_zeros_cond: true`, and both wrappers
  (`mot_sparse_structure_flow.py`, `structured_latent_flow.py`) then compute the fused condition tokens as usual and multiply the whole tensor by
  zero, so the unconditional pass is "all condition tokens zero", cross-attention keys and values included; the embedders still run.
- Pointmap guidance (`PointmapCFG`: `y_cond + s_pm (y_cond - y_nopm) + s (y_nopm - y_uncond)`, three passes) exists in the source but the released
  `ss_generator.yaml` selects `ClassifierFreeGuidanceWithExternalUnconditionalProbability`, a plain two-pass CFG, and `ss_cfg_strength_pm` is 0 and
  unused by that class. **The released configuration does not need pointmap guidance**; implement it only if a later checkpoint selects it.
- Shortcut model (`ShortCut`, arXiv 2410.12557): the structure generator is a `ShortCut` with `is_shortcut_model: true`, so the backbone takes an extra
  step-size `d` embedded by a second `TimestepEmbedder` (`freeze_d_time_embedder` true) and added to the time embedding. With `no_shortcut = True` (the
  pipeline default when `use_stage*_distillation` is false) `d = 0`, **but the `d` embedder is still evaluated at 0 and added** (`_generate_dynamics`
  always passes `d`, scaled by 1000), so plain sampling needs that term. With the distillation flag, `d = 1 / steps`, `strength = 0` (no CFG) and fewer
  steps are intended; the public wrapper never turns that on. The SLAT flow is a plain `FlowMatching` and has no `d`.
- Noise: `torch.randn` after `torch.manual_seed(seed)`; the C# generator cannot reproduce it (same limitation as TRELLIS.2).

### Timestep embedder, norms and blocks (`timestep_embedder.py`, `modules/transformer/*`)

- `TimestepEmbedder`: sinusoid of width 256, `freqs = exp(-ln(10000) i / 128)`, cosines then sines, `Linear(256, C) SiLU Linear(C, C)`.
- Dense block (`ModulatedTransformerCrossBlock`): `norm1` and `norm3` without affine, `norm2` affine, all eps 1e-6; self-attention input
  `norm1(x)(1 + scale) + shift`, gate on its output; cross-attention (no gate, no modulation) after `norm2`; MLP `Linear, GELU(tanh), Linear` with
  `mlp_ratio` default 4, modulation from `adaLN_modulation = SiLU, Linear(C, 6C)` per block or one shared (`share_mod`). This is the TRELLIS
  v1 block that `Trellis/SsFlowBlock` already implements.
- QK RMS norm: `F.normalize(x) * gamma * sqrt(head_dim)` with `gamma [heads, head_dim]`. `AbsolutePositionEmbedder`: `freq_dim = C / 3 / 2`,
  `sin` then `cos` per axis, zero padded to `C`. RoPE (when `pe_mode` is `rope`) uses `freq_dim = C / 3 / 2` and adjacent-pair complex
  rotation; it is **not implemented** in the MOT attention (`raise NotImplementedError`), so the structure generator uses learned or fixed
  per-latent position embeddings instead.
- Final layer of every latent: `F.layer_norm(h)` (no affine) then `out_layer` (`Latent.to_output`); input is `input_layer(x) + pos_emb`.

### Mixture-of-transformers structure generator (`mot_sparse_structure_flow.py`, `mm_latent.py`, `attention/modules.py`)

- The latent is a dict. Each entry has its own `Latent` module (`input_layer`, `out_layer`, `pos_emb` as a learned parameter, a fixed random
  buffer or a fixed 3-D sin-cos table, chosen by `ShapePositionEmbedder`, `RandomPositionEmbedder` or `LearntPositionEmbedder` in the YAML).
  Latents named in `latent_share_transformer` are concatenated on the token axis and share one set of per-latent modules; other latents keep their
  own. Timestep embedding and `adaLN_modulation` are shared by all latents; the block has **per-latent** `norm1/2/3`, QKV and output projections,
  QK RMS norms, cross-attention and MLP.
- `MOTMultiHeadSelfAttention`: the protected modality `shape` attends only to itself. All other latents concatenated attend to each other
  **and** to the shape keys and values (detached in training; no difference at inference). RoPE is not supported. Cross-attention is
  per-latent to the same condition tokens.
- Pose latent names that the decoder maps: `shape`, `quaternion`, `6drotation`, `6drotation_normalized`, `translation`, `scale`,
  `translation_scale`. The released YAML uses `shape` (4096 x 8), `6drotation_normalized` (1 x 6), `translation` (1 x 3), `scale` (1 x 3) and
  `translation_scale` (1 x 1), all model width 1024. The pose latents are the `latent_share_transformer` group. `ScaleShiftInvariant` does not read
  `translation_scale` (its `x_translation_scale` is a constant one); only the `ScaleShiftInvariantWTranslationScale` variant does.

### Condition embedders (`embedder_fuser.py`, `pointmap.py`, `point_remapper.py`, `dino.py`)

- `Dino`: `torch.hub.load("facebookresearch/dinov2", dino_model)`, configured `dinov2_vitl14_reg` with `input_size` 518 and `normalize_images` true,
  ImageNet mean and std, bilinear resize, output either `[x_norm_clstoken, x_norm_patchtokens]` (structure stage) or, with
  `prenorm_features` (SLAT stage), `F.layer_norm(x_prenorm)` without affine over all pre-norm tokens, which in a registers model include the registers. `DinoForMasks` embeds the mask through the same backbone (a 1-channel mask is repeated to
  three channels).
- `PointPatchEmbed` (`input_size` 256, `patch_size` 8, `embed_dim` 512 and `remap_output linear` as configured; the class default `embed_dim` is 768): pointmap resized by **nearest**
  to `input_size`; invalid (non-finite) points set to 0, remapped, projected by `Linear(3, D)` and replaced by the learned `invalid_xyz_token`; windows
  of `patch_size^2` points get a prepended CLS token plus `pos_embed_window`, pass one timm `Block` (16 heads, mlp 2.0, `qkv_bias`, LayerNorm eps 1e-6),
  and the window's CLS output plus a bilinear-interpolated `pos_embed` gives one token per window (`(input_size / patch_size)^2` = 1024 tokens).
  `dropout_prob` and `force_dropout_always` swap tokens for a learned `dropped_xyz_token`.
- `PointRemapper` (default `exp`): `xy / (1 + z)`, `log1p(z)`. Others: `linear`, `sinh`, `sinh_exp`, `exp_disparity`. Configured: `linear`.
- `EmbedderFuser`: per embedder `LayerNorm` then a Llama-3 `FeedForward` (`hidden = int(2/3 * multiplier * D)` rounded up to a multiple of 256,
  `silu(w1 x) * w3 x` then `w2`, no biases; `projection_net_hidden_dim_multiplier` default 4.0); a learned `idx_emb` per positional group is added;
  tokens are concatenated on the token axis (or channel-concatenated and projected if `compression_projection_multiplier > 0`, not set in the YAML). `force_drop_modalities`
  multiplies the named groups' tokens by 0. The fuser width `embed_dims` is the largest embedder width (1024, DINO ViT-L); the 512-wide pointmap tokens are
  lifted by their own projection net. `idx_emb` has one row per positional group plus one: groups `cropped` and `full` give 3 x 1024. See the real-weight structure condition test below.

### Pointmap normalisation and pose decode (`img_and_mask_transforms.py`, `pose_target.py`, `inference_utils.py`)

- Configured normaliser: `ObjectCentricSSI` (`use_scene_scale` true, `allow_scale_and_shift_override` true, `scale_factor` 1.0, `normalize_pointmap` true).
  The mask is resized to the pointmap by nearest; `shift` is the per-axis `nanmedian` of the **masked** points (all three axes, not only z); with
  `use_scene_scale` true `scale = nanmedian` over **all pixels** of `max_axis |pointmap - shift|` (the scene, not the object), the same value on the
  three axes; `normalized = (pointmap - shift) / scale`. If the mask holds no finite point, scale is `scale_factor` and shift 0. The cropped branch is
  normalised with the full mask first, then cropped; `rgb_pointmap` reuses that scale and shift through the override flag. The unnormalised full
  pointmap is kept for the layout step. (The class default `SSIPointmapNormalizer`, `shift = (0, 0, nanmedian(z))` and `scale = nanmean(|p - shift|)`, is
  not what the released config selects.) `_apply_metric_to_ssi` applies the inverse of `ScaleShiftInvariant.ssi_to_metric(scale, shift)` (scale, then translate),
  which is the `(p - shift) / scale` above.
- Rotation: `6drotation_normalized * ROTATION_6D_STD + ROTATION_6D_MEAN` (constants below), then Gram-Schmidt:
  `b1 = normalize(a1)`, `b2 = normalize(a2 - (b1 . a2) b1)`, `b3 = b1 x b2`, matrix columns `[b1 b2 b3]`, converted to a quaternion (w first).
  `scale` and `translation_scale` latents pass through `exp`. Then the convention class (`ScaleShiftInvariant`, `ApparentSize`,
  `DisparitySpace`, `ZeroPredictionScaleShiftInvariant`; `default` returns an empty pose; configured: `ScaleShiftInvariant`) turns the
  targets and the pointmap `scale`/`shift` into the object-to-camera `scale` (mean over axes, expanded to three), `translation` and `rotation`.
  `ScaleShiftInvariant`: compose scale, rotation, translation, then post-compose with `ssi_to_metric(scene_scale, scene_shift)` (scale then translate).
  `DisparitySpace`: `translation_xy = (xy + shift_xy) * z * exp(shift_z_log)`, `scale = s * z * exp(shift_z_log)`.
  After decode the pipeline multiplies `scale` by `downsample_factor` (1 or 2, from the voxel count rule).
- `prune_sparse_structure(coords, max_neighbor_axes_dist=1)` runs first because `downsample_ss_dist` is 1: build a dense occupancy grid over the
  coordinate bounding box, count occupied voxels in each voxel's `(2d + 1)^3` neighbourhood (box filter, zero padding) and keep only voxels whose
  count is below `(2d + 1)^3 = 27`. Interior voxels with a full neighbourhood are dropped, so the SLAT flow and decoders see a **surface shell**,
  not the filled volume (`coords_original` keeps the full set). A voxel on the bounding-box face counts as surface because of the zero padding.
- `downsample_sparse_structure(coords, max_coords=42000, factor=2)`: if at most 42000 voxels, unchanged; otherwise rescale the coordinates
  about the bounding box centre to half extent, round, clamp, deduplicate, and if still above the cap keep a random subset. The comment ties 42000
  to `max(int32) / (64 * 768)` and to the mesh decoder only.
- SLAT denormalisation, **from `pipeline.yaml`** (these override the constructor defaults): `slat_mean` = [0.12211431, 0.37204156, -1.26521907, -2.05276058, -3.10432536, -0.11294304, -0.85146744, 0.45506954];
  `slat_std` = [2.37326008, 2.13174402, 2.2413953, 2.30589401, 2.1191894, 1.8969511, 2.41684989, 2.08374642]. The code constants in `inference_utils.py` are different
  (`SLAT_MEAN[0]` -2.1687545776367188, `SLAT_STD[0]` 2.377650737762451, ...) and are not what the released pipeline uses; do not copy them.
- `ROTATION_6D_MEAN` = [-0.06366084883674913, 0.008438224692279752, 0.00017084786438302483, 0.0007126610473540038, -0.0030916726538816417, 0.5166093753457688];
  `ROTATION_6D_STD` = [0.6656971967514863, 0.6787012271867754, 0.30345010594844524, 0.4394504420678794, 0.39817973931717104, 0.6176286868761914].
- `ScaleShiftInvariant` training normalisation (applied only when `normalize=True`, which the pipeline never passes): scale mean/std 1.0232692956924438 / 1.3773751258850098;
  translation mean (0.003191213821992278, 0.017236359417438507, 0.9401122331619263), std (1.341888666152954, 0.7665449380874634, 3.175130605697632).

### Decoders (`decoder_gs.py`, `decoder_mesh.py`, `base.py`, `gaussian_model.py`, `cube2mesh.py`, `sparse_structure_vae.py`)

- `SparseStructureDecoder`: `Conv3d(latent, channels[0], 3)`, `num_res_blocks_middle` ResBlocks, per stage `num_res_blocks` ResBlocks and a
  conv-then-pixel-shuffle x2 upsample, `ChannelLayerNorm32 / SiLU / Conv3d(channels[-1], out, 3)`; ResBlock `norm, SiLU, Conv3d, norm, SiLU, zero-init Conv3d`
  plus skip. The default class arguments (`layer` norm, 2 middle blocks) match what `Trellis/SparseStructureDecoder` reads; configured: 8 latent channels,
  channels [512, 128, 32], 2 blocks per stage and 2 in the middle, 1 output channel (the same shape family as the TRELLIS v1 decoder).
- `SparseTransformerBase` (decoder trunk): `SparseLinear(in, C)`, APE added, blocks with `attn_mode` `swin` (windowed, `window_size` 8 default,
  odd blocks shifted by `window_size / 2`) or the serialised modes; this is the TRELLIS v1 decoder trunk.
- `SLatGaussianDecoder`: per voxel `num_gaussians` gaussians; output layout `_xyz [G,3]`, `_features_dc [G,1,3]`, `_scaling [G,3]`, `_rotation [G,4]`, `_opacity [G,1]`,
  each scaled by `lr[name]`; position `(coord + 0.5) / resolution + tanh(offset * lr + perturbation) / resolution * 0.5 * voxel_size`, where the
  perturbation is `atanh((hammersley(3, i, G) * 2 - 1) / voxel_size)` when `perturb_offset`. Gaussian activations: scale `sqrt(act(raw + bias)^2 + kernel^2)`
  with `act` `exp` or `softplus` and `bias = inverse_act(scaling_bias)`; rotation `normalize(raw + [1,0,0,0])`; opacity `sigmoid(raw + logit(opacity_bias))`;
  xyz in the aabb `[-0.5, 0.5]^3`. `num_gaussians`, `voxel_size`, `3d_filter_kernel_size`, `scaling_bias`, `opacity_bias`, `scaling_activation`, `lr`,
  `perturb_offset` and `resolution` come from `slat_decoder_gs.yaml` (values in "Configs read": 32, 1.5, 0.0009, 0.004, 0.1, softplus, perturb on, resolution 64);
  `Trellis/TrellisGaussianRepresentation` hard-codes the same TRELLIS v1 values (32, 1.5, 0.0009, softplus, 0.004, 0.1).
- `SLatMeshDecoder`: trunk, then `SparseSubdivideBlock3d(C -> C/4, resolution)` and `(C/4 -> C/8, 2 * resolution)`, `SparseLinear(C/8, feats_channels)`;
  `SparseFeatures2Mesh(res = 4 * resolution)`: per-voxel channels `sdf [8]`, `deform [8,3]`, `weights [21]`, and with `use_color` `color [8,6]`; `sdf += -1/res`;
  corners are merged to a dense grid, FlexiCubes extracts the mesh with `beta = weights[:12]`, `alpha = weights[12:20]`, `gamma_f = weights[20]`. At `resolution` 64 the
  extraction grid is 256^3. Configured: resolution 64, `use_color` true.
- Memory limit stated in source: more than about 42000 occupied voxels breaks mesh decoding by int32 overflow; the pipeline halves the structure instead.

## Runtime and checks

Without a pointmap, MoGe v1 predicts one. Flip x and y for the PyTorch3D camera convention.
The implementation reference was `microsoft/MoGe` `model/v1.py` and `utils/geometry_torch.py`.
Its exact revision was unrecorded. The `Ruicheng/moge-vitl` weights licence still needs checking.

### Device memory at the 8 GiB budget

RTX 3060, 2026-11-12, 640×480 render, 15890 voxels, F16 flow weights and mesh. With temporary tensors
disposed, `diagnostics.vramTrace` showed flat 0.5 MiB activations and a 608 MiB pool across 25 steps.
Peak 7.07 GB depends on scene and voxel count. A 628 MiB climb per guided step indicates retained SLAT
residuals, convolution outputs or concatenations.

### CPU parity status (2026-11-12)

Reference scripts (scratch, run with `python -I`; torch 2.6 CPU F32, the real `.safetensors` read with `load_state_dict`, stub packages for `loguru`, `spconv` (a minimal `SparseConvTensor`), `sam3d_objects.data.utils` and the representations, upstream's attention backend `sdpa`), each with a seeded input and a C# harness on the same input:

| Stage | Input | torch CPU | C# | max abs diff | relative L2 | correlation |
|---|---|---|---|---|---|---|
| occupancy decoder (`ss_decoder`) | seeded latent `[1, 8, 16, 16, 16]` -> `[1, 1, 64, 64, 64]` | 1.7 s | 0.03 s on CUDA (the CPU backend does not return, see below) | 1.8e-4 (output -115 to -28) | 1.6e-6 (max/absmax) | 0.99999999999 |
| Gaussian decoder (`slat_decoder_gs`, 12 swin blocks, 448 outputs) | 3,000 seeded voxels (a ball on the 64 grid), seeded 8-channel features | 2.7 s | 20.3 s on CPU | 6.5e-4 (output absmax 19.4) | 3.5e-6 | 0.99999999999 (per group: xyz 1.9e-5, colour `f_dc` 6.9e-6, scaling 3.0e-6, rotation 3.1e-6, opacity 3.6e-6) |
| structure flow (`SamMotFlow`, 24 MoT blocks) | one forward at `t` 321, `d` 0: seeded latents (shape `[1, 4096, 8]` and the four pose latents), 7,528 seeded condition tokens | 28.6 s | 339 s on CPU | 1.5e-4 (shape output absmax 4.4); pose outputs 3e-6 to 2e-5 | 1.3e-5 shape, 3.7e-6 to 3.0e-5 pose | 0.9999999999 or better each |
| SLAT flow (`SlatFlowModel`: sparse U-Net with 128-channel res-blocks and 24 blocks) | one forward at `t` 321: 1,500 seeded voxels, 5,496 seeded condition tokens; the torch side has a pure-torch submanifold convolution in place of `spconv` | 3.2 s | 22.3 s on CPU | 5.9e-4 (output absmax 4.8) | 7.6e-5 | 0.999999997 |
| SLAT flow with F16 block linears (#791), same input | | | 22.7 s on CPU | 3.7e-3 | 3.5e-4 | 0.99999994 |
| mesh decoder features (`slat_decoder_mesh`, #805: trunk, two subdivide blocks, 101-channel head) | 300 seeded voxels in a ball (19,200 output voxels, identical coordinates in identical order) | 7.6 s | 3.4 s on CPU | 2.3e-5 (output absmax 20.4) | 7.6e-7 | 0.9999999999997 |
| structure condition (two DINOv2-L/14-reg towers on `forward_features`, point-patch embedder, fuser; `[1, 7528, 1024]`) | seeded images 518 x 518, masks, pointmaps (300 x 280 and 512 x 512, with NaN corners) | 11.4 s | 86.6 s on CPU | 2.2e-4 (absmax 7.9) | 6.0e-6; per segment 7e-6 to 9e-6 (DINO), 3e-7 (pointmap) | 0.99999999998 |
| SLAT condition (the towers on the `prenorm_features` path, registers kept; `[1, 5496, 1024]`) | same images and masks | 31.6 s | 84.8 s on CPU | 1.4e-4 (absmax 6.6) | 6.5e-6 | 0.99999999998 |

Single injected forwards. The random occupancy logits were all negative, so the threshold decision remains
untested. A separate CPU harness stalled in `middle_block.0` while the standalone operations completed.

### Preprocessing and sampler (2026-11-12)

**Preprocessing, compared on the bust image and its mask (512 x 512, the mask touching the top and bottom rows, 57.7 % coverage).** Upstream's own `PreProcessor._process_image_mask_pointmap_mess` with the `ss_preprocessor` transforms (`resize_all_to_same_size`, `crop_around_mask_with_padding` at `box_size_factor` 1.2, `pad_to_square_centered`, `Resize(518)`, `ObjectCentricSSI` with scene scale) runs on the CPU in torch (`torchvision` 0.21; `matplotlib` and `pytorch3d`'s `Transform3d` stubbed, the latter as the row-vector scale-then-translate it is) on the same image, mask and pointmap as `SamPreprocessor.Prepare`. The pointmap is the one MoGe gave the C# pipeline (153,701 of 262,144 points valid, the rest infinite), so this isolates the preprocessing from the MoGe solver:

| Tensor | Shape | Non-finite pattern | Max abs difference |
|---|---|---|---|
| cropped image / full image | 3 x 518 x 518 | none | 1.6e-5 / 2.5e-5 (the antialiased resize) |
| cropped mask / full mask | 518 x 518 | none | 0 |
| cropped pointmap / full pointmap | 3 x 518 x 518 | identical (77,425 and 110,956 infinite points, which are 232,275 and 332,868 values over the three planes; no NaN) | 3.4e-5 |
| scene scale / shift | 3 | none | 3.4e-6 / 1.4e-5 (scale 0.52050, shift -0.00309, -0.06444, 2.75199) |

**Sampler, compared line by line with upstream's code, not by running it** (its classes import `optree` and other packages that are not installed). `FlowMatching._prepare_t` (linspace, `t / (1 + (rescale_t - 1)(1 - t))`, `reversed_timestamp` False), the Euler step `x + v dt`, `_generate_dynamics` (the model sees `1000 t`, and for the shortcut model `d` times 1000, with `no_shortcut` True giving `d = 0` that the backbone still embeds), `ClassifierFreeGuidance` (`(1 + s) cond - s uncond` on every latent, guided while `interval[0] <= 1000 t <= interval[1]` with the interval `[0, 500]` for both stages (the pipeline's defaults; `pipeline.yaml` does not set it), the unconditional pass zeroing the condition through `add_flag` and `force_zeros_cond`), `sample_sparse_structure` and `sample_slat` (strength 7, `rescale_t` 3 for the structure; strength 1 and `rescale_t` 1 for the SLAT stage from `pipeline.yaml`; `slat * std + mean`) all agree with `SamFlowSampler` and the defaults of `SamSamplerParams`. Upstream runs both flows under fp16 autocast; the engine runs F32 (or F16 block linears), so numerical agreement needs a direct comparison.

Pose decoding matched eight random CPU cases (translation exact, max absolute quaternion error 1.2e-7,
scale 2.4e-7). The PyTorch3D primitives were stubs. Repeat against the real dependency.
A blue tint around the rendered bust's mouth persisted across seeds. Its cause remains unknown.

### Colour path (2026-11-12)

Traced against `decoder_gs.py` and `gaussian_model.py`: the layout (`_xyz`, `_features_dc`, `_scaling`, `_rotation`, `_opacity`: 96, 96, 96, 128, 32 channels), `features_dc` written raw to `f_dc_*`, the scaling bias and softplus, the opacity bias, `lr` 1.0 for colour and the `slat_mean` and `slat_std` constants (digit by digit against `pipeline.yaml`) all match the C# code, and the Gaussian decoder's colour output matches torch to 6.9e-6 relative L2. One deviation was found: the rotation `lr` of 0.1 was not applied (#792); it does not touch colour. The blue tint of the mouth therefore does not come from the decode or the PLY writer; it is in the SLAT latent for that region. Both flows and both conditions match upstream for injected inputs, so what is left is the MoGe solver (it makes the pointmap, which the SLAT condition does not take directly; the pointmap still shapes the structure and so the voxels the SLAT flow runs on), a sampler difference that reading does not show, or content the model really generates (the preprocessing is compared on the bust and the sampler read against upstream, see "Preprocessing and sampler").

### Mesh output (2026-11-12, `--mesh`)

`SlatMeshDecoder` returns 101 features per voxel on a 256 grid. FlexiCubes lookup tables come from
`nv-tlabs/FlexiCubes` @ `4cc7d6c3d0cee83c011ce36721b81adff0dd7db6`, Apache-2.0. On four noisy CPU
configurations (grid edges 64 twice, then 96 and 128), faces matched Meta's extraction
row for row, vertices within 1.2e-7 and colours within 2.4e-7. For mesh output rotate `(x,z,-y)`,
where splats use `(x,-z,y)`. The RTX 3060 bust at seed 1 with F16 flow weights yielded 358324 vertices
and 712484 triangles in 340 s. Dropping components below 0.1% area left four components and 466
boundary edges. The mesh remained open.

## Open

The 640×480 load faulted in `Tensor.ConvertRange` from `SparseOps.ConvWeightSlices` during
`SlatFlowModel.LoadWeights` on 2/5 GPU runs. Sixty CPU reloads did not reproduce it. Capture a native
fault address and source, destination and ownership at the cast. The leak fix did not eliminate the fault.
Also check zeroed pointmap conditioning and full-sampler agreement on released weights.
