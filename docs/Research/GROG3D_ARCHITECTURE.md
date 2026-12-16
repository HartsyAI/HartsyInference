# Grog3D architecture (source spike)

Research dossier for `facebook/grog3d` (Meta Reality Labs, arXiv 2612.16782): one or more unposed photos to a complete scene mesh, textured if asked.
Written before any C# exists, to decide what the existing TRELLIS.2 and DINOv3 code covers. Read from the pinned sources and from the
`.pt` headers (zip central directory and `data.pkl` only, read over HTTP range requests with a restricted unpickler that builds shapes and
refuses every other global; no tensor data fetched, nothing executed).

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

So the shared assets are the three decoders (sha256 identical to the pins we have) and DINOv3 (catalog rows must point at the existing files, not copy them); the shape encoder
is only for texture and was not compared with a pin. The three flows and VGGT-Omega are the new downloads (16.2 GB of flows plus 4.6 GB, about 21 GB; the texture flow and the texture
decoder wait for the texture stage). Memory plan: see the end.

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

## Stage map and reuse

| Stage | Upstream | Existing C# | Verdict |
|---|---|---|---|
| Image encoder | DINOv3 ViT-L/16 (HF transformers), 512 tall, LANCZOS, ImageNet mean/std, final `F.layer_norm` | `Dinov3ImageConditioner` / `Dinov3VisionEncoder` | reuse for V views of the same size (each view is its own batch row); the released run resizes every photo to 512 tall |
| VGGT-Omega patch embed | a DINOv3-style ViT (24 blocks, 1024, 16 heads, LayerScale, 4 storage tokens, RoPE base 100 "max"-normalised), original (non-HF) key names | `Dinov3VisionEncoder` | **reused** (PR #1830): `Dinov3TimmKeys` maps the names; the file's own rope periods are bfloat16-rounded values (up to 0.08 off the computed ones) and are read from it; its qkv bias is stored as zeros (block 0 checked) next to an all-zero `bias_mask` |
| VGGT-Omega aggregator | 24 frame blocks (RoPE on the patch tokens) and 24 inter-frame blocks (no RoPE; global attention over all views' tokens, except "register" blocks 2, 6, 9, 14, 20 where only the 17 camera and register tokens of every view attend to each other); per-head q/k LayerNorm (64), LayerScale, `bias_mask` buffers that multiply the qkv bias (checked on the released file: the masks of all 72 aggregator blocks are zero, so those blocks run without any q, k or v bias although biases are stored; the four camera-trunk masks are 1/0/1); 1 camera + 16 register tokens per view; outputs tapped after blocks 4, 11, 17, 23 as `[frame tokens, inter-frame tokens]` (2048) | blocks like DINOv3's, plus q/k norm | new `VggtOmega*` model (PR #1830); the block is `Dinov3Layer` with q/k norm, the mask is applied when the keys are mapped |
| Camera head | token LayerNorm, 4 blocks at 2048 over every view's camera + register tokens (no RoPE, no q/k norm), trunk norm on the camera token, MLP 2048 -> 1024 -> 9; 9 values = translation 3, quaternion 4, FoV h and w (`relu + 0.01`); `encoding_to_camera` builds extrinsics and intrinsics | `Da3CameraDecoder` has the same 9-value encoding | decode shared (`FromCameraFromWorldEncoding`); trunk new |
| Dense head | DPT-style: LayerNorm 2048, four 1x1 projects (256, 512, 1024, 1024), resize layers (4x and 2x transposed conv, an identity at level 2 that stores no weights, stride-2 conv at level 3; the file holds indices 0, 1 and 3), UV position embedding x 0.1, four fusion blocks with bilinear (align corners) upsampling, 16-channel depth and confidence heads, pixel shuffle 4; `depth = exp(x)`, `confidence = 1 + exp(x)` | `DptHead` (DepthAnything, DepthPro2) has fusion blocks and resize layers; no pixel shuffle or UV embedding | **reused** (PR #1830): `DptHead` loads the neck without output layers, `UvPositionEmbedding` is shared with Depth Anything 3, `PixelShuffles.DepthToSpace` does the shuffle; run 8 views at a time as upstream |
| Point packing | `utils/points.py`, `fps.py` (CUDA FPS), `voxelize.py`, `grid_crossings.cu` | none | new, CPU and GPU, plain C# first |
| SS flow | dense DiT + multi-view context + point residual | `Trellis2SparseStructureFlow`, `Trellis2FlowBlock` | config plus two new inputs |
| Geo / Tex flow | sparse DiT | `Trellis2SlatFlow`, `Trellis2TextureFlow` | same |
| Sampler | Euler, interval CFG, CFG rescale | TRELLIS.2 sampler in `Trellis2*` | reuse; only the schedule parameters differ |
| Decoders | SS, shape, PBR | `SparseStructureDecoder`, `ShapeVaeDecoder` | same files, same code |
| Mesh repair | CuMesh (fill holes, remesh, simplify) | toolkit in `MESH_POSTPROCESS.md` | reuse what exists; gaps listed in the repair PR |
| Bake | nvdiffrast + CuMesh UV / trellis2_cuda atlas | bake code of the TRELLIS.2 texture path | texture PR |

## Reference runs without installs

Upstream needs flash-attn, xformers, flex_gemm, cumesh, nvdiffrast and two compiled ops. Nothing is installed on the PC. Precedent in the repository:
`tests/python-reference/trellis2_stage_parity` runs upstream TRELLIS.2 as is on the CPU with stand-in modules for the CUDA libraries (`shims/flash_attn`, `flex_gemm`,
`cumesh`, `o_voxel`), and `dump_pixal3d_*.py` run the vendored flows with `ATTN_BACKEND=sdpa` on the host Python with the real checkpoints. The Grog3D references
follow that: VGGT-Omega already uses `scaled_dot_product_attention`, so it runs unchanged on CPU; the flows run through the `trellis2_lite` copy with the same shims and
`flash_attn_varlen_func` replaced by a per-voxel SDPA loop in the shim (slow but exact); FPS and grid crossings are small torch/numpy transcriptions whose
own invariants are tested. A Docker reference image (`hartsy-ref:grog3d`, pinned packages, `--network none`) is allowed if a package is missing. Stages that only exist as
CUDA (CuMesh repair, atlas, nvdiffrast bake) are checked against invariants (watertightness, face budget, texel coverage), and the parity table says so.

**Numeric contract.** Upstream runs the aggregator under CUDA bf16 autocast with fp32 heads and both flows under bf16 autocast; a CPU F32 reference is a different contract. Parity is
stated per stage against the CPU F32 reference (same weights, same inputs saved to disk), and the bf16 path is checked on its own (C# bf16 against C# F32, and against a CUDA bf16 reference run when the 4090 is available).

## Memory and speed

Upstream asks for 48 GB with every network resident. Plan: one stage resident at a time (VGGT-Omega, then DINOv3, then SS flow, then SS decoder, then Geo flow,
then the shape decoder), weights held in bf16 (the trainers ran both DiTs under bf16 autocast): VGGT-Omega 2.3 GB, each flow 2.7 GB. Activation memory
is dominated by VGGT-Omega's global attention over `V x (1 + 16 + patches)` tokens (a 512 x 384 view has 768 patches) and by the Geo flow's sparse tokens, so the
number of views and the lattice are the knobs. Target: geometry on the 24 GB 4090; the 12 GB 3060 only for few views, to be measured and reported. Texture on top.
