# 3D models

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/3D.md)

## Ship gate and tiers

Before announcing support, record all seven checks. Preview candidates have limited parity
or performance coverage. Experimental outputs have larger quality, contract or evidence gaps.

1. Run real weights through the CLI on a 12 GB RTX 3060. Measure stage times and peak VRAM.
2. Compare stages with upstream Python (max difference and correlation). Name exclusions.
3. Inspect renders, topology, UV coverage and PBR channels as applicable.
4. Verify catalog downloads and SHA-256 or a typed manual-placement error. Repack or safely load pickles.
5. Check `MeshModelProfile`, validation, seed range, preflight and asset status.
6. Surface licence terms, including regional and non-commercial restrictions.
7. Update status and research with remaining gaps.

Check [weight hosting](../Research/WEIGHTS_HOSTING_3D.md) and
[mirror procedure](../../tools/WeightsMirror/README.md). Local loopback downloads of Omni
and Paint 2.1 repacks do not establish public availability. Pinned metadata alone leaves
the actual download untested.

## Shape models

### TripoSR

Real weights versus `tsr` on CPU F32 and RTX 3060. Four CLI GLB views on 2026-07-21 showed
a clean chair. Check preprocessing separately from the composited RGB test.

### Hunyuan3D-2

`tencent/Hunyuan3D-2` revision `9cd649ba`. The sampler passes sigma directly to the DiT,
which scales by 1000 internally. The decoder has positive-inside logits, opposite the
marching-cubes convention. At seed 0, 20 steps and grid 128 the corrected result had
77,328 triangles, one watertight component and signed volume +0.978.
ShapeVAE occupancy on 4,000 grid points reached correlation 0.99999999 (relL2 7.2e-5).
Still check the conditioner, default settings and more subjects.

GPU checks 2026-11-12 on the RTX 3060 (Windows, a card shared with other processes), `hunyuan3d-turbo`, a bust on white, seed 1, 5 steps:
- **Frame:** with `Frame = GltfYUpMetres` the result is Y-up and faces +Z (the front view shows the face), with no rotation applied. Extents after scaling the longest side (Y) to 1 m: 0.85 x 1.0 x 0.53 m.
- **Preparation:** `PrepareImageAsync` on a 512 x 512 image with no alpha produced a cutout (hair, collar and the base cut out, looked at in the picture), on the GPU and on the CPU backend. The whole card read 4.9 GB with the matting model resident against a baseline near 1.8 GB; the matter's own footprint was not isolated. TRELLIS.2's own preparation used that same resident matter (one `matting` model listed). `Preprocess = None` gave 381,816 triangles and `Auto` 397,256: the input changed the output, coherent, not compared with the reference.
- **Repeated generations:** five generations in one process on one loaded pipeline (two `Preprocess = None`, one `None` on the raw image after a matte had been run on the side, two `Auto`) all succeed on the final code, giving 381,816, 381,816, 381,816, 397,256 and 397,256 triangles; before the step graph was invalidated with the DiT weights the second one failed with `CUDA_ERROR_ILLEGAL_ADDRESS` (see [troubleshooting](TROUBLESHOOTING.md)).
- **Large grids:** grid 1024 ran (6,116,208 triangles). Grid 1536 failed after its flow with an untyped `OverflowException` (the FlashVDM field is 1521^3 points, more than one array holds); it is now refused up front.
- **Out-of-memory:** a second CUDA context holding all but 349 MiB, then all but 39 MiB, of the card did not produce an `OutOfVramException`: the generations finished, several times slower, consistent with the driver paging device memory out (not confirmed). The typed exception, the retry tick and the engine working afterwards are covered by synthetic tests only.

### Hunyuan3D-2 variants

Fast, Turbo + FlashVDM, mini and 2mv have stage comparisons and renders on a narrow sample.
Use [the reference runs](Parity/3D.md#hunyuan3d-2-variants) for tested variants.
The 2mv three-view run used side images derived from the front mesh. Test four independent
views, default resolutions and step counts, more seeds and cuDNN.

FlashVDM against `FlashVDMVolumeDecoding` on the same latents (127³ grid): 194,648 points evaluated by both, 8 only by the reference and 4 only here (top-k ties), correlation 0.99999979, relative L2 6.4e-4. The conditioner: single-image tokens on the GPU against the Python tokens, correlation 0.9999926 (F16 activations); 2mv tokens against upstream's `DinoImageEncoderMV`, 0.9999957 overall and above 0.99999 per view. The unit tests pin the consistency sigma table and the view embedding to the upstream formulas.

### Hunyuan3D-2.1 shape

[Architecture and licence](../Research/HUNYUAN3D_2_1_SHAPE_ARCHITECTURE.md).
Check QKV head packing and exact erf GELU. The CPU Python comparison covers one forward
at sigma 0.35, seed 0, with image tokens. Check the unconditional path, F16 versus F32,
routing, the full sampler and meshes separately.

### Hunyuan3D Omni

Three demo controls produced watertight, single-component meshes (bbox 307 s, points 315 s,
pose 310 s, 7.8–8.2 GB peak). CPU references cover control preparation, encoder, DiT and
sampler. Check voxel controls on GPU, the VAE, full pipeline, configs and DINOv2-large acquisition.
See [Omni pins](../Research/HUNYUAN3D_OMNI_ARCHITECTURE.md).

### Hunyuan3D Paint

`hartsy 3d <mesh> --image <png> -m hunyuan3d-paint21` textures an existing mesh.
2.0 albedo ran on a 3060 without a Python comparison. For 2.1 PBR, CPU evidence covers
the UNet, reference stream, DINO projection, rotary indices, VAE, sampler and bake stages.
Do not infer full chained parity. Use ≥100k faces where possible. On one bust, 40k lost
face detail. Diffusion remains front-conditioned even with direct photo transfer off.
The direct overlay skips pictures below 0.80 fit and texels at or below 0.55 facing.
It fades in toward 0.85 facing. Turning a single photo around the model can stretch
a face or duplicate a marking. Compare the same seed and UVs with
`numerics.paintProjectReference` off when diagnosing that problem.

Generated views use pixel centers and omit interpolation samples from a different
surface. Check unlit color before inspecting the lit material. If a feature is wrong in
the generated views, inspect `HunyuanPaintPipeline.GeneratedViewsLog` before
changing UVs. Keep GLB sampler settings when rigging the result.

Read the [Paint licence and inputs](../Research/HUNYUAN3D_PAINT_ARCHITECTURE.md).
Tencent’s 2.1 terms exclude the EU, UK and South Korea.

### Hunyuan3D Part

- P3-SAM `67717446`, `eb76550c…`. CPU Sonata features at 6,000 points reached relRMS
  ≤1.1e-4, heads 1e-6. The geometry check excludes surface sampling. Pin the seed for splits.
- X-Part `677174466c`. Shape encoder, conditioner, DiT and scheduler checks cover stages.
  On 2026-11-12 the dense 3060 run took 420 s at 9.5 GB, 50 steps, grid 256, four watertight
  parts on a bust. Fast decode left two open parts (267 and 83 boundary edges).
  Different seeds prevent attributing split differences to decoding.
- Verify catalog downloads and end-to-end comparison. Treat the Sonata-derived portions
  of both as non-commercial pending clarification. See [Part restrictions](../Research/HUNYUAN3D_PART_ARCHITECTURE.md).

### CoLa3D

The free-prompt q20 decomposer has a [CPU stage comparison](Parity/3D.md#cola3d-decomposer-q20-free-prompt)
against Python. Mask logits differed by 1.81e-5. That check excludes other prompt modes
and [geometry decoding](../Research/COLA3D_GEOMETRY_DECODER.md).

### TRELLIS

`hartsy 3d -m trellis` emitted a 260k-splat PLY on 2026-07-21. Isolated network stages
reached ≥0.9999 correlation. A center scatter plot resembled the chair. Inspect a rasterized
result. The v1 mesh and radiance-field decoders remain open.

### TRELLIS.2

[Selected 512 stages](Parity/3D.md) match upstream on CPU with stand-ins on a single bust.
Near-zero child logits flip voxel inclusion. The same field gave 1,487,440 identical triangles.
Coverage includes texture flow and decode, but excludes structure flow, the complete texture
sampler, 1024/1536 comparisons and GPU parity with native upstream sparse operations.
Check BiRefNet versus RMBG-2.0. See [TRELLIS.2](../Research/TRELLIS2_ARCHITECTURE.md).

### Pixal3D

`hartsy 3d -m pixal3d --texture` requests PBR. Provide `--fov`. NAF catalog fetch
of `naf_release.pth` needs verification. See [architecture](../Research/PIXAL3D_ARCHITECTURE.md).

- Real-weight forwards against upstream's own torch code (2026-11-11, float32 on the CPU, torch 2.6, fixed random inputs, `tests/python-reference/dump_pixal3d_structure_flow.py` and `dump_pixal3d_slat_flows.py`, compared by `Pixal3DFlowParityTests`, which needs `PIXAL3D_FLOW_DUMPS`): the structure flow over a 16^3 grid (4,096 tokens, projected features of 1,024 channels) agrees to max |difference| 3.1e-5 (relative L2 4.5e-6, correlation 1.0000000, reference absmax 1.04); the 1024 shape flow over 1,024 random voxels to 3.9e-5 (2.5e-6, absmax 2.8); the 1024 texture flow over the same voxels to 3.2e-5 (3.0e-6, absmax 4.3). Speed on the CPU (6 torch threads, one process, other sessions' load present): torch 112 s, 10.1 s and 11.5 s; this engine's CPU backend 381 s, 52 s and 50 s (2 to 5 times slower, the GPU path is what is used). These check the three flows, not the stages around them.

**Not verified:** the stages around the flows against the Python pipeline (conditioning, the structure and shape decoders and the mesher were not compared as a chain; only the three flows were, above), 1536, quality beyond the three renders (a synthetic mug, an example bust at 1024 and at 1536), the cause of the stall beyond the bisection above, and NATTEN's own border behaviour (only a transcription of it was run). Not implemented: multi-view, MoGe-2 (the field of view is a flag; upstream's default 0.8576 rad is used otherwise), the `paper` branch. NAF's weights licence is not stated by its repository. Seeds: structure, 512 flow and 1024 flow use `seed`, `seed + 1`, `seed + 2` from this repository's generator, not `torch.manual_seed`, so a seed does not reproduce Python's latent.

### Local Pixal3D and TRELLIS.2 flow precision

Use a separate folder per variant with the original pipeline, JSON stage configs,
decoders and, for Pixal3D, the NAF upsampler. Keep DINOv3 in its usual shared
location. Point `--model-path` at this folder. The catalog download stays unchanged.

| Model ID | ComfyUI diffusion checkpoint | Optional additional network |
| --- | --- | --- |
| `pixal3d` | `pixal3d-bf16.safetensors` or `pixal3d-fp8.safetensors` | |
| `trellis2` | `trellis2-fp8.safetensors` | `trellis2-fp8-tex512.safetensors` for 512 texture |

```sh
hartsy 3d subject.png -m pixal3d --model-path /models/3D/pixal3d-fp8 --grid 1024 --texture --texture-size 1024 --steps 12 --seed 40 -o results
```

For conversion, run `hartsy quantize --model-path <flow.safetensors> --format flow-fp8 -o <output.safetensors>`
or use `flow-bf16` for each original flow. The output of this command is one complete network.
It retains the original keys and unmodified tensors outside the block matrices.
FP8 uses E4M3 with one F32 `.weight_scale` and a Comfy `.comfy_quant` descriptor per matrix.
BF16 sets the `hartsy.flow_linear_dtype` header to `BF16`. An explicit linear dtype
overrides file storage. With automatic selection, `numerics.flowF16Weights` affects dense
matrices and preserves scaled FP8. No VAE, image encoder or NAF conversion is needed by the engine.

To group a diffusion file for ComfyUI, prefix the structure, 512 shape, 1024 shape
and 1024 texture keys with `structure_model.`, `img2shape_512.`, `img2shape.` and
`shape2txt.` respectively. Omit the derived `rope_phases` buffer and keep the BF16
header on the grouped file. The independent 512 texture uses `shape2txt.` with
`is_512=1`. Stock ComfyUI needs its own VAE and vision layouts, including the
`naf.` group in the Pixal3D vision checkpoint.

For a game mesh, add `--decimation-target 30000` to the textured command or set
`MeshRequest.DecimationTarget` to that triangle budget. The existing native
postprocessor reduces geometry before unwrapping and baking the generated
volume. Use the resulting textured GLB directly for rigging. A second
geometry-only reduction discards the UVs and material. Zero keeps the pipeline's
default target. A nonzero target requires native texture generation.

On a rebuilt outer shell, a nearby opposite wall can be closer than the original
surface. The bake checks for a sample behind the shell when the nearest point
lies in front. Inspect close fingers and layered clothing at the intended grid size.
A gap that closed during remeshing requires geometry changes. Compare with
remeshing disabled to isolate this case.

Validate geometry and native PBR together on the same subject, device, settings
and seed as the original. Inspect both base color and lit renders across front,
profiles, rear, top and bottom. Compare the eyes, nose, ears, wrists, fingers,
belt and boot silhouettes at close range. Record runtime, peak VRAM and export
integrity separately from file size. Successful conversion alone does not establish quality.

### Textured quality

The 2026-11-14 TRELLIS.2 3060 run used one bust and seed. At 512 the remesh closed
the surface in ~3 minutes. At 1024 the run took ~16 minutes. Thin features can thicken
by one voxel. Check touching sheets, openings, F16 versus F32, Pixal3D remesh on GPU
and upstream CuMesh agreement. See [postprocessing](../Research/MESH_POSTPROCESS.md).

## Splats

### Idol and Budget3D

The four [Idol variants](../Research/IDOL_BUDGET3D_ARCHITECTURE.md) ran on a 12 GB
3060 on 2026-11-17. Idol `e907d8dc` uses F16 block matrices and F32 accumulation.
Turbo `45cdd41f` uses five guidance-free steps with slow/fast experts split at 0.5.
Budget3D `2dd6d83c` varies the fraction of 8192 latent tokens. Budget3D Turbo
`ba76450e` matched the CPU sampler layout and reached latent relRMS 2.8e-5.
On one figure, budget 0.25 lost the eyes and 0.0625 fragmented the subject.
Check adapter kernels and outstanding ship gates. DINOv3 has separate licence terms.

### SAM 3D Objects

`hartsy 3d <image> --mask <mask> -m sam3d-objects` takes the image alpha if no mask is given.
The splat path is experimental. An unexplained native access violation at the first SLAT flow
F32→F16 conv weight cast appeared twice in five GPU-state runs and zero times in 60 CPU reloads.

`--mesh` emits geometry-only GLB because vertex colors had a purple-grey tint. On a 3060
(F16 flow, seed 1) a bust took 340 s, 11.8 GB. Finishing left four components and 466
boundary edges. Decoder features were checked to 7.6e-7 and synthetic FlexiCubes faces matched.
Check real decoder-feature extraction, postprocessing, texture baking, photographs, memory and
catalog download. The SAM License applies. See [research](../Research/SAM3D_OBJECTS_ARCHITECTURE.md).

### H3-Image-to-Splat

Only [ring 1](MODEL_STATUS_VIDEO.md#minimax-h3) runs as a video preset. The splat stages
are on hold. See [pose check](../Research/H3_IMAGE_TO_SPLAT.md#pose-check).

## Rigging

### HairDeck

Image → hair cards from `hyz317/HairDeck` (pinned revision in the catalog). Static GLB (`hair_cards`, `spring_chains`) and rigged GLB (skin to spring chains, clips `turn`, `nod`, `jump`, `sway`).

- **Evidence:** CUDA (RTX 3060, driver 610.88) on `ex01.png`, seed 0: static and rigged GLBs written. Independent Python check of the rigged GLB: rest-pose error 1.5e-8 m; peak displacement 0.19–0.30 m per clip. Unit tests: spring simulation matches the reference's `sim.py` output to 1e-9 for turn and jump.
- **Not run:** `ex02`–`ex12`; cuDNN fast path (the CUDA 12 cuDNN build is rejected under the CUDA 13 driver); per-step timings and VRAM; real-weight integration tests.
- **Assumptions in the rig:** head-motion pivot is the mean card root; face width is 0.15 m (the reference takes both from a VRM body).
- **Cancellation:** the token is checked between the preprocessing stages (load, SAM 3, BiRefNet) and at every sampler step of the card and chain samplers (the card sampler did not receive it before: `HairDeckCore.Generate` dropped it). A SAM 3 or BiRefNet forward pass in progress finishes first, as those models take no token. Progress: the stages and their sampler steps are reported through `StepPreview` and `/v1/native/mesh/stream`.
- **Not implemented:** VRM packaging. Upstream exports VRM 0.x; `VRMC_springBone` is VRM 1.0. A VRM export needs a VRM body asset, which is not in the repo.
- **Licences:** HairDeck weights Apache-2.0 (`hyz317/HairDeck`). SAM 3 under the SAM License (Hugging Face tag `other`, gated). DINOv3 under the DINOv3 License (Meta, `ai.meta.com`). BiRefNet-matting MIT (`ZhengPeng7/BiRefNet-matting`).

### UniRig

[UniRig](../Research/UNIRIG_ARCHITECTURE.md) `6793c66`, weights `36842e2`. The skeleton
(`d8cf9b42…`) and skin checkpoints loaded on CPU F32. Skeleton also ran on a 3060.
Plausible rigged GLBs lack an upstream numerical comparison. Still check beam sampling,
bone placement, skin GPU timing, non-indexed geometry, decimation and FBX.

## Remaining work

- Compare `MeshRequest.Preprocess = Auto` against Python on photographs, including matte
  substitutions, area/cubic borders and premultiplied Lanczos.
- Check `GltfYUpMetres` on textured output and multiple subjects. Pixal3D rotates half a turn.
  Scaling decoder-grid units to a one-metre longest side is a convention.
- Validate progress, cancellation and `MeshService.WithOutOfVramRetry` on hardware.
  A timed-out Pixal3D 1536 run does not demonstrate retry behavior.
