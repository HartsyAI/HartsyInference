# Image generation and editing

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/Image.md)

Use the [image scoreboard](../../benchmarks/scoreboards/IMAGE.md) for speed.
Visual checks below cover the tested build and settings only. A changed sampler,
encoder or VAE needs its own test.

## Output checks

| Family | What ran | Limits |
|---|---|---|
| SD 1.5, SDXL, SD3.5 Medium | Coherent output, including SDXL 1024² | See [SDXL](#sdxl) |
| Flux Dev, Schnell, Krea | All three produced coherent images | Retest nondefault VAE and encoder paths |
| Z-Image Turbo / Base | CLI FP8Mix and real images | Keep Base attention F32. A missing `turbo` hint must not select the F16 path. |
| Chroma | 8.9B FP8 coherent at 512² | Check other resolutions separately |
| Chroma Radiance | FP8 run at 21.46 s versus 21.07 s in ComfyUI, 2026-07-18 | Host conversion previously ran out of memory. Recheck 1024² on default `numerics.ditF16`. |
| Zeta-Chroma, F-Lite | CLI at 768² | 1024² hit memory limits on the tested 24 GB setup |
| AuraFlow v0.3 | 1024² visual check | Use Pile-T5’s tokenizer and scale 1 |
| Krea 2 Turbo, Lumina 2, Kandinsky 5 Lite | Prompt-following images | Recheck modified presets |
| Boogu 0.1 Base/Turbo/Edit | Real images and edit output | Check Turbo with `lcm` |
| ERNIE-Image, HiDream i1 Dev, OmniGen 2 | Coherent images | Check revised defaults |
| Hunyuan Image 2.1 | CLI 1024² | 2048² hit a VAE memory limit. Catalog now uses `calcuis/hunyuanimage-gguf` Q4_K_M. |
| Lance image | T2I backbone comparison | Use ordinary Qwen2.5-VL positions for T2I. MaPE applies to edit splits. |
| Microsoft Lens Turbo | 3060, 1024², 8 steps, CFG 1, seed 42. All 48 blocks correlated ≥0.999 with ComfyUI. | The BF16 attention default has separate SSIM and denoiser checks. |
| Ovis-Image | CUDA 3060 and 4090, three legible 50-step text renders | Compare real DiT against diffusers. No LoRA, ControlNet or img2img. |
| Ideogram 4 | Coherent output | See separate [4.6 results](#ideogram-46-dev) |

## SDXL

### SDXL 8 GB Auto-policy failure (reported 2026-09-06)

RTX 3070 Laptop (7842 MiB usable), fresh SwarmUI 0.9.8.3, official SDXL base, 1024²,
20 steps, CFG 7, LowVram=Auto: both initial request and retry failed during PreloadWeights
after 1133 weights (10 MiB requested, 3.1 MiB free). Before preload and after rollback,
7649 MiB was free. Those measurements occur at different lifecycle points and do not prove
allocator-accounting disagreement. Exact engine/extension revisions were not captured.

- [ ] Reproduce on 8 GB hardware; inspect residency estimates and component/cast lifetime at preload.
- [ ] Compare explicit low-memory policy where the recipe supports it; do not assume SDXL supports streaming.
- [ ] Verify whether Auto/retry adapts after capacity failure instead of repeating an infeasible placement.

At 1536² native F16 VAE weights produced black output in a prior run. F32 avoided it.
`SdxlRecipePipeline` passes a constant 2 layers from the end to dual-CLIP override
builders. Test nondefault ClipSkip with textual inversion and weighted prompts.
Embeds with `<alternate:>` or `<fromto[N]:>` previously collapsed to step zero.

## Flux and reference editing

### Flux.1

Kontext, Fill, Canny, Depth and Redux have July 2026 end-to-end checks.
Fill requires init and mask. Verify mask-edge binarization on the deployed version.
Check Redux numerics and Depth preprocessing against [the recorded comparisons](Parity/Image.md).

### Flux.2 Klein 4B

The 4B text path has real output and component checks. It supports strength-based
image input, unlike the 9B reference edit. Keep Dev 32B evidence separate.

### Flux.2 Klein 9B

**Runs on real weights (2026-12-10, RTX 3060 12 GB, CUDA, PR [#1739](https://github.com/HartsyAI/HartsyInference/pull/1739)).** Two builds of the
`flux2` recipe, `klein-9b` (step-distilled) and `klein-base-9b`, with the Qwen3-8B FP8 text encoder.

- **Licence:** FLUX Non-Commercial License v2.1. Testing and research are allowed. Production use, or serving it to end users, needs a paid BFL licence, so
  it must not be hosted commercially. BFL's repositories are gated: the catalog points at them, so accept the licence there and set a Hugging Face token, or
  place the files in `Stable-Diffusion/Flux2` yourself. `Comfy-Org/Flux-2-Klein-9B` carries only text encoders and the VAE.
- **Which build a file is:** both files have the same 201 BF16 tensors (names and shapes) and no metadata. The catalog id, a `flux.2-klein-base-9b` hint, or
  `base` in the file name selects the base build; a renamed base file without a hint runs as the distilled one, 8 steps without guidance.
- **Pipeline:** `Flux2EditPipeline`, the counterpart of diffusers' `Flux2KleinPipeline`: empirical-mu schedule, masked prompt padding, true CFG against the
  empty prompt (a negative prompt replaces it), and block streaming.
- **What it has that Klein 4B does not:** reference editing with one photo; the output is the photo's size, at most 1 MP. An init image sent without a mode
  (SwarmUI's Init Image) is therefore a reference edit here, with its creativity ignored, where Klein 4B starts from the noised photo.
- **What Klein 4B has that it does not:** strength-based image-to-image, inpaint, regions, seamless tiling, variation seed and the refiner (refused by name),
  and per-step prompt scheduling (`<alternate:>` and `<fromto:>` collapse to their first value). `<segment:>` refinement needs inpaint, so it is
  refused too, as is a `<region:>` or `<object:>` tag, before anything loads. That includes prompts whose refinement would have been skipped (no CLIPSeg
  model, no match), which used to return the unrefined picture. Adding image-to-image and inpaint is a [ROADMAP](ROADMAP.md) item.

- **Pictures, checked by eye:** the cat-sign prompt (both signs spelled correctly on both builds), a portrait on both, and an edit that recoloured a coat and
  left the rest alone. `hartsy image -m flux2-klein-9b` gives the portrait pixel for pixel as the HTTP API does.
  The base cat picture has a one-pixel light frame on all four sides; the base portrait and the distilled pictures do not. Cause not traced.
- **Not run:** Vulkan, a LoRA on real 9B weights, SwarmUI, BFL's fp8 files, the KV-cache variant, more than one reference, a card that holds the whole DiT.

### FLUX.3 Klein

[Distilled and Base](../Research/FLUX3_KLEIN_ARCHITECTURE.md) generated real outputs.
Direct BFL DiT comparison covers distilled. Text encoder taps were compared with ComfyUI.
Check Vulkan, actual LoRA files, layout boxes and shared VAE effects on Krea 2 and Lens.
Check shift, Base steps and guidance against the intended implementation. FLUX Kommunity terms apply.

### Open Vision Banana

FunAILab `558ea8a`, code `d457d3f`. Use `open-vision-banana-4b` or `-9b` for the
FLUX.2 Klein Base fine-tunes. Release folders may use `merge_manifest.json`.
The same architecture handles segmentation, inverse depth and normals via prompts.
Weights have FLUX non-commercial terms.

2026-12-02, `6f28f26ec`. Two engine defects found by a matched-noise comparison with diffusers are fixed: LLM-style text encoders took the native FP8 GEMM on SM 8.9+ cards, which rounds every activation to E4M3 (on an RTX 4090 the 4B painted 0 bicycle pixels on COCO 000000065350 where the RTX 3060, the 4090 with `numerics.fp8Native=false` and diffusers painted about 21,000), and prompt padding rows sat at rotary position 1 where the Klein reference uses each row's own index.

**4B, RTX 3060, engine `73dfae50a`:** against diffusers bf16 with the same noise (COCO 000000032887), person IoU 0.946 before the padding fix and 0.994 after, depth MAE 0.085 to 0.0056, normals 22.0 to 6.6 degrees; with diffusers' text features injected the DiT gives 0.997 / 0.0014 / 1.6 degrees, so the remaining gap is the FP8 text encoder's precision.

40 COCO val2017 images (`tools/ovb/build_coco_sample.py` ground truth, pycocotools 2.0.11): **mIoU 0.803** over five objects (person 0.865, car 0.829, bus 0.765, bicycle 0.702, dog 0.855; background 0.956).

The earlier 0.779 used ground truth that is lost; the same engine scored 0.775 on the rebuilt ground truth before the padding fix. Speed on the 3060: 1.87 s/step resident against diffusers 0.43's 1.96; a new-prompt generation 54 s end to end against 66 s.

**9B, RTX 4090, engine `a38c53732`, default settings:** mIoU 0.683 on the same 40 images (person 0.862, car 0.564, bus 0.770, bicycle 0.669, dog 0.550), 25 absent-class paints, no visible class missed; 0.70 s/step against diffusers' 0.69, peak 20.7 GB.

With matched noise the 9B's DiT lane agrees with diffusers (mIoU 0.903 and 0.887 on two images) while the engine's own text features are 11.8% off on content rows: the fp4-mixed Qwen3-8B file's NVFP4 weights are 9.5% from bf16.

**Update, engine `6551c8ec7` (PR #1514), RTX 4090:** with the FP8 Qwen3-8B text encoder (`nvidia/Qwen3-8B-FP8`, the default from alpha.455; `numerics.flux2Qwen8bEncoder` selects `fp8`, `fp8-l6bf16` or `fp4mixed`) the 9B scores mIoU 0.736 on the 40 images (person 0.864, car 0.639, bus 0.770, bicycle 0.681, dog 0.726), against 0.683 with the fp4-mixed file and 0.725 for diffusers 0.43.0 with the bf16 encoder on its own noise (person 0.864, car 0.595, bus 0.757, bicycle 0.737, dog 0.673).

Different noise, one seed per image: read the engine as on par with diffusers. Absent-class paints: 26 for the engine, 25 for diffusers, 19 in common, so they are mostly the checkpoint's behaviour on this protocol.

For the 4B on the same protocol diffusers scores 0.760 against the engine's 0.804 (RTX 4090, engine `b6bba04e1`, default settings; 0.803 on the RTX 3060). The 9B also runs on a 12 GB card by block streaming (RTX 3060: 11.85 s/step, 10.6 GB peak VRAM, about 36.5 GB of host commit).

Added since the first build: instance segmentation (`--mode instance`, GrabCut bit-equal to OpenCV on synthetic inputs; ran on real 4B weights 2026-12-02, no metric recorded), release-folder detection by the release's `merge_manifest.json`, and a FLUX.2 LoRA mapper (maps all 190 units of the real LoRA file, 2026-12-02; intended effect unverified: the file has no trigger word; no LoRA generation run).

Vulkan: one 4B run on the RTX 3060, mask IoU against CUDA 0.998 or better on the classes present.

Through SwarmUI (2026-12-02, separate RTX 4090 instance, engine 2.0.0-alpha.455 from nuget.org, extension #59): one 640x480 depth generation of photo 000000009891 (28 steps, cfg 3.5) dispatched as the 9B, 169–191 s, output checked by eye.

A stale cached model type makes Swarm refuse; extension #59 avoids that without clearing the cache.

## Qwen

### Qwen-Image and Edit 2511

The Q4_K GGUF produced coherent 1024² images. Edit 2511 ran with Q5 GGUF.
Use template-aware encoding, remove the correct prefix and verify the final norm
scale/shift order. See [layer diagnostics](Parity/Diagnostics.md).

### Tatami material maps

The Qwen-Image-Edit 2509 INT8 ConvRot path used local assets on a 12 GB RTX 3060. It produced
five maps each for a synthetic 256² texture and 512² brick and grass photos.
[Whole-image VAE wrapping](../Research/TATAMI_ARCHITECTURE.md#whole-image-wrapping) at `8601e9002`
reduced mean absolute error against the reference on 14 of 15 maps. Brick ambient occlusion
worsened slightly. Roughness still varies by material.

### Qwen-Image 2.1

2026-09-20, 4090. BF16 DiT and VAE plus `qwen3vl_8b_int8_convrot` produced a coherent
1024² result at 25 steps, CFG 1, seed 42. Same prompt and seed with BF16 encoder
gave SSIM 0.993. Check reference editing and LoRA separately. The fused gate/up
split matters for adapters.

### Qwen-Image 2.1 Turbo

The catalog uses Comfy-Org’s fused `qwen_image_2.1_turbo_bf16.safetensors`.
Eight sigmas and CFG 1 are fixed. `QwenImage21TurboTests` covers conversion and defaults.
Check the release scheduler’s dynamic `mu` shift before comparing real weights on GPU.

### Qwen-Image-Layered

Use `-m qwen-image-layered --init-image <image> --layers 4 --layer-resolution 640`.
The FP8 mixed checkpoint takes a Qwen2.5-VL text encoder and RGBA VAE.
The 3060 four-layer run took 15,979 s (50 steps, CFG 4 normalized, seed 7).
One hiker image showed a halo and incomplete subject separation. The 4090 run
at `58c4431a4` took 279 s at 736×544, 23,582 MiB peak, without a quality verdict.
Confirm the 1024 bucket, >4 layers, BF16, consumers and released-weight parity.
An empty prompt is encoded directly. Auto-caption, LoRA, inpaint and ControlNet are missing.

## Additional checkpoints

### Anima

The exact GELU path is compared against ComfyUI. Single-file RoPE NTK scaling
is (1,4,4) for time, height and width. Recheck full 512² output after this change.
The reference adapter passed `AnimaReferenceParityGpuTests` on CUDA at `c1f284ee`.

**LoRA check (2026-10-31, build `c1f284ee`, RTX 4090):** [Haoming02/SuzuRena-Anima](https://huggingface.co/Haoming02/SuzuRena-Anima), file `animaSuzuRena.safetensors` (Apache-2.0, 91,860,344 bytes, sha256 `66dde10c9e18a208d32c20cc752727107d8666fc469dcaad5d9508814aa638ee`), trained for Anima Base-v1.0. It loads as KohyaGeneric with 280 layers and applies to 280 of 280 LoRA-targeted weights at weight 1.0 and 0.5 (512², 30 steps, `er_sde`, cfg 4.5, seed 42). At weight 1.0 the output visually matches the character in the LoRA's own sample (brown hair, white hair bow, white high-low dress, white pantyhose and heels). The same prompt without the LoRA gives a different character. The judgement is visual, on one image per setting; no quality metric is recorded.

### Fibo 2.0

`fibo2-dev` BF16 produced a coherent 1024² image in SwarmUI on a 4090
(2026-10-22, 50 steps, CFG 5, seed 42). `fibo2-dev-int8` versus BF16 on a bicycle
prompt reached 23.53 dB PSNR, below the proposed 25 dB gate. See
[INT8 diagnosis](../Research/FIBO2_INT8_DIAGNOSIS.md).
`fibo2-edit-turbo-int8` is a separate checkpoint. Glyph input needs ComfyUI’s
Aileron font. Check INT8 attention against ComfyUI. CC BY-NC 4.0.

### LongCat-Image

Base, Dev, Edit and Edit-Turbo share a layout. Give an explicit `longcat-image:edit`
or `:edit-turbo` hint when renaming files. On a 3060, Turbo edited a fox to a husky
at eight steps in 584 s. Edit was blurry at eight steps. At 50 steps and CFG 4.5,
a 1184×896 jacket edit took 918 s (2026-12-09). Turbo forces CFG 1.
For the text check, transformers 4.57.1 and 5.x handle padding differently.
Prompt rewrite, LoRA, strength-based img2img and a SwarmUI class remain open.

### Iris-Z

**Built, not yet run on real weights (2026-11-12).** Sperid Labs' FLUX.2 fine-tunes that generate an image and its
depth with one set of weights: Iris-Z-small (FLUX.2 Klein base 9B, Qwen3-8B text encoder) and Iris-Z-big (FLUX.2 Dev
without its guidance embedding, Mistral-Small-3). They are the `iris-z-small` and `iris-z-big` variants of the `flux2`
recipe, told from their bases by the `modality_in.weight` tensor, and have catalog ids of the same names. The weights
carry the **FLUX non-commercial licence**. Architecture and sources: [IRIS_Z_ARCHITECTURE.md](../Research/IRIS_Z_ARCHITECTURE.md).

- **Tasks** (`irisz.task` in the request's `Extra`, `--iris-task` on the CLI): `image` (prompt to image), `rgbd` (prompt
  to image, with the depth in `ImageResult.Depth`), `depth` (the init image to its depth map) and `paint` (an init image
  that is a depth map, to an image). Without the key the task is `depth` when an init image is set and `image` otherwise.
- **Defaults.** 50 steps, true CFG 4.0 (small) or 3.5 (big), 1024². Depth runs 4 steps with the last two clean-depth
  estimates averaged (`irisz.depth_steps`, `irisz.depth_seeds`); `irisz.resolution` picks the 512 or 1024 working size.
- **Output.** `depth` returns the depth rendered as the image (`irisz.depth_format`: `colours`, `depth` or `disparity`)
  and the log depth plane. `rgbd` returns the image plus the plane; the CLI writes `depth.png` beside the image and the
  API adds `depthPng`.
- **Weights.** The release is sharded (4 shards and 18.2 GB for small, 14 shards and 64.3 GB for big, BF16) with a
  `transformer.safetensors.index.json`; the recipe opens the set from any shard, the index or the folder. The
  `empty_prompt.safetensors` beside them conditions every run without a prompt, so those never load the text encoder.
- **Refused by name:** image-to-image and inpaint (the model has no noised-init task), an init image on `image` or `rgbd`,
  a named sampler on `depth`, and colour-coded depth maps as `paint` input. Regions, prompt scheduling and the refiner
  are not declared for these variants. LoRAs merge as for the FLUX.2 bases, untested.
- **Verified so far:** on tiny random weights on the CPU, one grid at the text's sigma reproduces the single-image
  FLUX.2 forward, each grid's sigma, modality row and position reach the output, and all four tasks run end to end
  without a prompt. Depth encoding, ensembles, working sizes and the schedule's `mu` match values worked out from the
  reference's formulas.
- **Not verified:** any real-weight generation, parity against speridlabs/iris-z-sdk (it was not run), the prompted
  CFG path (it needs the text encoder), CUDA and Vulkan, memory at 1024² (twice FLUX.2's image tokens), and Iris-Z-big.
  The big build lacks a quantized variant and uses a different Mistral prompt padding length from the reference.

### MOSS-Image

Use the Base/SFT 5B DiT with Qwen3.5 conditioning and the FLUX.2 VAE.
Up to three references use cached or joint attention. See [tiny comparisons](Parity/Image.md).
The following runs used the base build.

- **Real weights, RTX 4090 (`cuda:0`), 2026-10-20** (Comfy-Org `moss-image-base-1_0-moss-image-base-bf16`, `qwen35_9b_bf16`
  with its vision tower, `flux2-vae_small`; base model, 30 steps, CFG 3, seed 7 unless noted):
  - `MossImageGpuParityTests` (8/8, incl. `Edit_MatchesReference` and `StepGraph_ReplaysEditBranches`), MOSS and reference
    CPU lane (79/79), `MRopeTests` (6/6), and `MossImageComponentTests` / `MossImageParityTests` on the colorize branch (32/32).
  - Text-to-image: on-prompt and coherent at 1024² via the CLI and via SwarmUI (same image, same seed). The CLI logged one
    async-allocation OOM that recovered.
  - Reference edits ("turn the bicycle blue", 1024²): cached, joint (`--reference-kv-cache off`), init-as-Picture-1 and
    two references all run and give coherent images. The base model does not follow the edit, as expected without an edit
    LoRA. The cached run fell back to eager execution after graph-instantiation OOMs. The per-layer cache-size and token-count
    log lines do not print at default verbosity, so those counts are unconfirmed.
  - Colorize (`reference.layout=colorize` with `moss_colorize_ref_v1`, 768² and smaller): the LoRA adds colour to some
    subjects (portrait, teapot, fox, anime) and not others (samurai, landscape, city, interior, ramen stay grey). A no-LoRA
    control stays grey on every subject. The layout runs up to 1792²; 2048² exceeds the 4096-token prompt limit because
    the vision copy is sized to the target.
  - Inpaint (`--init-image` + `--mask`, Auto mode, `--creativity`): the change stays inside the mask (mean difference inside
    about 4 to 28 units, outside 0.1 to 0.3). Visible repaints at creativity 0.9 include a teapot to gold, a fox to a wolf,
    an armchair to red and ramen broth to green. Creativity 0.4 to 0.8 barely changes the image, then 0.9 repaints it. The
    step from 0.8 to 0.9 is sharp.
  - **Still not verified:** the transcription against the torch module (`dump_moss_image_reference.py verify`), the
    Ostris node for edits and the colorize node, the real-weight numeric parity (`dump_moss_image_reference.py real` +
    `MossImageRealWeightTests`), a faithful edit with an edit LoRA, the no-reference A/B against the pre-#458 base, and
    the speed comparison with the Python pipeline.

### Ideogram 4.6 dev

**Built (2026-12-09), run on real weights (2026-12-10).** A variant of the Ideogram 4 family: the same transformer plus a projection for
reference images, no unconditional transformer, 12 steps without guidance. Catalog entry `ideogram4.6-dev` (ValidationPending). The
weights are gated and non-commercial; offering the model to others through an API needs an agreement with Ideogram, so there is no
mirror. Architecture, layouts and licence: [IDEOGRAM_4_6_ARCHITECTURE](../Research/IDEOGRAM_4_6_ARCHITECTURE.md).

- **Use.** `hartsy image "<prompt>" -m ideogram4.6-dev`. A plain prompt or a JSON caption works. `--reference-image` (repeatable) edits or
  combines images; snapback then restores the pixels the edit did not change (`--snapback off` keeps the raw output).
  `--magic-prompt <folder>` first expands the prompt into a JSON caption with Ideogram's LoRA on the Qwen3-VL-8B encoder. On the RTX 3060 (2026-12-15) the real INT8 encoder and the real LoRA wrote a coherent caption for "a fox reading a newspaper on a park bench in autumn". It follows the prompt and adds a second fox, a jogger and pumpkins that the prompt does not ask for. The 4090 runs of 2026-12-10 wrote captions whose text was not checked.
- **Checkpoints.** The INT8 ConvRot file (the catalog's) and the bf16 file ran. The fp8, nf4 and split-attention layouts are tested on
  tiny files only.
- **RTX 4090** (INT8, 12 steps, 2026-12-10): 14 to 16 s for a 1024x1024 image or a one-reference edit with the files in memory, 40 s at
  2048x2048 (peak 21.5 GB). Real step time at 1024x1024: 370 ms on INT8, 745 ms on bf16. A first bf16 run takes 113 s, 75 of them
  reading and uploading the transformer. Both files stay resident at 1024x1024.
- **RTX 3060** (INT8): 512x512 and 1024x1024 images and two edits came out right or as on the RTX 4090. No usable speed figure: the
  disk was busy.
- **Against Ideogram's code** (2026-12-10): two whole 512x512 edits from the same noise and INT8 weights match at 49.4 and 45.4 dB
  ([numbers](Parity/Image.md)). At 512x512 the horse edit came out fully white in both our output and Ideogram's code. The partly white horse (dark mane, tail and lower legs) was seen only at 1024x1024, seed 4201, and is **open**: it is not measured against Ideogram's code.
- **Not run:** Vulkan, ComfyUI side by side, 4096x4096, SwarmUI.

## Conditioning

- SDXL and SD 1.5 ControlNet canny and depth have generation checks. SDXL Union,
  Flux DiT ControlNet and IP-Adapter have separate [variant evidence](Parity/Image.md).
  For segmentation, face and depth preprocessors see [vision](MODEL_STATUS_VISION.md).
- When adding ComfyBlend to an encoder, reproduce empty tokens at the real length and
  hidden-state tap. Kandinsky 5 discards blended hidden states. Check recipe feature flags
  before relying on per-step schedules or mixed embed/weight syntax.
- Recheck SD3.5 Medium 40 steps CFG 4.5, HiDream Dev CFG 1, Anima base 30 steps CFG 4,
  Qwen-Image Q4_K_M 1328², Flux.2 Klein four steps and Boogu Turbo `lcm`.
  Compare Zeta-Chroma shifts 1.88, 3 and 8. Record explicit shift behavior for Flux.2 Dev
  (2.02) and Krea 2 (1.15) separately.
- Deferred coverage includes SenseNova U1.5, JoyImage/Edit, HiDream-O1,
  PixelDiT, PiD and Krea 2 non-turbo.

## Step-cache opt-in

Historical warm harness on a 4090, 2026-07-23. Compare `vram.stepCache` with an
uncached run at the same settings. The gate required visual acceptance and SSIM ≥0.95.
Qwen-Image had no matching SwarmUI pass in this campaign.

| Model | Baseline warm | Cached warm | Speedup | SSIM @ gate |
|---|---:|---:|---:|---:|
| Flux.2 Dev (50 st) | 97.5 s | **39.1 s** | **2.49×** | 0.958 |
| Ideogram 4 (20 st) | 19.5 s | **14.1 s** | **1.39×** | 0.953 |
| Qwen-Image (20 st) | 40.2 s | **33.0 s** | **1.20×** | 0.950 |
| Krea2-Turbo (8 st) | 4.43 s | **3.91 s** | 1.13× | 0.974 |
| Z-Image-Turbo (8 st) | 2.74 s | — **NEGATIVE** | — | — |
