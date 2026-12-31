# Image generation and conditioning

[Parity index and scope](../PARITY_VERIFICATION.md)

## DreamLite2 Base and Mobile

[ByteDance weights](https://huggingface.co/ByteDance/DreamLite2/tree/416e6f2ef2136514d7bd036157ce6c31ea2767e6)
are **CC BY-NC 4.0**. [Reference code](https://github.com/bytedance/DreamLite2/tree/14e693540c909b1487de277da860c56971ea0c47)
ran on an i7-9700K with torch 2.6.0 and diffusers 0.44.0. Compared one FP32 forward per variant using
the same saved CPU torch.randn tensors, seed 123, latent [1,32,8,12] then caption [1,7,1024], timestep 650.
Relative L2 errors below are measured against the corresponding unquantized Python prediction.

| Transformer | Base | Mobile |
|---|---:|---:|
| Original widened to F32 | 1.36e-6 | 1.35e-6 |
| Scaled E4M3 | 0.0494 | 0.0488 |
| NVFP4 | 0.1477 | 0.1618 |
| Q4_K_M with F16 outside attention and FFN | 0.1077 | 0.1060 |
| Generic Q4_K_M before exclusions | 0.3263 | 0.3080 |

A second forward packed two ordered references (the latent and its negation) on the same grid. Original
Base measured 1.29e-6 and Mobile 1.33e-6 relative L2 against the matching Python edit forward.
The original-weight rows were rerun after moving linear attention reductions to the backend.
The quantized rows are from the initial implementation.

To check guidance, set `DREAMLITE2_BASE` to the original Base transformer safetensors file and run
`DreamLite2GuidanceTests` in HartsyInference.Diffusion.Tests. It compares the shared down path with
independent predictions for text-only CFG and three-branch editing on a rectangular grid.

Against the first CUDA implementation (25a8fb8e2), the same 512×512 apple prompt and seed below
gave RGB SSIM 0.99984 Base and 0.99960 Mobile on an RTX 3060 (mean over 8×8 blocks and channels).
Attention reduction order changed. The decoder clamp and sharing the guidance down path each
preserved the corresponding RGB bytes in isolation.

On an RTX 5090, the dense CUDA path uses F16 projections, bias-free self-attention QKV packing,
the backend's existing QKV split and norm, reduced-precision attention and F16 TAESD decode.
The residual stream and linear attention reductions stay F32. Set `numerics.highPrecisionGemm=true`
before loading to keep the previous F32 projections and decoder. CPU and packed checkpoints
retain the existing load policy.

Warm generation times in ms for "A red apple on a wooden table", seed 42, batch 1, square output.
Mobile used four steps at CFG 1 and Base used 20 at CFG 7.5. Each cell is the median of two
requests after two warmups, including prompt encoding, sampling and RGB decode. Python ran
the pinned ByteDance pipeline in eager BF16 with torch 2.9.1+cu130. No CUDA graphs.
The baseline is HartsyInference 40ee89406. Results are specific to this machine and prompt.

| Variant | Side | Baseline | Mixed | Python | RGB SSIM vs baseline |
|---|---:|---:|---:|---:|---:|
| Mobile | 1024 | 147.1 | 117.4 | 91.5 | 0.99937 |
| Mobile | 1536 | 317.0 | 256.5 | 155.4 | 0.99944 |
| Mobile | 2048 | 600.0 | 482.3 | 258.6 | 0.99910 |
| Base | 1024 | 952.5 | 737.5 | 515.5 | 0.99966 |
| Base | 1536 | 2073.9 | 1560.3 | 1070.9 | 0.99934 |
| Base | 2048 | 4171.4 | 2992.0 | 1965.0 | 0.99941 |

A portrait and a coastal watercolor at 1024 on both variants also measured 0.99940–0.99979
against F32 projections and decode. Across all ten images the largest mean absolute channel
difference was 0.286 on a 0–255 scale, with individual differences up to 102. Python and C#
use different noise generators, so these SSIM scores only compare C# paths. Higher resolutions
completed successfully but have no training-resolution or general quality guarantee.

The CPU recipe widens packed weights on load. CUDA uses the backend's resident quantization policy.
Some operations still use host buffers. Disk savings do not guarantee memory or speed savings.

On an RTX 3060, the CLI rendered "A red apple on a wooden table" at 256×256, seed 42, for both
variants with original weights, scaled FP8, NVFP4 and all five GGUF presets (Q4_K_S, Q4_K_M,
Q5_K_M, Q6_K and Q8_0). Mobile NVFP4 also completed 1024×1024. Use `quantize --arch dreamlite2`
to keep spatial, time and caption projections dense in GGUF. Both NVFP4 variants rendered on an
RTX 5090 via the CLI. These are generation checks, without kernel profiling in HartsyInference.

A separate ComfyUI test on the RTX 5090 used the same NVFP4 transformer payloads in combined
checkpoints and a locally adapted [community loader](https://huggingface.co/supermind/DreamLite2-comfyui/tree/ab8235faeffaaf1f16e09dee39e5bcf861e021a5/ComfyUI-DreamLite2).
Both variants generated 256×256 images with successful comfy-kitchen NVFP4 matrix calls.
This requires the loader changes outside this repository.

Mobile completed a 64×64 single-reference CPU smoke run. Full image parity, edit fidelity and
SwarmUI integration remain unverified.

### Blackwell kernel and CUDA graph follow-up

RTX 5090, driver 595.112.13, CUDA 13 libraries and cuDNN 9.21 for Hartsy,
PyTorch 2.8.0+cu128 for the same upstream pipeline. All arms ran on one host.
Use the same apple prompt, settings and seed as above. Times are medians of five
warm requests after two warmups in ms. Graph replay is opt-in with
`--set numerics.ditGraph=true` for dense text-to-image. Mobile has just one
replay after two warmup steps and capture, so use eager for the four-step model.

| Variant | Side | 9a2e9baf6 | Eager | Graph | Python |
|---|---:|---:|---:|---:|---:|
| Mobile | 512 | 50.3 | 50.6 | — | 69.7 |
| Mobile | 1024 | 110.2 | 88.7 | — | 98.5 |
| Mobile | 1536 | 229.3 | 188.7 | — | 164.7 |
| Mobile | 2048 | 411.6 | 346.1 | — | 268.5 |
| Base | 512 | 311.0 | — | 235.0 | 259.0 |
| Base | 1024 | 701.7 | 608.4 | 548.9 | 512.5 |
| Base | 1536 | 1338.2 | 1186.3 | 1123.9 | 1095.5 |
| Base | 2048 | 2437.9 | 2168.4 | 2110.4 | 1999.8 |

All measured outputs matched the corresponding original engine RGB bytes with the
same cuDNN version. Both variants also matched at 1152×768 on a watercolor prompt,
seed 159. This comparison excludes edits and quantized weights. Base graph runs
at 1024, 1536 and 2048 reported 3493, 4037 and 5253 MiB of device memory in use
respectively at the end of each of the five measured requests. Peak allocations were not sampled.

CUDA event profiling on the baseline attributed 990 ms of Base 2048 to the 16
linear-attention blocks, 600 ms to the up path and 332 ms to the down path.
Guidance combined on the host took another 110 ms. On Mobile 2048, changing only
the kernels cut the 48 depthwise calls from 19.8 to 8.2 ms and the 64 linear
attention denominator dots from 7.5 to 4.7 ms. Stream events include idle gaps
and instrumentation overhead. Python batches guidance while Hartsy shares the
target's down path and runs the remaining branches separately.

## SD 1.5 / SDXL / SD3.5 / Flux (Dev/Schnell/Krea) / Z-Image / Flux.2 Klein

✅ Clean visual output verified end-to-end.

## SD 1.5 and the FLUX.2 VAE from 16-bit files, on the CPU backend

✅ (one forward, two decodes)

**2026-12-10, against diffusers 0.35.1 in F32 on the same stored values (torch 2.6.0 CPU, `dump_half_precision_cpu.py`, `HalfPrecisionCpuRealWeightsTests`).** Relative RMS: SD 1.5 UNet, one forward at 32x32 latent, 2.6e-6; SD 1.5 VAE decode, 24x24 latent, 1.5e-6 (`v1-5-pruned-emaonly-fp16.safetensors`, sha256 `e9476a13…`); FLUX.2 VAE decode, 24x24 latent, 2.1e-6 (the BF16 file of `FLUX.2-klein-base-4B`).

Before #1768 the same runs gave 1.0, 1.0 and 438. The UNet number is against diffusers with the tanh GELU the engine uses; against diffusers as released it is 3.0e-4. The BF16 Wan 2.1 VAE gives the same bits as its F32 copy.

## FLUX.2 Klein 9B, distilled and base, real weights

(`flux-2-klein-9b.safetensors` sha256 `0975d6b7…`, `flux-2-klein-base-9b.safetensors` `4a54fad7…`) ✅ DiT, schedule and Euler loop, CUDA

2026-12-10, RTX 3060, F16 blocks with 25 of 32 streamed, 512², against diffusers 0.43.0's `Flux2Transformer2DModel` (torch 2.6.0) fed the engine's own noise and prompt features; relative RMS against its fp32 run, its bf16 run beside it (`Klein9BRealWeightParityTests`, `compare_klein_dit.py`).

**Distilled, 4 steps, CFG 1:** the 42 stages of the first forward 2.8e-4 to 3.3e-3 (bf16 2.4e-3 to 2.0e-2); latents after each step 1.9e-4, 8.7e-4, 3.8e-3, 1.4e-2 (bf16 1.4e-3, 8.5e-3, 2.8e-2, 1.1e-1). **Base, 2 steps, true CFG 4:** stages 2.8e-4 to 3.6e-3 (bf16 2.3e-3 to 2.2e-2); latents 6.6e-4, 6.3e-3 (bf16 4.8e-3, 4.7e-2).

The engine is closer to fp32 than diffusers' bf16 at every stage. **Tiny random weights, CPU F32:** both text-to-image loops from BFL's single-file names within 5e-5 a step (`Flux2EditParityTests`).

**Not covered:** the Qwen3-8B FP8 features in these runs (the encoder itself is compared in `tools/ovb/PYTHON_COMPARISON.md`), the VAE, a whole picture against a diffusers picture, the reference-edit path on Klein's own weights (checked by eye only), Vulkan.

## FLUX.2 Klein 4B (plain `Flux2Pipeline`) against diffusers' `Flux2KleinPipeline`

🔧 open

Clean pictures, but three settings differ from the reference, read from both sources on 2026-12-10 and not yet A/B'd: **schedule** mu is FLUX.1's resolution line (1.15 at 1024²) where diffusers uses `compute_empirical_mu` (2.29 at 1024² and 4 steps); **prompt padding** is not masked in the text encoder, so the padding rows the DiT reads differ; **BatchNorm eps** is 1e-5 where the VAE config has 1e-4.

Klein 9B and Open Vision Banana run `Flux2EditPipeline`, which follows the reference in all three. See the [4B comparison task](../ROADMAP.md).

## Qwen-Image-Layered DiT (layer-3D RoPE, is_rgb timestep fold)

against the upstream diffusers transformer, executed 🔬 (tiny CPU DiT; no real-weight reference)

`tools/qwen-image-layered-reference/make_tiny.py` runs huggingface/diffusers `aa974d5c` `QwenImageTransformer2DModel` and `QwenEmbedLayer3DRope` (torch 2.6.0, diffusers 0.35.1 host with shims for `lru_cache_unless_export`, `apply_lora_scale`, the context-parallel plan and `dispatch_attention_fn`, which is re-implemented as plain SDPA), 2 blocks, hidden 128, BF16 weights, CPU F32 (2026-12-09, #1677).

2- and 5-layer cases, 4x6 packed grid: rope tables within 1e-6; DiT relative L2 <= 1e-5 and max abs <= 1e-4 (a reviewer measured 2.9e-7 relative L2 on the 2-layer case). The 5-layer case makes the `max(..., layer_num)` text-start term decide.

Not covered: the real checkpoint against any reference, the RGBA VAE against diffusers (the layered branch and an RGBA encode only run at 64x64 on the real VAE as smoke tests: shapes, finiteness, determinism, alpha reaches the latent), and the pipeline's noise (the engine's generator, not torch's).

## Open Vision Banana reference-edit path

🔬 (`Flux2EditPipeline`, diffusers-layout reader)

Tiny random model (hidden 32, 1 double + 2 single blocks, F32 CPU) against diffusers 0.43.0 (torch 2.7.1, `dump_flux2_edit_tiny.py`, 2026-11-24): target + reference velocity **8e-6** relative RMS, target-only velocity 8e-6, CFG + FlowMatchEuler loop step by step 6.7e-6 then **5.6e-5** after two steps, sigma schedules and empirical mu for 4 (tokens, steps) pairs within 2e-6, diffusers key layout split to the canonical names.

The F32 path initially differed by 8e-6 from both diffusers and float64 (diffusers F32 vs float64 4.5e-7).

Tolerances (2e-5 forward, 2e-4 loop) are set from the measurement. No real weights, VAE or text encoder involved.

**Update 2026-12-02:** the 8e-6 gap is bisected: it is the timestep sinusoid alone (torch's CPU `exp` is one ulp from correctly rounded on one frequency); from diffusers' own sinusoid the forward is 4.8e-7, the float32 floor.

Flow-match sigmas under dynamic shifting are now bit-equal to diffusers 0.43.0 (107 fixture schedules); the loop measures 6.5e-6 / 1.7e-5 / 1.1e-5.

## LongCat-Image DiT, position ids, CFG renorm, sigma schedule

(`FluxTransformer` with `FluxConfig.LongCatImage`) 🔬 (by proxy)

Tiny random model (hidden 32, 2 double + 3 single blocks, 512 text rows, F32 CPU, `LongCatImageParityTests`, `dump_longcat_image_tiny.py`, 2026-12-09) against diffusers **0.35.1** (torch 2.6.0): that diffusers has no LongCat class, so the reference is its `FluxTransformer2DModel` with the pooled branch zeroed, fed LongCat's own `prepare_pos_ids` (text `[0,i,i]`, target `[1,512+r,512+c]`, reference `[2,…]`); LongCat's class (diffusers main `1b352f6e`) was read block by block and matches Flux.

Velocity at sigma 0.001 **9.7e-7** relative RMS (the float32 floor; diffusers' own F32 is 4.3e-7 from its float64); at sigma 0.6 **1.1e-5** to 1.6e-5 for text-to-image and with a reference image, all of it the timestep sinusoid (phase 600 rad, the FLUX.2 parity gap; the small-sigma case shows it).

Position ids equal; the CFG renorm (`cfg_renorm_min` 0, clamp 1) 8e-8 and plain CFG exact; sigmas and timesteps within 1e-6 for the base and Edit-Turbo scheduler configs at 6, 1024 and 4096 tokens.

**Text-to-image prompt path against diffusers' own pipeline (2026-12-10, text encoder only):** diffusers 0.39.0 with transformers 4.57.1 (the Qwen2.5-VL release this checkpoint was made for) and torch 2.6.0, bf16 `LongCatImagePipeline.encode_prompt` on Meituan's repo (sha256 of every file checked against the Hub listing), `tests/python-reference/dump_longcat_image_reference.py --te-only`, compared with the engine's fp8 encoder rows (`qwen_2.5_vl_7b_fp8_scaled.safetensors`, sha256 cb5636d8…) recorded by the denoiser probe (`diagnostics.denoiserProbe=record`, CLI, 512², one step, CFG 4) on the CUDA backend of the RTX 3060 with an engine build of PR 1693's head `5cec66a4c` (squash-merged as `c26ba3b09`), for the same prompt (`compare_longcat_image_rows.py`): the template ids are **equal** (`LongCatImageReferenceTests`, gated on `HARTSY_LONGCAT_REFERENCE`); the 21 prompt rows have mean cosine **0.9993** (minimum 0.9989) and relative RMS 3.7% (maximum 4.7%); the 491 padding rows, identical to each other, cosine 0.9969 and relative RMS 7.9%; the empty negative prompt's 512 rows cosine 0.9968, relative RMS 8.0%.

That gap is the fp8 encoder against bf16; it has not been separated from it (no bf16 encoder runs in the engine here).

**The reference depends on the transformers version:** with transformers 5.27 the same pipeline gives padding rows far from these (mean cosine 0.40 against the engine), because 5.x gives padding tokens sequential rotary positions where 4.57 puts them at position 1; the prompt rows agree either way. The engine follows 4.57.

ComfyUI's convention was not checked. **Unverified:** the edit prompt path (the padded M-RoPE entry equals the transformers-checked padded plain path on a text-only prompt in `LlamaStyleEncoderPaddingParityTests`; the edit reference's Lanczos resize and the vision tower's own preprocessing are not compared), the Edit and Edit-Turbo velocities on the real weights, and the DiT velocity on the real weights against diffusers' own pipeline (not run: this PC had about 13 GB of free RAM, the 12.5 GB DiT does not fit beside other work).

The Comfy BFL conversion is covered by a key-name test on the real file's naming (qkv split, `time_embed`, `.weight` QK norms) and by a real generation: 1024² 20-step CFG-4 on the RTX 3060 (2026-12-09) is a coherent photoreal fox whose sign reads HELLO, so the per-character text path, the encoder rows, the BFL conversion and the VAE work together; that is a visual check, not a numeric parity claim.

The F16 block loop is off for this family (non-finite velocity at sigma 0.85 and below on the real weights, cause not found).

## Open Vision Banana 4B, real weights (segmentation)

🔬 4B zero-shot on the RTX 3060 (fp32 shards narrowed to F16, CUDA), 40 COCO val2017 images, five object classes, one legend, 28 steps, CFG 3.5 (2026-11-25): **mIoU 0.779** over person/car/bus/bicycle/dog, pixel accuracy 0.966, all-background baseline 0.128.

Our protocol, 40 images, instance-polygon GT, not comparable to the paper's 73.9. Script `tools/ovb/eval_coco_sample.py`. Depth and normals on one photo, qualitative only.

**Update 2026-12-02 (engine `73dfae50a`, RTX 3060):** against diffusers bf16 with matched noise (`OvbRealWeightParityTests`, `tools/ovb/PYTHON_COMPARISON.md`), final-latent relative RMS for segment / depth / normal is 0.037 / 0.117 / 0.170 for the engine, 0.022 to 0.063 with diffusers' text features or padding rows; person IoU 0.994, depth MAE 0.0056, normals 6.6 degrees (before the padding-position fix: 0.946, 0.085, 22.0).

40-image sample on rebuilt ground truth: mIoU 0.803 (0.775 before the fix; the 0.779 above used ground truth that is lost). On an RTX 4090 the same commit's text-encoder route test passes at defaults (`LlamaEncoderNativeFp8RouteTests`, 2 of 2).

## Open Vision Banana 9B, real weights (one-image segmentation, depth, normals), RTX 4090

🔬 The blank masks were confirmed correct on 2026-12-02.

Run `run-cedbfa058-20261127-202030` (2026-11-27), engine commit cedbfa058 (from the run log). Three calls: segment rc 0 (216 s), depth rc 0 (175 s), normal rc 0 (122 s); peak memory.used 20,487 MiB (GPU session log). Original records: GPU server `/home/hartsy/evidence/ovb-9b-run/run-cedbfa058-20261127-202030/`.

Checked 2026-11-30 on a copy from the private records artifact `98NcuMtp5tVYiDr3Rj9V5p` (folder `records/run-cedbfa058-20261127-202030/`): `sha256sum -c SHA256SUMS.txt` 45 of 45 OK, with `depth.npy` and `normals.npy` decoded from their base64 text copies first (both match their manifest hashes).

Input `inputs/000000032887.png` sha256 `84d339853dead67a0de0c16385c0daa2c0ddfb1b12fed03a537decfe7cd1ba68` matches. Segment frame 0001 has white masks on the two people in the input. Frames 0002 to 0005 are identical all-off PNGs, sha256 `441da7236f6ffdd8fb4cdfa2d9ce7b8d8df8cf2f7a8e82c530714d92266ce613`.

Segment legend and prompt, verbatim from the run's `commands.txt` (`vision -m open-vision-banana-9b --mode segment -p person\,car\,bus\,bicycle\,dog`): person, car, bus, bicycle, dog. The input shows no car, bus, bicycle or dog.

Depth std 66.40, normals std 68.60, frame 0001 mask count 22,005 (7.2%): all as reported in the GPU session log, not recounted here. The frame-to-class mapping is inferred from frame order.

**Update 2026-12-02 (engine `a38c53732`, RTX 4090, reported by the GPU session):** the blank frames are correct (the image has ground-truth pixels for person only). Determinism: two runs give equal mask hashes; the API returns masks byte-identical to the CLI.

40-image sample at default settings: mIoU 0.683 (0.571 before the FP8-route and padding fixes), 25 absent-class paints, no visible class missed.

Matched-noise comparison with diffusers on two images: DiT lane mIoU 0.903 and 0.887, engine lane 0.629 and 0.528; the engine's text features are 11.8% off on content rows (fp4-mixed Qwen3-8B, NVFP4 weights 9.5% from bf16). Speed 0.70 s/step against diffusers' 0.69.

**With the FP8 Qwen3-8B text encoder (engine `6551c8ec7`, the default from alpha.455):** mIoU 0.736 on the 40 images against diffusers' 0.725 on its own noise; matched-noise image 000000009891 against diffusers: car IoU 0.987, bus 0.955, person 0.982, dog 397 px against diffusers' 625. `LlamaEncoderNativeFp8RouteTests` 3 of 3 on SM 8.9.

## Open Vision Banana 9B through SwarmUI, RTX 4090, separate instance

2026-12-02. Extension #59 head `153f690`. Engine `2.0.0-alpha.455` from nuget.org.

🔬 (one depth generation; output checked by eye; no reference comparison)

Photo 000000009891, 640x480, seed 0, 28 steps, cfg 3.5, depth task. Swarm dispatches it as `open-vision-banana-9b` / Klein 9B: 169–191 s; a 640x480 grayscale inverse-depth map, checked by eye. Stale cache: with a cached null model type Swarm refuses with "Model has no architecture compat class set".

The extension main alone fixes this only on a fresh cache; extension #59 routes the shards without clearing the cache (verified with the stale cache restored). A live Swarm that probed the shards before its extension update may still hold the stale null type; not checked.

## Open Vision Banana 4B, instance segmentation and FLUX.2 LoRA mapper, real 4B weights (2026-12-02; card not recorded)

🔧 (ran; no accuracy metric and no LoRA effect recorded)

Instance segmentation (`--mode instance`, GrabCut) ran on real 4B weights; outputs kept on the PC, not in this repo; no metric in the record. FLUX.2 LoRA mapper: the real LoRA file maps all 190 units. Intended effect unverified: the file has no trigger word, and no LoRA generation run exists.

## Open Vision Banana decoders and prompts

🔬 `OvbDecoder` / `OvbPrompts` against a numpy **transcription** (not a run) of the release's functions at `d457d3f` (`dump_ovb_decoders.py`, 2026-11-24): snap, majority vote, grouped merge (disjoint class sets, global ids), referring foreground, depth luma, normals and validity, benchmark and quickstart prompt strings equal.

Running the release's own code was refused by the sandbox, so a shared misreading would pass; the real-weight run must compare against the release's outputs.

## Chroma1-HD BF16, F16 loop against the F32 loop, empty negative prompt

🔬 (engine against itself; one step)

RTX 3060, CUDA, 2026-12-10, `Chroma1-HD.safetensors` (BF16), 512x512, 1 step, CFG 4, seed 42; the negative prompt is trimmed to 2 rows, which used to take a fused GEMV that ignores the 1/32 damp. Image against the F32 run. **Before** (48a412385): PSNR 24.3 dB, mean difference 13.4 of 255, max 75.

**After** (#1764, code of abd4c9d99): **48.5 dB**, mean 0.53, max 27. One step because the file streams from disk on this card, so this shows the numbers and not the quality of a finished image. Not covered: Chroma Radiance.

## Z-Image Turbo INT8, F16 loop against the F32 loop

(`z_image_turbo_int8_convrot.safetensors`) 🔬 (engine against itself; no reference implementation)

RTX 3060, CUDA, 2026-12-10, `Int8DampRealWeightsMeasurement.ZImageTurbo`, #1764 at 3cd96232b against main 902f827c7: 512x512, 8 steps, seed 42, one prompt. Relative RMS of the latent, first and last step. **Before:** NaN in all 65,536 values from step 1, frame refused.

**After:** 2.2e-3 and 1.0e-1 without a LoRA, 1.8e-3 and 7.2e-2 with a random delta beside the damped weights, 2.9e-3 and 6.2e-2 with it merged. The images were checked by eye. Not covered: a real LoRA file, and Flux, Flux.2, Chroma or Qwen-Image INT8.

## AuraFlow v0.3

✅ Clean on-prompt horse+rider @1024 (`calcuis/aura` fp8, RTX 4090). Two conditioning bugs fixed: Pile-T5-XL attn scale 1.0 + correct `pile_t5xl_spiece.model` tokenizer (see [diagnostics](Diagnostics.md)). 2026-12-16: end/pad ids 2/1 and zeroed padding rows as diffusers and ComfyUI; conditioning compared with diffusers on the CPU (max diff ≤2.5e-5).

Block norms fixed the same day (AdaLN LayerNorm eps 1e-5, LayerNorm QK-norm); the real checkpoint's 36 blocks, norm_out and proj_out match diffusers layer by layer on the CPU within 1.5e-6 relative RMS. The full 20-step picture is compared with diffusers' own pipeline from the same noise (MODEL_STATUS_IMAGE).

## Comfy Tatami

🔬 (Qwen-Image-Edit 2509 INT8 ConvRot)

2026-12-25, RTX 3060, five maps against pinned ComfyUI on one 256² diagnostic and two 512² grayscale textures. Whole-image VAE wrapping reduced mean absolute error in 14 of 15 cases. Brick AO worsened. Mean normal errors 0.207°–0.898°. Height preserved 16 bits, with 0.006525 mean absolute error on brick.

See [per-map measurements and limits](../../Research/TATAMI_ARCHITECTURE.md#whole-image-wrapping).

## Qwen-Image

✅ (20B MMDiT, Q4_K GGUF)

Clean photoreal on-prompt astronaut-on-horse @1024 on the 4090 (Q4_K_M GGUF + Qwen2.5-VL-7B fp8 TE + 16-ch VAE). **4 bugs fixed** (see [diagnostics](Diagnostics.md)): final-layer scale/shift swap (the dominant grid bug), conditioning (template+drop-34 vs raw-512), GGUF rank-2 shape relabel, weight-cast OOM.

Perf: GPU-residency block rewrite 30+min→~13min (per-GEMM Q4_K dequant is the remaining cost). Verified vs ComfyUI `comfy/ldm/qwen_image/model.py` component diff (rope ids / modulation order / attention / patchify all matched).

## Ideogram 4

✅ (9.3B DiT)

Matches ComfyUI's official template (`DualModelGuider` 7 / `CFGOverride` 3, euler, `Ideogram4Scheduler` 20 st, 1024², RTX 4090) on the structured astronaut caption, seeds 4201–4205: same composition class, clean sky, photographic detail. The two RNGs differ, so this is visual, not SSIM.

In-engine F16 vs F32 on the same seed is visually indistinguishable. The template's zeroed-text negative and an image-only negative give near-identical Comfy images.

## Ideogram 4 INT8, F16 loop against the F32 loop

🔬 (engine against itself; no F16 parity)

RTX 4090, CUDA, 2026-12-10, main f8260f80f against #1764 abd4c9d99, 1024x1024, 20 steps, seed 4201, two prompts. INT8 file given on the command line, not confirmed by the log. Mean pixel difference (of 255) of F16 on against F16 off in the same build: main **4.704** and **21.662**, #1764 **2.896** and **7.315**.

F16 off is the same in both builds to within 1 level; F16 on differs between them by a mean of 5.59 and 23.02 (max 220 and 250), and the second prompt's poster has another layout. No NaN; all images look normal.

So the damp factor #1764 adds to the INT8 routes moves F16 towards F32, but F16 is still far from it (max 225 to 243 in either build).

## Ideogram 4.6 dev, whole edits against Ideogram's own code

🔬 (real weights)

2026-12-10, reference `ideogram-oss/ideogram4.6` @8d4685de in float32, engine on the RTX 3060 (CUDA, F16 blocks, INT8 file `065b12b2…`), 512x512, 12 steps, same noise, prompt features and reference tokens, no snapback.

PSNR of the final image with the reference on the same INT8 weights: **49.4 dB** (one reference) and **45.4 dB** (two); with the reference on the official bf16 file (`33efa103…`): 38.9 dB, where the reference's own INT8 and bf16 images are 41.2 dB apart.

Reference tokens against the reference's autoencoder 4.1e-3 relative RMS; text features against an independent float32 decoder 1.6e-2. Not covered: the reference's own text encoder code, text-to-image as a whole image, ComfyUI, Vulkan, snapback against OpenCV.

Numbers: [architecture note](../../Research/IDEOGRAM_4_6_ARCHITECTURE.md).

## Anima

✅ (Cosmos-Predict2 2B)

Clean on-prompt "anime girl with blue hair in a garden" @512 on the 3060 (93.9s, precomputed Qwen3-0.6B embeds).

FFN GELU is exact erf (2026-10-31, `anima-base-v1.0` BF16): DiT block vs ComfyUI `nn.GELU()` 61/61 on CUDA (worst relative 1.7e-4, bound 1e-3; tanh 8/61); text adapter vs ComfyUI on CPU worst relative 7.4e-7 (bound 1e-4; tanh 3.0e-4). Limits: Vulkan is verified at the kernel level only; the generation metrics are proxies.

See [diagnostics](Diagnostics.md).

## Lumina-Image 2.0

✅ (2B NextDiT)

Clean on-prompt "serene mountain lake at sunset, golden light" @512 on the 4090 (53s, Gemma-2 embeds).

**Required the DIFFUSERS-format weights+VAE** (`Alpha-VLLM/Lumina-Image-2.0` transformer/ + vae/) — the local AlphaVLLM original single-file (fused `attention.qkv`, `t_embedder`, `final_layer`) is NOT what the converter/`LoadWeights` expect (split `attn.to_q/k/v`, `time_caption_embed`, `norm_out`).

TestPaths now defaults to the diffusers files.

## ERNIE-Image

✅ (8B fp8)

Sharp full-contrast astronaut-on-horse @512-cfg (std 60.9, grid 0.069; 3060, 7m26s). **4 bugs fixed:** (1) flat-black = BF16 BN stats read as F32→NaN (F32 cast in ctor); (2) general SDPA mask-drop ([B,1,1,Skv] element count matched no SDPA branch → dropped → image tokens attended padded text; emit [B,1,Sq,Skv] + CUDA B·Sq·Skv branch); (3) banding = tiled VAE decode (per-tile GroupNorm + bad overlap blend) → full non-tiled `Decode`; (4) **WASHOUT = `CudaBackend.GroupNormSilu` F32 path didn't cast BF16 affine weights** (Flux.2 VAE ships BF16 GroupNorm weight/bias; F32 activations → bytes reinterpreted as F32 → wrong affine in every VAE ResNet → 4-5× low contrast; the F16/BF16 paths cast, the F32 path was the gap — same dtype-mismatch class as the BN bug).

Transformer was byte-perfect on a std-RATIO diff (the earlier corr diff MISSED the scale error — corr is scale-invariant). Also free TE weights right after encode (3060 OOM fix). TE (Ministral-3B, tap [-2]) + VAE config + tokenizer all confirmed correct (597 condEmb outlier is normal).

## Boogu-Image 0.1 Base

✅ (10B, fp8)

Sharp photoreal astronaut-on-horse @1024-cfg (std 97.8, grid 0.038, ~6min). Fixes: VAE bare-ldm key remap + double-block GPU-residency rewrite (7%→72% util). Qwen3-VL-8B final-hidden conditioning + Flux VAE.

## Kandinsky 5.0 Lite

✅ (BF16)

Sharp snow-leopard-on-peak @512 (std 90, grid 0.084), 64s. 3 fixes: OOM (cast BF16→F16, not F32); BLANK (the F16 fix exposed it); NOISE = **`CudaBackend.LayerNorm` F32-input path didn't cast F16/BF16 affine** → text_proj/pooled_proj collapsed to ~0 → dead conditioning (GENERAL fix, same class as GroupNormSilu).

## HiDream i1 Dev / OmniGen-2

🔬 IN PROGRESS — both load + run-or-nearly; need correctness/perf finishing. HiDream: encoder fixed, block needs proper rewrite. OmniGen-2: 4 bugs (conditioning/artifact/1024-illegal-address/perf).

## Chroma

✅ (8.9B, fp8)

Clean on-prompt astronaut-on-horse @512 (painterly/ink style; `chroma_v1_512_nocfg_20260630_040338.bmp`, 93s).

**Transformer NUMERICALLY VERIFIED** vs diffusers `ChromaTransformer2DModel` on identical fp8 weights: every component corr ≥0.999 (mod_table/approximator corr 1.00000, all 19 double + 38 single blocks ≥0.999, final velocity corr 0.99989).

Root cause of the earlier full-frame noise: a **bad experimental checkpoint** — `Chroma1-HD-fp8mixed-final.safetensors` was symlinked to `/tmp/chroma_dl/do_not_use/…_exp.safetensors`; re-pointing to the proper top-level file → clean image. The transformer was always correct.

## Flux.1 Kontext / Fill / Canny / Depth / Redux

✅ ALL verified e2e via SwarmUI 2026-07-16 (`49.x-local`). Kontext exposed the VaeEncoder padding bug (encode corr vs ComfyUI 0.871 → **0.999993** after the asymmetric-pad fix — see [diagnostics](Diagnostics.md)); Fill conditioning pack unit-tested against the diffusers formulas; Depth uses the in-engine Depth-Anything-V2 (parity **2.9e-7 rel** vs official).

The historical report `image_conditioning_2026-07-16.md` is no longer in this tree.

## Flux-Depth conditioning map

✅ (DA-V2 ViT-L, real photo, full path)

2026-07-16 deferred A/B (Python references; Comfy backends disabled on this box): every stage vs the official DA-V2 impl on a real 810×1080 photo — preprocess **corr 1.000000** (maxAbs 2.1e-4), net-res depth **corr 1.000000** (avg abs 1.3e-4), src-res unit map **corr 1.000000** (maxAbs 4.6e-5), gen-res 1024² flux map vs BFL `DepthImageEncoder`'s bicubic-antialias reference **corr 1.000000 / maxAbs 5.1e-5** (edge-band MAE 2.3e-7 inside a dilated-Canny band covering 75% of pixels).

**Edge-fringe verdict: NOT the annotator** — the map is numerically exact; the former bilinear upsample had ZERO overshoot while BFL's own reference form rings on 0.89% of pixels (maxAbs 0.152 at edges), i.e. FLUX.1-Depth was *trained* on maps with slight bicubic edge ringing.

Fix: flux-mode `PostprocessToUnit` now uses the exact BFL kernel (antialiased bicubic a=−0.5, PIL clip+renorm borders — torch `antialias=True` uses the PIL −0.5 kernel, NOT its non-AA −0.75) via the new shared `Vision/Codec/Resample`; SD-CN min-max mode keeps the official bilinear align_corners=True. vs a ComfyUI-aux DepthAnythingV2 node emulation (INTER_AREA detect-512 + pad64 + min-max uint8): corr 0.9990 — normalization + detect-res differences, not edge structure.

Remaining fringe suspects are generation-side (fp8 DiT at guidance 10), not the map. Tests ~~FluxDepthAbTests~~ + `ResampleTests` (torch-golden); oracles `dump_flux_depth_ab.py` / `compare_flux_depth_ab.py`.

## Flux.1 Redux numeric A/B

✅ (SigLIP-so400m/14-384 + projector)

2026-07-16: engine `SiglipVisionEncoder.EncodeHiddenStates` + `ReduxImageEncoder.Project` vs the diffusers/BFL reference math (transformers `SiglipVisionModel` + `redux_down(silu(redux_up(x)))`) on the real ComfyUI-layout checkpoints, shared preprocessed pixels: hidden states **corr 1.000000**, redux tokens **corr 1.000000 / maxAbs 5.9e-3** (token std 3.01).

End-to-end from the raw image: fixed `SiglipImagePreprocessor` (plain bilinear → HF-parity antialiased bicubic a=−0.5 **with per-pass u8 quantization**; PIL/torchvision materialize a uint8 intermediate — without quantization token corr caps at 0.9966) → tokens **corr 0.999828** vs the torchvision fast-processor reference (PIL itself scores 0.99985 = the practical ceiling; SigLIP patch tokens are hypersensitive: pixel corr 0.9864 → token corr 0.9404 pre-fix).

Strength semantics source-verified: engine pre-scale `multiply × merge` ≡ Comfy `StyleModelApply(strength_type=multiply)` (`cond *= strength`) + `ConditioningAverage` (zero-pads the text-only side, so the lerp scales only the redux rows); diffusers' `prompt_embeds_scale` differs (scales text+image jointly) — Comfy semantics kept, difference documented.

Tests `ReduxParityTests`; oracle `dump_redux_ab.py`.

## ControlNet (SDXL + SD1.5) / IP-Adapter (SDXL std+Plus, SD1.5)

✅ Verified e2e 2026-07-16: canny/depth/openpose preprocessors, multi-net stacking, start/end windows, LDM `control_model.*` layout converter (340/340 key parity vs the diffusers pair). IP-Adapter needed the checkpoint layer-ORDER fix ([diagnostics](Diagnostics.md)) — it had never actually run with real weights.

## IP-Adapter FaceID (SDXL + SD1.5) + ArcFace IR-50

✅ 2026-07-16: **ArcFace w600k_r50 (buffalo_l) cosine 1.000000 / maxAbs ≤6.4e-6 vs onnxruntime** on 3 inputs incl. real portrait crops (`ArcFaceParityTests`, per-stage ~~ArcFaceStageDebugTests~~ all corr 1.0; converter `convert_arcface_onnx.py` folds bn2+features into fc, block bn1 → depthwise-1×1 scale/shift).

FaceID e2e on the 3060: real `ip-adapter-faceid_sdxl.bin` (pickle-loaded, 70 K/V layers) + MLP proj + companion rank-128 kohya LoRA (560 weights merged) + YOLO11-pose eyes+nose → 3-point similarity alignment (deviation from SCRFD 5-point documented in `FaceAlignment`); coherent portrait, **generated-vs-reference identity cosine 0.224** (unrelated ≈0) — ~~IpAdapterFaceIdGenerationTests~~.

Ref-dump gotcha caught: numpy `transpose().astype(order='K')` kept the transposed layout → ORT and safetensors saw different buffers ([diagnostics](Diagnostics.md)). FaceID-Plus/-v2: see the dedicated row below.

## IP-Adapter FaceID-Plus / PlusV2 (SD1.5 + SDXL)

✅ 2026-07-16: `IpAdapterFaceIdPlusProjection` (h94 `ProjPlusModel`: FaceID MLP tokens as perceiver latents over CLIP-Vision-H penultimate hidden states of the aligned 224² face crop; v2 = shortcut `mlp + s·resampler`) — **corr 1.000000 / maxAbs ≤5.0e-6 vs torch float32 reference** on ALL 3 real checkpoints (plus_sd15, plusv2_sd15, plusv2_sdxl), 2 seeded cases × {shortcut off, s=1.0, s=0.6} + IpAdapter-level dispatch (`IpAdapterFaceIdPlusParityTests`; ref `tests/python-reference/ipadapter_faceid_plus_ref.py`, refs in `Output/References/faceid-plus/`).

Shared `ResamplerLayer` FFN switched `Gelu`→`GeluErf` (reference uses exact `nn.GELU()`; tanh gap compounds over 4 residual layers). `FaceAlignment.AlignToTemplate` gained `outputSize` (template ×2 at 224 = insightface `norm_crop(image_size=224)`).

E2e on the 3060: SDXL base + plusv2_sdxl.bin (70 K/V layers, 4 tokens) + companion kohya LoRA (560 weights) + CLIP-Vision-H face crop → coherent portrait, **identity cosine 0.3456** (base FaceID scored 0.224) — ~~IpAdapterFaceIdPlusGenerationTests~~. v1/v2 structurally identical → v2 detected from filename (`plusv2`).

## SDXL Union ControlNet

🔬 (xinsir controlnet-union-sdxl ProMax)

2026-07-16: `ControlNet` union path (`ControlNetUnionFusion`: `task_embedding` + `transformer_layes` fusion transformer + zero-init `spatial_ch_projs` channel bias + `control_add_embedding` control-type MLP into temb) — parity vs diffusers `ControlNetUnionModel` on the **REAL 2.5GB ProMax checkpoint** (CPU, F16 weights upcast F32 both sides, 64×64 latent / 512² control image, cond scale 0.8): **all 9 down + mid residuals corr ≥ 0.9999998, maxAbs ≤ 3.6e-2 absolute = ≤ 5.4e-4 relative to each residual's peak magnitude** (deep residuals reach |values| ≈ 40-75) on canny (type 3, B=1) AND depth (type 1, **B=2** — exercises the reference's cross-batch `batch_first=False` fusion-attention semantic, ported exactly; tokens never interact, so the engine runs the condition token alone — bit-equivalent, keeps CUDA off the host-fallback `Split`).

Loader auto-detects union via `task_embedding`+`control_add_embedding` keys → `ControlNetConfig.UnionControlTypeCount` (8 = ProMax); type ids in `SdxlUnionControlType` (0 openpose … 5 segment, 6 tile / 7 repaint ProMax-only, per xinsir6/ControlNetPlus + Swarm's `ControlnetUnionTypes` list). Plain SDXL CN path untouched.

Oracle `tests/python-reference/dump_sdxl_controlnet_union.py`; tests ~~SdxlControlNetUnionTests~~. Swarm e2e LIVE-VERIFIED 07-17 (canny + depth union types via deployed extension; plain-CN regression clean).

## Flux DiT ControlNet

✅ (union + single-mode)

2026-07-16: `FluxControlNet` adapter parity vs diffusers `FluxControlNetModel` **maxAbs 3.7e-9** on tiny synthetic weights (CPU, both variants: union 2 double + 2 single + mode-token prepend, and plain 2+0 = Union-Pro-2.0 shape).

Real Shakker Union-Pro-2.0 checkpoint (6 double / 0 single / no mode embedder / guidance) loads + constructs (222/222 weights, `RealCheckpoint_UnionPro2_LoadsAndConstructs`). Oracle `tests/python-reference/dump_flux_controlnet.py`; tests ~~FluxControlNetTests~~.

**Real-weight e2e LIVE-VERIFIED 07-17** via SwarmUI on the 4.3GB `flux-union-pro2-instantx` checkpoint (flux1-dev-fp8 base, strength 0.8): contour-locked glass-apple sculpture following the reference shape/position (`FluxControlNetResolver` deployed).

## Boogu-Image-Edit / Qwen-Image-Edit 2511

🔬 2026-07-16: Boogu Edit runs e2e (fp8_scaled conversion, 768², pixel-perfect scene reconstruction) but the edit instruction is ignored. Qwen-Edit 2511: ref-encode VRAM staging regression OOMs 24GB at 768²+. See [current status](../MODEL_STATUS_IMAGE.md).

## Lance-image (ByteDance 3B MoT)

✅ **07-16 backbone parity vs the real `Lance_3B` ckpt + upstream code** (fixed forward, seq 309, CPU F32): pos_ids EXACT vs `get_rope_index`, packed_in 1.4e-7, all 36 MoT layers avg ≤6.7e-4, **velocity avg 1.38e-6 / max 1.3e-5 / corr 1.000000**; tokenizer template segments byte-exact (via tokenizer.json→`HfTokenizerJson`).

Recon bugs: guessed keys (`vae_in`→`vae2llm [2048,48]`, patch (1,2,2)→**(1,1,1)**), QK-norm ships ON, `max_latent_size` 32→64 + ckpt `latent_pos_embed` table, MaPE not applied to T2I, noise split includes vision sentinels, cfg interval (0.4,1] + global renorm, reference's dense-mask branch bf16-casts q/k/v (use the flex path for f32 dumps).

Harness: `dump_lance_reference.py` + ~~LanceRealWeightParityTests~~ + `diff_lance_layers.py`.

## Microsoft Lens (Turbo)

✅ (3.8B MMDiT + GPT-OSS-20B NVFP4 TE + Flux.2 VAE)

**07-16 reconciled vs the ComfyUI reference + e2e on the 3060**: DiT real-weight layer parity vs `lens_turbo_bf16` (CPU F32, synthetic 16×16 grid + 20 txt tokens) — **all 48 blocks + io/final stages corr ≥0.999, sampled stages corr 1.0000000, final velocity corr ≥0.999** (`dump_lens_reference.py` + ~~LensDiffTests~~, assertion-enforced).

Tokenizer byte-exact vs HF `tokenizers` on the checkpoint-embedded tokenizer.json (Harmony wrapper = exactly 97 tokens). E2e: photoreal on-prompt corgi-in-top-hat @1024² (8 steps, cfg 1, seed 42; neighbor-corr 0.993; ~~LensGenerationTests~~, env-gated).

**4 bugs fixed** (see [diagnostics](Diagnostics.md)): norm_out **[scale, shift]** chunk order (scale FIRST — anti-Flux), non-Harmony chat template w/ stale 97-offset strip, tokenizer specials/byte-level/punctuation-merge trifecta, 512-pad + unmasked DiT attention.

TE math (YARN θ=150000/f=32, sinks, sliding-128 alternation, top-4-then-softmax router, interleaved clamp-7 GLU) verified line-by-line vs `comfy/text_encoders/gpt_oss.py`; NVFP4 memory-bounded path intact.

## Zeta-Chroma

✅ (Chroma-derivative, Qwen3-4B caption conditioning, pixel-space)

**CLI catalog-path verified 2026-07-21**: `hartsy image -m zeta-chroma --width 768 --height 768` (`lodestones/Zeta-Chroma`, `zeta-chroma-base-x0-pixel-no-dino.safetensors`), coherent astronaut-on-horse. `--width 1024 --height 1024` (this recipe's own `FamilyDefaults`) deterministically VRAM-OOMs at step 49/50 on this 24GB card (identical failure twice: same 41.2MB allocation, same `ZImageBlock.ForwardSwiGlu` site) — pixel-space activations don't fit at 1024 here; `CliDrivable=true` with 768 as the practical default.

**VERIFIED CLEAN 07-11** (`44.70-local`, carried in `44.71`): coherent astronaut-on-horse, confetti artifact gone, visually comparable to the ComfyUI baseline.

Root cause: **`ZetaChromaDecoderHead`'s `dec_net` in_ln weight/bias were BF16 read as host `float*`** (garbage per-channel affine in all 4 AdaLN res blocks → 32-px RGB confetti); root-caused via `diagnostics.zetaDump` stage dumps vs a torch replay (`dec_h_block0` relL2 1.24, BF16-reinterpret replay matched the engine at 3.5e-3).

Fix = `EnsureF32HostReadable` at load — same bug class as the F-Lite `register_tokens` BF16-as-host-float* bug. Sampling recipe (x0 prediction, uncond-anchored CFG, dynamic shift) was already correct. See [image status](../MODEL_STATUS_IMAGE.md).

## Other image variants

⚠️ mixed

Real-generation and component coverage differ by checkpoint. Full numerical gaps remain per [image status](../MODEL_STATUS_IMAGE.md); the former blanket row duplicated Chroma and retained obsolete Hunyuan loading blockers.

## FLUX.3 Klein

(full + step-distilled flow map) ✅ distilled DiT and text states, CUDA; 🔬 the rest

**Real weights, 2026-12-10, RTX 3060, engine 95477e8c6, distilled BF16** (`c3e9813c…`), against BFL's own `dit.py` (bfc8889) on the engine's text and reference tokens and latents, a 1024² one-reference edit, 16 steps (`compare_flux3_real.py replay`): velocity relative L2 0.62e-2 to 0.91e-2 at steps 0 to 14, 1.89e-2 at step 15.

Text states against ComfyUI 9d1abc0's Qwen3-VL-4B, BF16 on the CPU, one 246-token prompt: relative L2 1.4e-3 over the eight taps. BFL's code on the engine's tokens reproduces BFL's published edit at PSNR 58.1 dB and text-to-image at 40.8 dB.

Hashes, timings and the defect this found: [research note](../../Research/FLUX3_KLEIN_ARCHITECTURE.md#real-weights-2026-12-10).

**Tiny config:** 2026-10-15, tiny config (hidden 128, one block per mode, two joint blocks, fused `qkv`), CPU F32 on F16-rounded weights, against ComfyUI's own `comfy/ldm/flux3/model.py` at a5e95e6 (`tests/python-reference/dump_flux3_reference.py`, `Flux3ParityTests`). maxAbs: precomputed text stream 7.2e-7, guided velocity 3.7e-6, two-reference edit velocity 3.6e-6, flow-map velocity (`ref_time_in`, next-sigma target) 5.0e-6; the gate is 2e-4.

The fused `qkv` goes through `Flux3CheckpointConverter`'s split. 2026-12-09 rerun: 7.2e-7, 3.9e-6, 3.7e-6, 4.9e-6.

The same day BFL's own `dit.py` (bfc8889) gave the fixture's velocities within 7.9e-6 guided, 7.6e-6 edit and 9.5e-6 flow map (`dump_flux3_bfl_reference.py`, CPU F32), and reference-image preparation matched BFL's byte for byte on 8 synthetic images (`Flux3BflRulesTests`).

**Not verified:** Base against BFL's DiT on real weights (it only generates correct pictures), the int8 build numerically, and Vulkan.

## Iris-Z

🔧 (small, big)

2026-11-12, tiny random weights on the CPU: the multi-grid forward reproduces the single-image FLUX.2 forward when its grids collapse to one (max abs difference under 1e-4), and the four tasks run end to end. Depth encoding and schedule values are checked against the reference's formulas.

**Not verified:** real weights, the reference implementation (not run), the prompted CFG path, any GPU backend, Iris-Z-big.

## Ovis-Image

🔬 (7B, Flux-layout DiT, gated MLPs, Qwen3-1.7B text)

2026-12-09. **DiT:** tiny config (hidden 64, 2 heads, 2 double + 2 single blocks), random BF16 weights in the Comfy layout, F32 CPU, against the unmodified upstream diffusers `transformer_ovis_image.py` (`dump_ovis_image_tiny.py`, `OvisImageTransformerParityTests`): relative RMS of the velocity 3.6e-7.

**Layout on the real file:** `compare_ovis_comfy_layout.py` reads `ovis_image_bf16.safetensors` against the official ATH-MaaS diffusers shards byte for byte: single-block `linear1` (value rows first, gate second), double-block `up_proj` / `gate_proj` and the swapped final adaLN halves are equal.

**Text:** engine token ids equal the Hugging Face `tokenizers` ids on the model's own tokenizer.json for 7 prompts (plain, quoted text, Chinese, leading whitespace, a prompt that truncates at 284); the 33 kept rows of the text-rendering prompt on the real `ovis_2.5.safetensors` match a plain-torch Qwen3 forward (`dump_ovis_image_text.py`, `OvisImageTextEncoderRealWeightsTests`, resource-gated) at 1.3e-6 relative RMS, F32 CPU.

**Runs (no reference image, so not parity):** 4090, 1024x1024, 50 steps, resident DiT: "OVIS-IMAGE" paint and "OPEN 24 HOURS" neon both read correctly, 83 s each; 3060, 512x512, 50 steps: "OVIS-IMAGE" reads correctly, 7.4 min; earlier 512x512 4-step images are coherent but weak.

**Not verified:** the full DiT on real weights against diffusers, the text rows against `transformers.Qwen3Model`, named samplers, seamless tiling, the variation seed, speed against the Python pipeline, Vulkan.

## MOSS-Image

🔬 (Base + SFT)

2026-10-16, tiny config (dim 64, 2 heads, 3 joint + 2 text blocks, FFN 96), CPU F32 on F16-rounded weights, against a float64 numpy transcription of OpenMOSS's ComfyUI module (`tests/python-reference/moss_image_numpy_reference.py`, `MossImageParityTests`): maxAbs full velocity (t 500) 5.9e-7, velocity with block 1 skipped (t 937) 8.3e-7, refined text 1.1e-6; the gate is 2e-4 of the peak.

The same fixture passes on Vulkan (llvmpipe), eagerly and through step-graph replay (`MossImageGpuParityTests`). Schedule matches SGLang's goldens; the device Gated DeltaNet prefill matches transformers' tiny Qwen3.5 trunk.

**Edits (2026-10-19):** the transcription gained the Ostris edit layout (two references, grids 2×2 and 1×3); CPU maxAbs joint 7.7e-7, cached keys/values 4.8e-7, cached with block 1 skipped 4.8e-7; the GPU edit and step-graph-replay tests pass on Vulkan on an RTX 2060 SUPER (CUDA cannot load its sm_80 kernels there).

Qwen3.5 image input against transformers' `Qwen3_5Model` on a tiny checkpoint (`qwen35_vl_tiny_reference.py`, `Qwen35MultimodalEncoderParityTests`: one 256² image, interleaved M-RoPE sections 5/4/3): maxAbs 3.7e-5 (peak 4.4), text-only 9.1e-6.

**Real weights, CUDA, 2026-10-20 (RTX 4090):** `MossImageGpuParityTests` 8/8 (edit and step-graph replay included); text-to-image on-prompt via CLI and SwarmUI; reference edits cached / joint / init / two-ref run coherently (no edit LoRA, so no faithful edit); colorize LoRA `moss_colorize_ref_v1` colours some subjects and not others; inpaint changes only inside the mask.

Details in [MODEL_STATUS_IMAGE.md](../MODEL_STATUS_IMAGE.md#moss-image). **Not verified:** the transcription against the torch module (`dump_moss_image_reference.py verify`) and against the Ostris and colorize nodes, real-weight numeric parity (`MossImageRealWeightTests`), a faithful edit with an edit LoRA, the no-reference A/B against the pre-#458 base, and speed against the Python pipeline.

## Krea 2 Turbo

(12.9B single-stream MMDiT, fp8_scaled) — **CUDA** ✅

Clean on-prompt astronaut-on-horse @1024, 8 steps/cfg 1 (Turbo/TDM), via the CLI (`HartsyInference.Cli`, not a synthetic test). Qwen3-VL-4B fp8 text encoder + Qwen-Image VAE.

## Krea 2 Turbo

(12.9B single-stream MMDiT, fp8_scaled) — **Vulkan** ✅

2026-07-30: clean on-prompt astronaut-on-horse @1024, identical prompt/seed/steps/cfg as the CUDA row above, via the CLI on an RTX 4090 — matches CUDA's output.

Root-caused a real `VulkanBackend.DispatchMatmul` bug (M/N derived from `output.Shape`'s rank structure instead of the weight tensor — silently wrong for Linears whose output is shaped `[B,S,heads,headDim]`, exactly Krea2's Q/K/V) that produced ~90%-zero Q/K attention projections at production scale while every downstream op independently validated bit-correct against its own (already-corrupted) input.

**Speed is NOT at parity**: ~322s vs CUDA's ~11s (~29×), a known dispatch-overhead-bound gap (34.4s/step, stable across all 8 steps), not a correctness issue — see `benchmarks/scoreboards/VULKAN.md`.
