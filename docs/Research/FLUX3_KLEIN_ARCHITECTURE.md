# FLUX.3 Image Klein

Black Forest Labs' open-weights FLUX.3 image model (released 2026-10-15), about 5.6B parameters: text-to-image,
instruction editing with up to 10 reference images, and native layout boxes, in one set of weights.

**State on 2026-12-10.** The port landed in PRs #424 and #441. Its tests, parity fixture and this document were deleted in
`e9474bb06` ("clean house") and restored in #1744. It first ran on real weights on 2026-12-10; see [Real weights](#real-weights-2026-12-10).
BFL's reference code, diffusers' pipeline and the released repositories appeared after the port, so the next section compares
the engine with them.

## Gap analysis (2026-12-09)

Read from BFL's code (`black-forest-labs/flux-3-image-klein` on GitHub, bfc8889, Apache-2.0), ComfyUI 9d1abc0, diffusers
7db8167 and the model cards. This section was written before the first run on real weights.

### What matches

BFL's own `dit.py`, loaded with the tiny fixture's weights, gives the fixture's velocities: max |Δ| 7.9e-6 guided, 7.6e-6
with two references, 9.5e-6 flow map (`tests/python-reference/dump_flux3_bfl_reference.py`, CPU F32). By reading, the position
ids, the flow-map target, the eight encoder taps, the prompt template, the padding to 80 and the padding rows' rotary position
agree too.

### What differs

| # | Subject | BFL | Engine | Plan |
|---|---|---|---|---|
| 1 | Schedule shift | 16.0 since 2026-10-17 (62e90b9, "minor inference param change"); 6.93 at release | 6.93, as ComfyUI and diffusers still have | **Kept at 6.93** after the [comparison](#shift-and-base-steps) below; a request's sigma shift overrides it |
| 2 | Base defaults | 50 steps; CFG 4 in the code and README, 3.5 on the card | 25 steps, CFG 3.5 (ComfyUI template) | **Kept at 25 and 3.5** after the same comparison |
| 3 | One reference image | Kept whole: canvas rounded up to 16 and capped at 4 MP, reflect-padded, output cropped back. The output takes its size | Rescaled to about 1 MP, up or down, and centre-cropped | **Done:** `Flux3References`, byte-equal to BFL |
| 4 | Several references | Only scaled down, to at most 1 MP, then centre-cropped | Rescaled to about 1 MP, up or down | **Done:** `Flux3References`, byte-equal to BFL |
| 5 | Edit boxes | Rows with `from`, `src_bbox` and `tgt_bbox`, either box may be null; ids are the caller's | Only `obj_N` rows with `bbox` | **Done:** a table written at the end of the prompt is read as BFL reads it and kept as typed |
| 6 | Prompt upsampler | On by default; BFL says not to use the model without it | None; prompts go in as typed | **Done**, off by default: `--prompt-upsampler default` (`Flux3PromptUpsampler`) |
| 7 | VAE BatchNorm epsilon | 1e-4 (also ComfyUI and diffusers) | 1e-5 | **Done.** About 1.5e-5 relative with the real statistics, so not visible |
| 8 | Low VRAM | n/a | The DiT is all-resident; it is not an `IStreamableDenoiser` | **Done:** blocks stream through `DenoiserPlacement` when they do not fit |
| 9 | Weight layouts | Root single file, `transformer/` diffusers shards, `variants/fp8r`, `variants/nvfp4` | Diffusers names are refused by the converter; `fp8r` is refused because its `weight_scale` has one value per row | **Done:** any shard of a diffusers `transformer/` folder loads; `fp8r` loads widened to BF16, so it saves no memory |
| 10 | Catalog and names | "Klein" is the distilled build and "Klein Base" the undistilled one; files are `flux3-image-klein[-base]-*` | "FLUX.3 Klein" is the undistilled build; no transformer asset; comments name `_sd_` files | **Done:** `flux3` is Klein, `flux3-klein-base` is Klein Base, both int8 with pinned hashes |
| 11 | Timestep dtype | Times are held and embedded in BF16 | F32 | Keep. It explains part of any real-weight difference |
| 12 | Noise | Drawn as `[tokens, 128]`, rounded to BF16 | Drawn as `[1, 128, H, W]` | Parity runs feed saved noise; equal seeds do not mean equal noise |
| 13 | Prompt guide | n/a | The recipe points at `docs/prompting/flux-3.md`; the repo has no `docs/prompting` folder | Affects every recipe; reported, not fixed here |

### Difference from the Flux.2 Klein route

Only the VAE and its latent packing are shared. FLUX.3 has its own parallel attention and SwiGLU block with one gate, separate
early stacks for image, references and text, per-span modulation in the joint stack, a Qwen3-VL-4B encoder with eight taps,
references told apart on the `l` axis (Flux.2 uses the `t` axis) and a flow-map distilled build. It is therefore the `flux3`
family and not a `Flux2Variants` entry.

### Licence and gating

FLUX Kommunity License v1.0. Non-commercial use is free. A "Qualifying User" (under US$5M gross annualized revenue, affiliates
included) may also use outputs commercially and run the model in production to make them, with content filters or output review
and the AI disclosure the law requires (2.a, 2.e). The text does not plainly grant offering the model itself as a paid service;
check with BFL before hosting it commercially. Copies may be redistributed under the same licence with the attribution notice
(3.a, 3.b).

`flux-3-image-klein`, `-base` and `-comfy` are gated (automatic approval after agreeing). There is no Comfy-Org repack. The
upsampler `flux-3-image-klein-pup` is ungated and Apache-2.0. `ml-resources/flux-3-image-klein-comfy` (read at 3ba0f7064) is an
ungated third-party copy of `-comfy`: all twelve weight files had the sha256 BFL's repository lists. The catalog still points at
BFL's repository.

### Files and the RTX 3060

| File (`flux-3-image-klein-comfy`) | Size |
|---|---|
| `diffusion_models/flux3-image-klein[-base]-bf16.safetensors` | 11.1 GB |
| `diffusion_models/flux3-image-klein[-base]-int8-convrot.safetensors` | 5.8 GB |
| `diffusion_models/flux3-image-klein[-base]-nvfp4.safetensors` | 5.3 GB |
| `text_encoders/qwen3vl_4b_bf16.safetensors`, `_int8_convrot` | 8.9, 4.9 GB |
| `text_encoders/qwen3.5_9b_flux3_prompt_upsampler_bf16`, `_int8_convrot`, `_w4a8` | 18.8, 9.7, 6.7 GB |
| `vae/flux2-vae.safetensors` | 0.3 GB |

Expected on 12 GB, from file sizes only: the int8 and NVFP4 transformers fit resident, and the BF16 one needs the block
streaming of row 8. The encoder is freed before the transformer loads. BFL says the int8 files run on 8 GB cards in ComfyUI.

### Prompt upsampler

A Qwen3.5-9B vision-language fine-tune. It turns the request, with the references when editing, into the full caption the model
was trained on. Greedy, thinking off, at most 3584 tokens, presence penalty 1.5 for text-to-image and 0 for editing. Four
system prompts (`t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`) ship as `system_prompts.json`. Boxes are locked: `bbox.reconcile` puts the
caller's rows back over the answer. The engine runs it on its Qwen3.5 trunk and vision tower (`Qwen35Model`,
`Qwen35VlGenerator`). `hartsy pull flux3-klein-upsampler` fetches it (18.8 GB). On load the projections are quantized to the
widest type that fits the card and cached beside the model. BFL passes each reference through a JPEG at quality 92 first; the
engine does not.

On an RTX 3060 (2026-12-10, engine efebc5c33, `q4_k`) it wrote full captions for three of BFL's examples: text only in 22.8 s, one
reference in 24.1 s, two locked boxes in 15.0 s with both boxes kept exactly. The structure matches BFL's published captions and the
words differ.

End to end on the same card (2026-12-10, engine 3df7050ef plus the pipeline release that #1755 merged), `hartsy image -m flux3 --prompt-upsampler
default` on a one-line prompt, 1024x1024, int8: the automatic precision was `q6_k`, the caption took 118 s on a PC other jobs kept busy, and the
picture 119 s. The card peaked at 9.1 GB in use while the caption was written, fell back to 1.4 GB, about what the desktop takes, before the
image model loaded, and peaked at 9.4 GB in the image model. Not run: `native`, `q8_0`, `q5_k`, and a comparison with BFL's Python on the same
weights.

After main commit 75217349b (#1787, 2026-12-11, the staged Gated DeltaNet scan, `numerics.ssmScanStaged`), the caption for the same request and seed changed from the first sentence on: 1,615 characters against 1,695. With `numerics.ssmDeltaV2`, `numerics.ssmDeltaWarprow` and `numerics.ssmScanStaged` all set to false, the caption and the picture are bit-identical to the run before that commit. Only `ssmScanStaged` is new in that commit; the other two switches predate it, and setting `ssmScanStaged` false on its own was not tested.

### Other FLUX 3 open weights

On 2026-12-09 BFL's Hugging Face page lists no FLUX 3 Dev or other larger FLUX 3 image model. Its other FLUX 3 releases are the
`flux-3-action-*` robot models; `flung-8b` (2026-12-04) is a language model.

### Plan

| PR | Content | Rough lines |
|---|---|---|
| 1 | Restore the tests, fixture and this document; BFL cross-check | 1,700, nearly all restored |
| 2 | Rows 3, 4, 5, 7, 9 and 10 | 700 |
| 3 | Row 8, block streaming | 300 |
| 4 | Prompt upsampler in the service, CLI and API | 900 |
| 5 | Real weights: layer diff, shift A/B, 1024 px text-to-image and edits with speed and peak VRAM; docs, lists, changelog | 200 |

## Sources of the original port (snapshot 2026-10-15)

- Model code: ComfyUI `comfy/ldm/flux3/model.py`, detection `comfy/model_detection.py` (FLUX.3 block),
  `supported_models.py` `Flux3` (shift), `text_encoders/flux.py` `Flux3Tokenizer`/`Flux3Qwen3VL`, `nodes_flux.py`
  `Flux3LayoutPrompt`, `nodes_edit_model.py` `ReferenceMultiLatent` — ComfyUI a5e95e6.
- Diffusers port: `transformer_flux3.py` and `convert_flux3_transformer_checkpoint_to_diffusers` in
  `loaders/single_file_utils.py` (diffusers 7ecb1e1, "Flux3 image", 2026-10-15). Used for the diffusers module names
  LoRA trainers emit; the parity reference stays ComfyUI's module, which loads the released files as they are.
- LoRA: SimpleTuner `scripts/extract_peft_lora.py` (a0e7ffa), which wrote
  `terminusresearch/flux-3-klein-image-distilled-lora-extract`; ComfyUI `comfy/lora.py` `Flux3` key map.
- Usage and files: ComfyUI docs `tutorials/flux/flux-3-klein.mdx` (Comfy-Org/docs b800c73) and the
  `image_flux3_klein_*` workflow templates (Comfy-Org/workflow_templates).
- SwarmUI 967f005: class `flux.3-klein` (compat `flux-3-klein`), Flux.2 VAE, `qwen3vl_4b.safetensors` text encoder,
  sigma shift sent to `ModelSamplingFlux` as both `max_shift` and `base_shift`.
- Weights: gated `black-forest-labs/flux-3-image-klein-comfy` (FLUX Kommunity License). Files named in the docs:
  `flux3_image_klein_int8_convrot.safetensors` (full), `flux3_image_klein_sd_int8_convrot.safetensors`
  (step-distilled), bf16 and nvfp4 versions of both, `qwen3vl_4b_int8_convrot.safetensors`, `flux2-vae.safetensors`,
  and an optional `qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors`. Repository layout and hashes are
  unread (gated).

## Architecture

- Latent: Flux.2 VAE (32 channels, BatchNorm stats on the 2×2-patchified 128 channels), /16 per token.
- Text: Qwen3-VL-4B text tower, hidden states `[4, 8, 12, 16, 20, 24, 28, 32]` in HF `hidden_states` indexing
  (ComfyUI captures before layer i), no final norm, concatenated tap-major to 20480. Template
  `<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n` with no think block and no system turn, right-padded
  with 151643 to a multiple of 80.
- DiT: hidden from `attn_out` rows, heads = hidden / 128, every Linear bias-free. One block type everywhere: no-affine
  LayerNorm under a single adaLN `(shift, scale, gate)`, then Q/K/V (or fused `qkv`) and `mlp_in` off the same input,
  Q/K RMSNorm + RoPE, `x += gate·(attn_out(attn) + mlp_out(silu(gate_half)·up_half))`, `mlp_in` = `[gate | up]`,
  MLP ratio 3.0.
- Streams: `content_mode_blocks.{image,image_cond}` and `txt_mode_blocks` (depth each, own modulation from
  `early_stream_modulations`), then `single_blocks` over `[image, references, text]` where each span takes its own
  `single_stream_modulations` row. Image rows use t; references and text use t = 0, so their early stacks depend on
  the conditioning alone.
- RoPE: 4 axes × 32, θ 10000, Flux pairwise rotation. Ids `(t, row, col, l)`: image `(0, 0.5·r, 0.5·c, 0)`,
  reference k `(0, 0.5·r, 0.5·c, −1−k)`, text i `(0, 0, 0, i)`.
- Time: `time_in` MLPEmbedder over the 256-wide sinusoid of 1000·σ (cos first). Final layer: Flux `LastLayer`,
  `[shift, scale]` order.
- Step-distilled build = flow map: `ref_time_in` embeds the sigma the step jumps to and adds it to every time vector,
  so the conditioning streams are per step. The target is the entry after the one nearest the current sigma in
  `sample_sigmas`, the schedule the sampler actually runs (re-spaced or not), for sub-step evaluations too.

## Sampling

- Static flow-match shift mu = ln(6.93) (`shift 1.93586`), no resolution dependence.
- Templates: full 25 steps, CFG 3.5, euler/simple (try 50 for quality); distilled 15–16 steps (4–16), CFG 1,
  euler or er_sde with simple.
- CFG runs cond and uncond separately: prompts are not padded to a common length.
- References: `ReferenceMultiLatent` rescales each image to about 1 MP (Lanczos, aspect kept), VAE-encodes (centre
  crop to /16), BN-normalizes, and appends the latents to BOTH conditionings. Prompts address them as
  `<ref_image_0>`, `<ref_image_1>`, …. BFL's own pipeline keeps references at native size up to about 16 MP.
- Layout: `Flux3LayoutPrompt` appends `prompt.rstrip() + " " + json.dumps(rows, ensure_ascii=False)` with rows
  `{"id": "obj_N", "bbox": [ymin, xmin, ymax, xmax], "desc"}` on a 0–1000 grid (Python `round`), cited as `<obj_N>`.

## Traps

- Padding is masked as keys in the text encoder, and padding rows take rotary position 1 (transformers 4.57's
  `cumsum(mask) − 1` masked to 1). The DiT attends to those padding rows, so their values matter.
- ComfyUI's attention mask ends at the first 151643 in the sequence, real or padding.
- The inference branches of `QKNorm` and `modulated_norm` are comfy_kitchen fusions (`rms_rope`, `adaln`) of the
  plain-torch training branches; the reference dump uses the plain branches.

## LoRA

- Spellings in circulation: diffusers/PEFT under `transformer.` (`transformer.mode_blocks.image.0.attn.to_q.lora_A.weight`,
  SimpleTuner), BFL names under `diffusion_model.` (ComfyUI's generic map), and kohya `lora_unet_` with underscores.
  `Flux3KeyNames` holds the diffusers↔BFL table: `x_embedders`→`emb_in`, `context_embedder`→`txt_in`,
  `mode_blocks`→`content_mode_blocks`, `single_transformer_blocks`→`single_blocks`, `attn.to_{q,k,v}`→`{q,k,v}_proj`,
  `attn.to_out.0`→`attn_out`, `ff.linear_{in,out}`→`mlp_{in,out}`, modulation `.linear`→`.lin`,
  `timestep_embedder`/`target_timestep_embedder`→`time_in`/`ref_time_in`, `proj_out`→`final_layer.image.linear`.
- Diffusers' `norm_out.linear` holds `[scale | shift]` rows; the BFL `final_layer.image.adaLN_modulation.1` holds
  `[shift | scale]`. A LoRA up matrix on it is reordered before merging.
- ComfyUI addresses the halves of a fused `qkv` as `q_proj`/`k_proj`/`v_proj`. The engine always loads them split, so
  an adapter on `qkv` itself is cut into row thirds instead.
- The SimpleTuner extract is SVD over the weights both checkpoints share, so `ref_time_in` is not in it (default
  targets `to_q`, `to_k`, `to_v`, `to_out.0`). Applied to the full build it approximates the distilled weights on the
  guided path; the steps and CFG are the user's to set. ComfyUI a5e95e6 does not map that extract's diffusers names
  for FLUX.3.

## Real weights (2026-12-10)

RTX 3060 12 GB, Windows. Files from the copy named above, each checked against BFL's own sha256 after the download:

| File | sha256 |
|---|---|
| `flux3-image-klein-bf16` | `c3e9813cdd049c831c836b2e9db61150e49a93fc1a4c63b256494642fee0bd7c` |
| `flux3-image-klein-int8-convrot` | `847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2` |
| `flux3-image-klein-base-int8-convrot` | `8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92` |
| `qwen3vl_4b_bf16` | `f0b24fc5c8d7c0ea6ca909da14c20af5cac53f22506be942c6c956f838b9630f` |
| `qwen3vl_4b_int8_convrot` | `32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c` |
| `flux2-vae` (the engine's pinned `Comfy-Org/flux2-dev` file, not the copy's) | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` |

The copy's `vae/flux2-vae` (`868fe7b3…`) holds the same 250 weights byte for byte under other names; only
`bn.num_batches_tracked`, which nothing reads, differs.

Engine commit 95477e8c6, the head of the prompt-upsampler PR at the time (#1755, which holds this code and block streaming).
Captions, seeds, pictures and code from BFL's repository at bfc8889.

**BFL's code on the engine's inputs** (`tests/python-reference/compare_flux3_real.py`). BFL's text encoder needs a newer
transformers than the PC has, so the text and reference tokens are the engine's:

| Check | Result |
|---|---|
| BFL's DiT, sampler and VAE from BFL's noise at shift 6.93, against BFL's published edit `distilled/3_bandana.png` | PSNR 58.1 dB, mean difference 0.10 levels |
| The same, against the published text-to-image `distilled/man_dog.png` | PSNR 40.8 dB, mean difference 0.72 levels |
| The engine's velocities against BFL's DiT on the same latents, that edit, 16 steps, BF16 | relative L2 0.62e-2 to 0.91e-2 at steps 0 to 14, 1.89e-2 at step 15 |
| Text states against ComfyUI 9d1abc0's encoder, BF16 on the CPU, one 246-token prompt | relative L2 1.4e-3 over the eight taps, 6.4e-3 on the padding rows |

The published pictures were made at shift 6.93, before BFL changed the default to 16.

**Generations at 1024x1024.** The pictures follow their captions; the edits keep the photo and add only what was asked:

| Build | Request | Steps | Wall clock | Peak VRAM, net of the desktop |
|---|---|---|---|---|
| Distilled, int8 | text-to-image | 16 | 33 s, files already in memory | 8.2 GB |
| Base, int8 | text-to-image | 25, CFG 3.5 | 410 s | 7.6 GB |
| Distilled, BF16, resident | text-to-image | 16 | 395 s | 10.0 GB |
| Distilled, int8 | edit, one reference | 16 | 136 s | 8.8 GB |
| Distilled, int8 | edit, two references | 16 | 221 s | 9.2 GB |
| Base, int8 | edit, one reference | 25, CFG 3.5 | 331 s | 7.6 GB |
| Distilled, BF16, partly streamed | edit, one reference | 16 | 490 s | 10.5 GB |

`hartsy image -m flux3` with the catalog's own files (int8 transformer, the fp8 `qwen3vl_4b` encoder) gives the one-reference edit 0.25 levels
from the int8 encoder's.

The int8 distilled edit takes about 3.1 s a step; the rest of the wall clock is loading from a hard disk on a PC two other jobs were using.

**RTX 4090, everything resident, 2026-12-10** (engine 7dcb3f4ba, Linux, 1024x1024, one process per picture). The step time is the mean from the
second step on; the peak is the whole card, sampled every 200 ms. These are timings and a look at each picture, not a parity check.

| Build | Steps, CFG | Text-to-image: step, wall, peak | Edit, one reference: step, wall, peak |
|---|---|---|---|
| Distilled, BF16 | 16, 1 | 0.37 s, 83 s, 13.7 GB | 0.77 s, 27 s, 14.9 GB |
| Distilled, int8 | 16, 1 | 0.27 s, 12 s, 9.6 GB | 0.59 s, 20 s, 9.8 GB |
| Base, BF16 | 25, 3.5 | 0.71 s, 66 s, 12.5 GB | 1.42 s, 59 s, 12.5 GB |
| Base, int8 | 25, 3.5 | 0.52 s, 43 s, 9.0 GB | 1.10 s, 39 s, 9.1 GB |
| Distilled, BF16, shift 16 | 16, 1 | 0.37 s, 16 s, 13.2 GB | 0.77 s, 27 s, 14.9 GB |
| Base, BF16, shift 16 | 50, 4 | 0.71 s, 46 s, 12.1 GB | 1.43 s, 83 s, 12.1 GB |

Wall clocks include loading, so a first run of a file is slower than a repeat. Every picture is normal, int8 and BF16 alike, and every edit keeps
the dog, beach and sky and adds the red bandana. The upsampler did not run there.

#### Shift and Base steps

BF16 on the RTX 4090, 1024x1024, the same seed and caption in each pair: one text-to-image (`man_dog`, seed 7) and one edit (`3_bandana`, seed 22). The last
column is the mean difference from the input photo outside the bandana, so lower keeps the photo better.

| Build | Settings | Time of the steps, text-to-image / edit | Edit against the photo |
|---|---|---|---|
| Distilled | shift 6.93 (default) | 5.9 s / 12.3 s | 5.10 levels |
| Distilled | shift 16 | 5.9 s / 12.4 s | 4.44 levels |
| Base | shift 6.93, 25 steps, CFG 3.5 (default) | 18 s / 35 s | 2.12 levels |
| Base | shift 16, 50 steps, CFG 4 | 35 s / 71 s | 2.10 levels |

By eye all eight are clean: the same scene in each pair, correct hands, legs and leash, only the bandana added in the edits. Shift 16 changes details
(the walker's pose, trees, houses) and neither side is better. So the defaults stay, which ComfyUI and diffusers share for the shift, and Base keeps half
the run time. One prompt and one seed per case cannot show a small quality difference. BFL's settings are `--sigma-shift 2.7725887` (the natural logarithm
of 16), and for Base also `--steps 50 --cfg 4`.

**Defect found by this run.** With one reference on a GPU, the encoded reference existed only on the device, and the activation
sweep after the VAE phase dropped it, so the edit was conditioned on zeros and drew a different dog. The same comparison with BFL's
published edit gave 14 dB. `Flux3EditGpuTests` guards the fix.

**Not run:** both nvfp4 files, LoRA, layout boxes and inpainting on
real weights, and Vulkan.

## Engine mapping

Family id `flux3`; variants `base` and `distilled` (structural on `ref_time_in`). Open items are in the gap analysis above.
One from the original port is still unchecked: the nvfp4 128-row tile alignment of a fused `qkv`.

The engine column above describes the state before this series; the plan column says what has changed since. An edit that names
neither side now takes its first reference's size (`IRecipePipeline.DefaultSize`).
