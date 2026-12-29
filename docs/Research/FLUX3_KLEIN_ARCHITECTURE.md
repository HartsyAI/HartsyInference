# FLUX.3 Image Klein

Black Forest Labs' open-weights FLUX.3 image model (released 2026-10-15), about 5.6B parameters: text-to-image,
instruction editing with up to 10 reference images, and native layout boxes, in one set of weights.

Reference BFL `black-forest-labs/flux-3-image-klein` `bfc8889` (Apache-2.0),
ComfyUI `9d1abc0` and diffusers `7db8167`, 2026-12-09. The original ComfyUI comparison used
`a5e95e6`. See [image status](../Checklists/MODEL_STATUS_IMAGE.md) for release coverage.

## Licence and gating

FLUX Kommunity License v1.0. Non-commercial use is free. A "Qualifying User" (under US$5M gross annualized revenue, affiliates
included) may also use outputs commercially and run the model in production to make them, with content filters or output review
and the AI disclosure the law requires (2.a, 2.e). The text does not plainly grant offering the model itself as a paid service;
check with BFL before hosting it commercially. Copies may be redistributed under the same licence with the attribution notice
(3.a, 3.b).

`flux-3-image-klein`, `-base` and `-comfy` are gated (automatic approval after agreeing). There is no Comfy-Org repack. The
upsampler `flux-3-image-klein-pup` is ungated and Apache-2.0. `ml-resources/flux-3-image-klein-comfy` (read at 3ba0f7064) is an
ungated third-party copy of `-comfy`: all twelve weight files had the sha256 BFL's repository lists. The catalog still points at
BFL's repository.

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

## Sampling differences

The published examples use static shift 6.93 (mu = ln 6.93), while BFL subsequently defaulted to 16.
Keep shift, base steps, CFG and prompt expansion fixed when comparing. The ComfyUI templates use
25 steps and CFG 3.5 for Base, 15–16 steps and CFG 1 distilled. Conditional and unconditional prompts
can have different lengths. Append references to both. ComfyUI scales toward 1 MP, BFL preserves
native dimensions up to about 16 MP. An unsized engine edit uses reference one's size.

`Flux3LayoutPrompt` joins trimmed text to JSON rows with `id`, `bbox` and `desc`.
Use `[ymin,xmin,ymax,xmax]` on a 0–1000 grid, Python rounding, and `<obj_N>` references.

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

## Prompt upsampler

A Qwen3.5-9B vision-language fine-tune. It turns the request, with the references when editing, into the full caption the model
was trained on. Greedy, thinking off, at most 3584 tokens, presence penalty 1.5 for text-to-image and 0 for editing. Four
system prompts (`t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`) ship as `system_prompts.json`. Boxes are locked: `bbox.reconcile` puts the
caller's rows back over the answer. The engine runs it on its Qwen3.5 trunk and vision tower (`Qwen35Model`,
`Qwen35VlGenerator`). `hartsy pull flux3-klein-upsampler` fetches it (18.8 GB). On load the projections are quantized to the
widest type that fits the card and cached beside the model. BFL passes each reference through a JPEG at quality 92 first; the
engine does not.

## Real weights (2026-12-10)

RTX 3060 12 GB, Windows. Files, each checked against BFL's own sha256 after the download:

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

### Shift and Base steps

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

Before an edit comparison, ensure the reference survives the post-VAE activation sweep.
`Flux3EditGpuTests` guards the case where the only device copy was released.
The F32 tiny BFL `dit.py` fixture gave max absolute velocity errors of 7.9e-6 guided,
7.6e-6 with two references and 9.5e-6 flow map. Check fused-QKV NVFP4 tile alignment separately.
