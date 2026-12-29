# Ideogram 4.6 dev

2026-12-09 source snapshot. Read the layout-specific evidence below before selecting weights.

| Source | Revision |
|---|---|
| Reference code `github.com/ideogram-oss/ideogram4.6` (Apache-2.0) | `8d4685de27e2ba222dee8c757842c923f4cbb67d` |
| ComfyUI (`comfy/ldm/ideogram4/model.py`, `comfy_extras/nodes_ideogram4.py`) | `4db96197265414a9a06f6e80221203b706bd8edc` |
| SwarmUI class sorter | `87076abb0affcdfb26eeb79d5c2f2d095b6a3cbd` |
| `ideogram-ai/Ideogram-4.6-dev` | `3293483fef40536b15b2edbb9696ecb870432493` |
| `ideogram-ai/Ideogram-4.6-dev-Comfy` | `d93b2476272e07ca999f8931ed950b7d8691c2ac` |
| `ideogram-ai/Ideogram-4.6-dev-fp8` | `ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72` |
| `ideogram-ai/Ideogram-4.6-dev-nf4` | `9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf` |

## Licence

Ideogram Non-Commercial Model Agreement, last updated 2026-12-09
([text](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)). This is a
reader's summary, not legal advice.

- Non-commercial use is allowed. Commercial use is allowed while total annual revenue, affiliates included, is under US$1 M
  (section 2b), and ends 60 days after the month in which that stops being true (2e).
- Commercial use may not include a **Model Service**: offering the model, a derivative or its inference to third parties through an
  API, SDK, hosting or marketplace (1i, 2c). An end-user interface that gives no programmatic access is not a Model Service.
- Copies may be redistributed only with the agreement and the attribution notice, on terms no less restrictive (3).
- Outputs may not be used to train a model that competes with Ideogram's (7). Surveillance, military and biometric uses are
  excluded (4).
- Anyone deploying it is responsible for content filters suited to the use (4).

Consequences here: local, user-supplied weights; no hosted mirror or repack; the catalog entry names the licence and the gate.
**Open question for the project owner:** whether any Hartsy-hosted endpoint for this model would be a Model Service. That needs an
agreement with Ideogram, not an engineering decision.

The reference CLI screens prompts, references and outputs through Hive's hosted API when the caller supplies keys, and prints a
warning when none are set. The port does not include that client. `docs/safety.md` upstream says it expects anyone serving the model
to run equivalent filters, so the engine docs have to say that the engine does no screening.

## Transformer

Single stream, 34 blocks, width 4608, 18 heads of 256, SwiGLU 12288, AdaLN width 512, about 9.3 B parameters. The block, the
MRoPE (theta 5e6, sections 24/20/20, interleaved), the timestep embedding and the final layer match Ideogram 4 line for line.

- `ref_latent_proj` (Linear 512 to 4608, with bias): the reference tokens' input projection.
- `reference_latent_indicator` (Embedding 2 x 4608): **row 0 is added to every token that is not a reference, text-to-image
  included**, and row 1 to reference tokens. A 4.6 text-to-image forward is therefore not a 4.0 forward. This is the silent
  failure to guard: the image would still look plausible with the term missing.

`ref_latent_proj.weight` is the structural marker that tells the two builds apart (ComfyUI's detection uses the same key).

### Sequence

`[text][reference 1][reference 2]...[output image]`, one segment, so a single prompt needs no attention mask.

| Rows | Content | Position (t, h, w) | Image indicator row | Reference indicator row |
|---|---|---|---|---|
| text, `n` tokens | `llm_cond_proj(llm_cond_norm(features))` | `(i, i, i)` | 0 | 0 |
| reference `r` | `ref_latent_proj(latents)` | `(s, s + row, s + col)` | 0 | 1 |
| output | `input_proj(noise)` | `(65536, 65536 + row, 65536 + col)` | 1 | 0 |

The first reference starts at `s = n`, and each next one at `s + max(rows, cols) + 1`. The extra one is the position Qwen-VL
would give the next image's `vision_start`. All three axes carry the offset.

Positions near 65536 need F32 inverse frequencies; the reference puts the F32 table back after casting the model to BF16. It still
forms the angle itself in F32, where one step near 65536 is about 4e-3 rad. The engine forms it in double. On the tiny fixture that
difference alone moves the reference's velocity by 1.4e-5 to 1.7e-5 relative, which is the whole gap between the two: with the
reference's angle in double too, they agree within 2e-6. The engine keeps the exact table, so a comparison with the released code has that floor.

### Reference tokens

1. Resize each reference with PIL bicubic to sides floored to multiples of 32, shrinking it first when it is above 4096 x 4096
   pixels. Sides must end up between 256 and 8192 and the aspect at most 6:1.
2. Encode with the FLUX.2 VAE and keep the mean. No sampling.
3. Normalize as `(z - shift) / scale` with the fixed 128-entry constants, tiled over the 2 x 2 latent cells.
4. Group **4 x 4** latent pixels into one 512-channel token, ordered (patch row, patch column, channel), channel fastest. One
   reference token covers 32 x 32 pixels, against 16 x 16 for an output token.

### Text encoder

Qwen3-VL-8B-Instruct, text only, 13 tapped layers (outputs of decoder layers 0, 3, ..., 33, 35), hidden-major concatenation to
53248 features. Identical to Ideogram 4.

The chat template depends on the task. Text-to-image ends with `<|im_start|>assistant\n`; **with references that turn is left
out** and the prompt ends at `<|im_end|>\n`. The encoder is causal, so dropping the last three tokens of the encoded sequence
gives the same features, which is how ComfyUI does it.

### Schedule and sampler

`mean = 1.25 + 0.25 ln(pixels / 512^2)`, `t(u) = 1 - sigmoid(mean + 2.25 probit(u))`, clamped to log-SNR -15 to 18, then 12 plain
Euler steps on `linspace(0, 1, 13)`. The loop integrates from t near 0 (noise) to t near 1 (clean). ComfyUI forces the last
sigma to exactly 0 where the reference keeps the clamp (about 6e-4); the engine follows the reference.

### Snapback

Run when the output has the size of the first reference. Per pixel:

1. Mean absolute RGB difference between output and reference, Gaussian blur with sigma 8, threshold 15 (of 255) gives the changed
   core.
2. Distance to the core, over a feather of 60 pixels, through a smoothstep, gives the blend weight.
3. Shade match: the mean CIELAB offset between reference and output in the ring just outside the core shifts the output. It needs
   more than 50 ring pixels.
4. `reference * (1 - a) + output * a`.

The reference uses OpenCV: a chamfer distance (`DIST_L2`, 5 x 5 mask) and a 121-pixel elliptic dilation for the ring. ComfyUI
uses an exact distance for both. The port follows OpenCV's published definitions. OpenCV is not installed here, so that part has no
reference dump yet. Pixels with blend weight 0 are the source's bytes whichever distance is used.

When the caller gives no size, the output is generated at the first reference's size floored to 32 and resized to the exact
reference size before snapback.

### Magic prompt

A separate, optional stage: a LoRA and an `lm_head` on the same Qwen3-VL-8B turn a short request into the JSON caption. The
text-to-image path runs it twice (brief, then caption), the edit path once with the reference images through the vision tower.
The transformer accepts natural language without it.

The LoRA also changes the vision tower (blocks, merger and deepstack mergers), which matters for edits. ComfyUI's release of it is one BF16 file with the
text encoder's names. Neither release has a factor for `lm_head`: Ideogram's adapter file is the size of the same 736 factors in F32 plus a header; the system prompts, sampling settings and tokenizer are only in the `magic_prompt_lora` folder of Ideogram's
repositories.

## Checkpoint layouts

| Layout | Files | Can the engine read it? |
|---|---|---|
| Comfy int8 (`int8_convrot`) | 9.59 GB single file | Yes, resident on the CUDA INT8 cores. It needs the damp fix below. |
| Comfy bf16 | 18.56 GB single file | Yes. |
| Diffusers bf16 | 2 shards | Yes: `FuseSplitAttention` joins `attention.to_q`, `to_k` and `to_v` in that order into `attention.qkv`, and `to_out.0` becomes `attention.o`. Tested on synthetic files only. |
| fp8 | 2 shards, 9.3 GB | Yes, widened to BF16 at load (`DequantFp8RowScaledToBf16`), as the reference does on each call. Each weight carries an F32 scale **per row** (`.weight_scale`, shape `[out]`), and no backend has an fp8 GEMM with row scales. Tested on synthetic files only. |
| nf4 (bitsandbytes, double quant) | 2 shards, 5.7 GB | Yes, through `Nf4CompanionFold`, but it decodes to BF16 at load. There is no NF4 GEMM, so it saves download size, not memory. `nf4_keep_bf16.json` lists layers left in bf16, which the fold passes through. |

**INT8 and the F16 damp.** `Ideogram4Block` scales two projections by 1/64 through `Tensor.Fp8ScaleFactor` and gives the norm after
each a matching epsilon, so their raw outputs fit F16. The INT8 routes did not read that factor, so on an INT8 checkpoint the epsilon
changed and the damp did not happen. Z-Image INT8 made no image because of it. #1764 fixes the routes.

**The real INT8 file** (`diffusion_models/ideogram_4.6_int8_convrot.safetensors`, sha256 `065b12b2...42d5af`): 903 tensors. 866 of them have the
names, shapes and dtypes of Ideogram 4's INT8 file; 37 are new.

- `ref_latent_proj.weight`, `ref_latent_proj.bias` and `reference_latent_indicator.weight`, in BF16.
- `layers.N.attention.comfy_attention.config`, one per block. 27 name `comfy_kitchen_int8`, ComfyUI's INT8 attention; 7 hold an
  empty list. They are not weights. The loader drops them and logs the count, and the engine runs its own attention.
- In each of the 34 blocks, `adaln_modulation`, `attention.qkv`, `attention.o` and `feed_forward.w1` to `w3` are INT8 with ConvRot groups of 256
  and a scale per row. Everything else is BF16. None of the 204 descriptors sets
  `full_precision_matrix_mult`.

Against the official bf16 file, the 257 unquantized tensors are identical and each INT8 weight is within 1.3 % relative RMS (0.8 % to 1.3 % for the
worst layer of each kind), with the rotation undone by code written from the format's definition (`ideogram46_real_weights.py weights`, all
204 weights, 2026-12-10).

**Where the test files came from.** The official repository is gated. The INT8 file used here is from the ungated copy
`visualbruno/Ideogram-4.6-dev-Comfy` @9428166, and is used because its sha256 equals the one the official repository publishes for the same file
(@d93b247, read through the model API with `blobs=true`). The bf16 file
(`33efa103...7b30d29`) is from `prithivMLmods/Ideogram-4.6-dev-GGUF` @dd10609, under the same rule. The catalog keeps pointing at the official repository. Repacks that were quantized
again or have another hash are not used.

### Side models

The ComfyUI repository's `qwen3vl_8b_int8_convrot.safetensors` has the same sha256 as the engine's `SideModels.Qwen3VL_8B_QwenImage21`,
which is ungated, and its VAE has the same sha256 as `SideModels.Fibo2Vae`. Only the transformer is gated. The recipe uses `SideModels.Flux2Vae`,
which Ideogram 4 already fetches: 250 of its 251 tensors are the official file's byte for byte under diffusers names, and the last is the
unused `bn.num_batches_tracked` counter.

## Comparison with Ideogram's code on the real weights

2026-12-10, `tests/python-reference/ideogram46_real_weights.py` with the inputs `Ideogram46RealWeightsTests` saves, reference commit `8d4685de`. Ours ran on the
RTX 3060 through CUDA; the reference transformer ran unmodified in float32.

**Whole edits.** 512 x 512, 12 steps, the engine's noise, prompt features and reference tokens on both sides, no snapback. The reference side used its own
schedule, transformer and autoencoder.

| Edit | Reference weights | PSNR of our INT8, F16 image | Mean change from the source, theirs and ours |
|---|---|---|---|
| "Change the horse from brown to white." (one reference) | the same INT8 file, dequantized | 49.4 dB (mean difference 0.30 of 255, max 31) | 20.54 and 20.53 |
| the same | official bf16 | 38.9 dB | |
| The rider in front of a poster's lake (two references) | the same INT8 file, dequantized | 45.4 dB | 11.57 and 11.48 |

The reference itself moves by 41.2 dB between the INT8 and the bf16 file, so most of the 38.9 dB is the quantization. On the two-reference edit both sides show a
calm lake and leave out the poster's mountains.

**The parts.**

| Part | Relative RMS |
|---|---|
| Reference tokens against the reference's autoencoder | 4.1e-3 (one image), 3.1e-3 (two) |
| Text features (13 layers) against a float32 Qwen3 decoder written from the model's definition, on the same INT8 encoder file | 1.5e-2 to 1.6e-2 over all; at most 9.2e-3 for every layer but the last, where it is 9 to 10 %, most of it in the first, prompt-independent token |
| One velocity at t = 0.3, two references, real prompt: bf16 in F16 and F32, INT8 in F16 and F32 | 6.2e-3, 7.2e-3, 2.8e-2, 2.7e-2 |

The reference's own text encoder code needs a newer `transformers` than is installed, so the text features have no run of the reference behind them. The prompt
tokens equal the released tokenizer's.

The pinned SwarmUI sorter recognizes the shared Ideogram 4 keys. Use
`ref_latent_proj.weight` to distinguish 4.6. See [image status](../Checklists/MODEL_STATUS_IMAGE.md) for supported checkpoints.
