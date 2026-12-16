# Model Bring-up Troubleshooting — consolidated reference

> The single place to look when a **new** model port is wrong, crashes, or is slow. Every entry is a
> real symptom → cause → fix distilled from bring-up work across the diffusion, LLM, audio, video,
> world, 3D, and vision stacks. Organised by theme so you can jump to the class of bug you're seeing.
> Ephemeral run-logs (dates, wall-clock, seeds) were dropped on purpose — only the reusable lesson is
> kept. Deep original journals live in git history (the old `PHASE_*_DEVIATIONS`, `*_GRIND`,
> `*_HANDOFF` files) if you ever need the blow-by-blow.

**How to use:** find the symptom (black image, word-salad, NaN, "GPU idle", garbled-but-plausible
output), read the matching section, then confirm with the [parity-debugging methodology](#parity-debugging-methodology)
at the bottom. When math is proven but output is wrong, suspect **encoder tap/order → tokenizer →
real-weight converter**, *not* the DiT/backbone.

---

## Parity-debugging methodology

Before trusting any test run on a GPU: a run whose test host crashed still ends in `Passed!`. See the entry on
that under [Correctness & verification discipline](#correctness--verification-discipline); it applies to every
backend and model.

**The layer-by-layer bisect (the workhorse):**
1. Build a Python reference (venv) that dumps: initial noise, text embeddings, per-step latents
   (binary + mean/std/min/max JSON), final latent. Run C# with Python's **saved** noise/embeddings —
   compare with **shared noise tensors, never by matching seeds** (C# Box-Muller ≠ PyTorch RNG).
2. Isolate a single forward pass; if it diverges the bug is in the model, not the scheduler.
3. Hook every layer in Python, step C# one layer at a time, find the **first divergent layer**.
4. Sub-layer decompose that layer (GroupNorm / proj_in / LayerNorm / QKV / reshape / logits / softmax
   / out-proj / FFN).
5. Re-run to confirm all layers match (`avg_err < 1e-3`, ideally `< 1e-4`).

**Expected FP32 tolerances** (exceed by 10×+ = real bug, not FP noise):
element-wise `<1e-7`; GroupNorm/LayerNorm `<1e-6`; Linear/Conv GEMM `<1e-5`; full attention block
`<1e-4`; full UNet/DiT pass `<1e-3`.

**The timestep sinusoid is off the FP32 floor by itself, and a float64 reference does not show it.** Its phases
reach hundreds of radians (timestep × frequency), where one float32 ulp is 6e-5 rad, so one frequency that rounds
an ulp apart moves its `(cos, sin)` pair by 6e-5. Float32 `exp` is not the same in every library: at 256 channels
`MathF.Exp` is correctly rounded on all 128 frequencies (Windows x64), torch 2.6.0's CPU `exp` on 122, numpy
2.5.4's on 75. That alone puts `DiTUtils.SinusoidalTimestepEmbedding` 5e-6 relative RMS from diffusers and the
velocity of a tiny DiT about 1e-5 from it. diffusers builds the sinusoid in float32 even in a `.double()` model
(`get_timestep_embedding`: float32 `arange`, `timesteps.float()`), so its float64 run carries the same table and
the gap looks like an engine error against both. Neither table is the more accurate one (each is 5e-6 to 6e-6 from
the exact table). To bisect past it, feed the reference's own sinusoid and compare the stages after it; a timestep
that differs by one ulp (a scheduler sigma) has the same effect on every high-frequency phase. (FLUX.2,
2026-12-01: an unexplained 8e-6 was this; from diffusers' sinusoid the forward is 4.8e-7. Dumper:
`tests/python-reference/dump_flux2_edit_tiny.py --stages`.)

**Vision bisect variant:** write a Python forward using the **same folded weights** (isolates C# impl
vs weights/converter); dump the preprocessed input to disk so C# reads identical bytes; run C#
layer-by-layer; **check actual checkpoint tensor shapes against assumed shapes** before debugging
numerics (channel-width assumptions are where it breaks).

**Conditioning-inert output (well-formed but off-prompt): bisect the DIFFERENCE, not the state.**
When output is sharp and coherent but ignores the prompt, comparing absolute per-layer states against a
reference will not find it — on a quantized checkpoint those drift a few percent from GEMM ordering alone, which
swamps the signal. Instead run **two different prompts through each engine** and compare the per-layer
`Δ(A,B)`. A block where the reference's `Δ` is large and yours is small is the defect, and the ratio is readable
even when absolute states differ. (LTX-2.5, 2026-08-12: absolute states, gate, `q_shift`, `q_scale` and
`|attn2|` all matched the reference at block 0, while `Δ(A,B)` was 8–13× too weak at every block — the bug was a
timestep fed to the cross-attention's K/V modulation at the wrong scale.)

Partition it first, cheaply, before touching the model:
- Zero the **whole** conditioning. If the output barely changes, the conditioning is inert — the fault is in how
  it is consumed, not in the text encoder.
- Ablate halves of the conditioning (real tokens vs learned registers/padding) to see which half carries.
- Sweep guidance to 1 and to 10. Identical output at both rules out CFG wiring.
- Change the seed. A completely different scene confirms the model is sampling from its prior.

**Before believing ANY single-draw symptom on a generative model: sweep seeds, and check what your metric
actually measures before trusting it.** A metric can be stable and reproducible while measuring the wrong
quantity (mean pixel |Δ| measures luminance, not semantics — two dark scenes will always score close
regardless of prompt adherence), and a signature can be real and reproducible without being the defect (a
per-feature std well off 1.0 can be a genuine, harmless property of a healthy latent). A retraction needs the
same evidentiary bar as the claim it retracts — one contradicting seed out of a handful is not proof there's
no bug, any more than one bad seed was proof there was one.

**Higher-order lessons:**
- A passing **synthetic-weight** parity harness proves the backbone MATH, not the encoder or the
  real-weight load. Math-proven but image wrong ⇒ suspect encoder concat/tap order → tokenizer/chat
  template → real-weight converter, in that order.
- **Backend A/B (CUDA vs Vulkan)** instantly eliminates "model logic is wrong" as a hypothesis class
  (they share the model, not the kernels).
- **All-step tracing for any "works once, fails on iteration N"** — accumulation/threshold bugs are
  clean at step 0; don't trust the previous step's clean trace.
- Read what the trace SAYS: `INF` (not NaN) ⇒ an operand went Inf going in ⇒ points at an F32→F16
  cast. A **step-dependent** NaN is a threshold crossing (F16 65504, F32 3.4e38), not a logic bug —
  chart the suspect tensor's magnitude across steps. One bad element per token in an attention output
  localizes to one `(head,dim)` column of V (`softmax·V` smears one Inf V element across every query
  row).
- For asymmetric/dual-network CFG, **`cfgΔ` proves nothing** (nonzero from the weight difference alone
  even if text is ignored). Build a real conditioning probe: same network, real vs zeroed text.
- Diffing directly against **ComfyUI's `comfy/text_encoders/*.py` / `comfy.sd.VAE`** is one of the
  fastest ways to localize a porting bug.
- **Never trust "tests pass" = "output correct" — visually inspect.** Numerically-plausible output
  (right ranges, no NaN) can be completely wrong. Keep known-good reference images.
- **Conditioning paths are stricter than denoising paths** — img2img re-projects latents onto the
  manifold and hides encoder errors that Kontext/Fill/IP-Adapter amplify. Pick test images with large
  flat regions plus fine texture (content-dependent triggers make a systematic bug look flaky).

---

## Tokenizer & text-encoder gotchas

- **CLIP/OpenAI BPE needs the regex pre-tokenizer + `</w>` suffix + EOS-padding.** The 2-arg
  `Microsoft.ML.Tokenizers.BpeTokenizer.Create(vocab,merges)` runs generic byte-level BPE and produces
  character-level garbage. Use the long-form overload with `RegexPreTokenizer` (CLIP `pat`),
  `LowercaseNormalizer`, `endOfWordSuffix="</w>"`, and **pad with EOT (49407), not 0** (CLIP pad==EOS).
  Smoke test: encode `"a photograph of an astronaut riding a horse"`, assert first 10 IDs match HF.
  SDXL tolerated corrupted tokens; SD3 did not.
- **Apply the chat template for LLM text encoders.** Z-Image/Qwen3: raw `Encode(prompt)` vs
  `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` conditions the model on a
  distribution it never saw. The `<think>` block varies by model (Qwen3-VL-Instruct emits none;
  Flux.2-Klein's Qwen3-text template does) — it's causally appended so it can't corrupt prompt-token
  hiddens; minor vs other bugs.
- **Penultimate vs final hidden state matters a lot.** Z-Image wants `hidden_states[-2]` (raw, no final
  RMSNorm): post-norm `abs_mean≈1.25` vs penultimate `abs_mean≈6.4`. Feeding post-norm sends every
  downstream layer off-spec.
- **Multi-layer tap concat ORDER (tap-major vs hidden-major) is load-bearing and survives every math
  diff.** Ideogram 4 (13-layer Qwen3-VL): upstream/ComfyUI build **hidden-major** (`c = hidden*K + tap`);
  a **tap-major** default (`c = tap*H + hidden`) transposes the projection's input columns → "coherent
  image, ignored prompt." For single-tap (K=1) the layouts are identical, which hides it.
- **Filter padding tokens out of caption embeddings.** Diffusers slices `embeds[mask]`; passing full
  padded `[1,64,2560]` feeds garbage pad-position hiddens (LLM hallucinations at causally-blind pads).
  Also unmasked T5 padding (~120 PAD tokens) dilutes the caption — truncate to real tokens.
- **When the DiT reads the padding rows, their rotary position is part of the model, and "what transformers does" has two
  answers.** A decoder called with `attention_mask` and no `position_ids` (Qwen3 in diffusers' `Flux2KleinPipeline` and in
  iris-z-sdk) counts positions `0..L-1`, so each padding row sits at its own index. Qwen3-VL's `get_rope_index`, and
  ComfyUI's `Flux3Qwen3VL`, use `cumsum(mask) - 1` masked to 1, so every padding row sits at position 1. Padding keys are
  masked either way, so the real tokens match under both and only the padding rows differ. With no text mask in the DiT
  that is enough to move the picture: OVB 4B with position 1 was 0.78-0.95 relative RMS off on the padding rows and 22° off
  on normals, while the real tokens matched to 3e-3. Read the reference's encoder *call* per family and pick
  `TextEncoderPadding.SequentialPositions` or `MaskDerivedPositions`; do not copy the sibling family's. Symptom of the wrong
  one: all padding rows identical (position 1) where the reference's differ, or the reverse. Compare the features over
  rows `[valid:L]` separately from `[0:valid]`; a whole-tensor or valid-only comparison hides it.
- **Padding rows amplify encoder precision, in the reference too.** A pad token at an untrained position is numerically
  loose: on the OVB prompts diffusers' own bf16 Qwen3-4B is 0.04-0.16 relative RMS from fp32 on the padding rows (0.008 on
  the real tokens; per-row median up to 0.07 against 0.01), and that alone moves diffusers' final latent by 0.03-0.12. The engine's
  fp8-mixed encoder file is about 4x bf16's per-row error on every row, which becomes 0.24-0.40 on the padding rows. So a
  bound on "engine against a bf16 dump" can be out of reach with a correct encoder, and a quantized encoder that looks fine
  on the real tokens may not be. Before blaming code: run the engine once with the reference's own encoder weights, and
  measure the reference against itself with fp32 text features injected (`dump_ovb_reference.py --inputs-from`). An
  aggregate over the real tokens is dominated by the few large-norm rows; compare per-row medians.
- **A `ProjectionDim=0` preset silently disables pooled output.** SD3 CLIP-L needs `ProjectionDim=768`;
  reusing SDXL's preset (falls back to SD1.5's `ProjectionDim=0`) returns null pooled → NRE in
  `ConcatPooled`. (SD3.5 CLIP-L `text_projection` is 99.9999% zero by design — still must project.)
- **Moonshine-streaming HF reference silently skips the sliding-window mask when no `attention_mask` is
  passed** — parity looks broken (cosine ~0.86) despite a correct port. Fix: pass an explicit all-ones
  mask.
- **`Qwen2Tokenizer.Decode` leaks the GPT-2 byte-level marker `Ġ`** — strip it.

---

## Attention / RoPE / multi-head parity

- **RoPE tables come from `Core/Rope`; a family owns only its positions.** Per-axis plans (`RopeFrequencyPlan.Create`),
  M-RoPE plans (`CreateSectioned`), rows (`MultiAxisRopeTables`) and device tables (`RopeTableCache`) serve FLUX/Chroma/
  Krea 2/HiDream, Anima, Qwen-Image (2.1), HunyuanImage/Video, Z-Image/Lumina 2, Kandinsky 5, MOSS, Stable Audio,
  OmniGen 2/Boogu, Lens, Wan, ERNIE-Image, Ideogram 4 and Lance. `RopeFamilyGoldenTests` pins every one against digests
  of the pre-migration code; a deliberate numerics change recaptures that fixture. Left model-owned on purpose: LTX and
  LTX-2 (`theta^linspace·π/2` schedule, front identity pad), AxialRope2D and SeedVR2 v1 (pixel schedules), F-Lite and
  ControlFoley (float32 angle math), MiniMax-H3 (checkpoint `inv_freq`, double positions), Cosmos3D (no users), and the
  audio Qwen3-TTS and AuK ropes (TTS output is not seed-reproducible, so no identical A/B guards a move).
- **diffusers `attention_head_dim` is a TRAP — it means head COUNT, not head dim** when
  `num_attention_heads` is unset. SD1.5 `attention_head_dim=8` = 8 heads (head_dim=40), not 40 heads of
  dim 8. Wrong split → 2.24× too-large attention scale and ~56% signal dampening. Print `model.attn.heads`
  and check actual Q/K/V reshape dims before writing config.
- **Self-attention must norm K/V from the SAME normed tensor as Q.** Bug: Q from `norm(hidden)`, K/V from
  raw `context`; for self-attn (`context==hidden`) both must use normed. Fix: `ReferenceEquals(hidden,context)`.
- **GQA needs SEPARATE Q and K head counts.** A rotate/kernel taking one `numHeads` for both writes OOB
  on K and under-rotates Q (OmniGen2: 21 vs 7 heads).
- **RoPE that a block applies internally can't be "applied externally."** RoPE acts on Q/K after
  projection; if the block computes Q/K, the block must rotate them. A "None/external" mode silently
  means *no* positional encoding.
- **Same reused block class → don't split into separate C# classes that silently drop plumbing.**
  Z-Image reused one block for context_refiner/noise_refiner/layers; splitting the `modulation=False`
  path dropped RoPE from context_refiner → 7-orders-of-magnitude layer error, glitch banding.
  Image-only attention with a shared frame index is rotation-invariant (offset cancels in softmax) so
  noise_refiner masked it; caption tokens with per-token frames did not.
- **PSA/specialized attention may not be standard SDPA.** YOLO11 C2PSA: Q/K have
  `key_dim = head_dim*attn_ratio`, V has full `head_dim`; spatial axis is second-to-last; a depthwise
  3×3 positional encoding is added to V. Check QKV output channels against `3*total_head_channels`.
- **Recurring RoPE-family bug patterns** (each surfaced as fluent word-salad or instant EOS, not a
  crash): interleaved vs split-half RoPE; wrong attention scale (`1/√head_dim` vs `1.0` vs `1/√8`);
  `up·silu(gate)` MLP half-order; DenseGeneral/`[in,h,k]→[out,in]` transposes; missing
  `cache.AdvanceLength()`. Concrete cases: Zonos (interleaved RoPE + MLP half-order + `1/√head_dim` +
  channels-first vs channels-last prefix → instant EOS); Dia (split-half RoPE + scale 1.0 + prefix +
  missing cache advance); Qwen3.5 Gated DeltaNet (missing `q *= 1/√head_dim` before the recurrence).
- **Flat grey or garbage only at some resolutions (1280×720 but not 1024²) = UNet size bookkeeping.** A 3×3 stride-2,
  pad-1 conv yields `ceil(n/2)` (45 latent rows → 23), and the up path must resize to the skip it concatenates
  (`UpsampleNearest2DToSize`), not double (23 → 46 ≠ 45). Check any `h / 2` allocated for a stride-2 conv and any
  `×2` feeding a skip concat; latents whose size is a multiple of 8 never exercise either.
- **Un-normalized V + an F16 attention fast path = threshold NaN.** Microsoft Lens RMS-norms Q/K but not
  V; its residual stream is architecturally huge (`max|V|` 18940→71583 across forwards), crossing F16's
  65504 → solid black. Fix: never let such V reach an F16 row. Lens's attention asserts no F16 bound and takes the
  BF16 grant (F32's range); `numerics.sdpaF16`, which forces F16 for every caller, is refused there (`AttentionNumerics.WideRange`), so it no longer clips it. A power-of-two
  damp on V (scaled back out of the output) is exact on F32 rows if an F16 path must be used.
- **MiniMax-H3 DiT attention is F32 storage, F16 refused.** Its residual stream reaches ~2.7e6 by the last block on real
  weights and |V| has no F16 bound, so the DiT's attention layer sets `RefusedFormats = F16`: `numerics.sdpaF16` (cuDNN
  saturating and materialized F16 rows) and INT8 v2's F16-PV form (`numerics.int8AttnV2F16Pv`, an unsaturated F16 V store)
  cannot take its dense or chunked calls, and setting `sdpaF16` logs a warning. Do not re-enable F16 there for speed; the
  measured route experiment (BF16 cuDNN, INT8 v2 u8, tiled F32) is the way to a faster H3 attention. The video VAE's
  attention carries no such refusal.
- **F16 damp in front of a norm without a matched eps = washed-out image, never a NaN.** A damp `c` on a
  projection that feeds an RMSNorm is exact only as `RMSNorm(c·x, c²·eps)`; with the plain eps the norm sees
  `c²·mean(x²) + eps`, so a sublayer with a small output is shrunk instead of normalized and the image goes hazy,
  low-contrast and loses composition (Ideogram 4 at 1/64). Tell: clean with `numerics.ditF16=false`, no Inf/NaN
  anywhere. Check that every damp site's consuming norm takes `F16SandwichDamp.NormEps`. The reverse fault, a matched eps with a damp the
  product route ignores, amplifies those small outputs: the INT8 routes did that until #1764, and Ideogram 4 made normal-looking images that were further from F32. A whole-stream damp read
  through LayerNorm (Chroma/Flux) is the same identity; it is safe only while the stream variance dwarfs `eps/c²`.
- **The damped F16 block loop goes non-finite at low sigma on LongCat-Image, and Ovis-Image disables it too: the cause is not found.**
  On the released LongCat weights (bf16, block-streamed, RTX 3060, 1024², same input and text rows) one forward each at sigma 1.0 (twice),
  0.95 and 0.9 is finite, and every forward at 0.85 and below (down to 0.1) is entirely non-finite, so it is deterministic and
  sigma-dependent, not a streaming or state problem. `numerics.ditF16=false` is finite and gives a coherent image. The F16 loop is about
  1.6x faster per forward (3.3 s against 5.4 s warm). Not bisected to a tensor: the first thing to check is the modulation and gate
  outputs of the AdaLN-Zero linears and the residual damp, which a model without a pooled vector reaches at a different scale than Flux.1.
  `FluxConfig.LongCatImage` sets `AllowF16Loop = false`. `LongCatImagePipeline` logs per-stage `non-finite` counts under `diagnostics.logLevel=debug`.
- **YaRN RoPE needs HF's dimension-index ramp + `attention_factor` mscale** (Lens: 1.3466×), not a
  wavelength ramp.
- **Phi head_dim=96** (non-power-of-two) hit an infinite CUDA fallback recursion; pad the flash-attn
  block to next power of two, and extract the CPU reference to `FlashAttentionKernels` so the GPU fallback
  can't re-dispatch into itself. **Phi-4-mini fused-QKV split** must use real `head_dim=128`, not
  `rope.dimension_count=96` (they coincided on Phi-3.5, hiding the bug).

---

## Weight layout / transpose / converter parity

- **PyTorch `nn.Linear.weight` is `[out, in]`; forward is `x @ W.T`.** Raw-pointer GEMM must index
  `w[o*in + i]`, not `w[i*out + o]`. A transposed square matrix (CLIP `text_projection` 768²/1280²)
  silently "looks fine" (right norm, no NaN) but is 100% relative error (SD3.5: 270× error drop after
  fix). Verify against a **non-square 2×3/3×2** reference, or route through `backend.Linear` (cuBLAS
  `OP_T`) to make the bug structurally impossible.
- **GGUF `nn.Linear` weights need a shape *relabel* to `[out,in]`, NOT a data transpose** (bytes already
  row-major). Only raw params like `mm.input_projection` need an actual transpose. Recurs across every
  VLM.
- **BFL vs diffusers `.chunk()` order differs — verify BOTH frameworks.** BFL Flux final-layer AdaLN
  chunks `[shift, scale]`; diffusers chunks `[scale, shift]`. Loading a BFL checkpoint without swapping
  the AdaLN weight rows along dim 0 applies shift-as-scale → magenta/purple cast, per-channel velocity
  growing monotonically. Use the official `convert_*` `swap_scale_shift()`. Recurs on
  Flux.2/AuraFlow/HunyuanImage/QwenImage/Chroma/Lens.
- **Patchify in-patch dimension order is load-bearing — read the einops string.** diffusers uses
  channel-**innermost** `'B C (H p)(W q) -> B (H W)(p q C)'` → loop `for py,for px,for c`. Z-Image uses
  `[pH,pW,C]` channel-last via `permute(1,3,5,2,4,6,0)`. Wrong order silently misaligns
  `patch_embed.weight` columns. Same class: Oasis DiT unpatchify vector order `[py,px,c]`.
- **Adapter per-layer weight lists follow diffusers `attn_processors` registration order:
  down → up → MID LAST**, NOT forward traversal (down→mid→up). IP-Adapter mid-onward got wrong-shaped
  K_ip/V_ip → Linear under-filled/overran → NaN → black. Match per-index row-dims against UNet block
  widths; fail-fast on mismatch at the injection site.
- **llama.cpp SigLIP mmproj naming is swapped:** `ffn_down` is actually fc1 (up-projection),
  `ffn_up` is fc2 (down); bias sizes give it away. Wire by role, not name. (Same swap for mllama clip
  MLP.)
- **Lens MXFP4 codec was missing upstream `transpose(1,2)` on expert weights** — silently garbles every
  MoE layer.
- **`Fp8ScaleFactor` (per-tensor scale) must propagate through EVERY tensor-copying converter site** —
  QKV/single-linear splits, transposes, half-swaps, permutations. Missing propagation surfaces only at
  that layer's GEMM. Audit: grep `new Tensor(` inside converters after adding per-tensor quant metadata.
  Fold the scale into cuBLAS `alpha` (zero cost) rather than dequanting a 12B transformer (would OOM).
- **Drive conversion off patterns, not named layer indices.** A hardcoded `"model.22."` head check
  missed YOLO11's layer-23 head. Two-pass: Pass 1 fold BN siblings on `*.conv.weight`; Pass 2 copy any
  remaining `*.weight`/`*.bias` as-is → architecture-agnostic.

---

## Mixed-dtype checkpoints & dtype-sensitive kernels (recurring)

- **`(float*)weight.DataPointer` is a latent dtype bug.** Any CPU-fallback op reading a weight as
  `float*` bit-reinterprets BF16/F16 storage (two BF16 → one garbage F32). Z-Image-Base RMSNorm did
  this → clean 16-px grid of tinted blobs. Turbo hid it (F32 norms); Base stores norms BF16. Fix: cast
  non-F32 norm scales to F32 at load. Audit every `DataPointer` cast against the **actual** checkpoint
  dtypes, not the previous variant's. Same class: SD3 `pos_embed` F16, Z-Image.
- **Safetensors dtypes are NOT uniform per file.** Juggernaut XL: conv mostly F32, linear mostly F16,
  norms mixed. For F16 inference, explicitly `CastWeightsToF16` on ALL weights before loading.
- **PTX kernels are load-width-sensitive** (`ld.global.b16` vs `.b32`). When dispatching by
  `input.DType`, verify ALL operands (weights, biases) match; cast before launch (temp buffer +
  `LaunchCastF32ToF16`, free in finally). F32 norm weights read by an F16 kernel → pure noise.
- **cuBLAS `GemmEx` requires A and B the SAME dtype.** Supported: F16×F16→F16/F32, F32×F32→F32. NOT
  A=F32,B=F16 (`CUBLAS_STATUS_NOT_SUPPORTED`, err 15). Cast the mismatched operand first.
- **When narrowing an F32 activation for a mixed-precision GEMM, use BF16, not F16.** F16's ±65504
  ceiling overflows on gated activations (SwiGLU/GeGLU multiply two large activations): Z-Image SwiGLU
  produced +Inf → RmsNorm sees Inf → `Inf×(1/√Inf)=NaN` → all-black. **Dynamic range matters, not just
  declared dtype.** BF16 has F32's range, same byte count, Tensor-Core-fast on Ampere+. Bug only
  appeared step 1+ (step 0 stayed under 65504 by luck).
- **cuBLASLt bias epilogue reads bias in the OUTPUT dtype** — F16-out GEMM + F32 bias buffer = silent
  NaN, no error.
- **pos_embed / norm weights read as F32 via `(float*)ptr` when the checkpoint stores F16** → auto-cast
  to F32 at load.
- **Some fp8 repacks cast EVERY tensor to F8, biases and norm affines included.** The Comfy-Org
  HunyuanImage 2.1 file is 856/856 F8_E4M3 with no scale companions. `CudaBackend.LayerNorm`'s F32 path
  upcasts only F16/BF16 affine, so the token refiner's F8 `norm1`/`norm2` were read as floats → prompt-free
  2×2 blobs. ComfyUI hides this by casting weight and bias per op. Fix: `CheckpointConvertUtils.WidenFp8Vectors`
  at conversion. Before blaming a new layout's key mapping, dequantize its converted tensors and compare them
  against a known-good file (e.g. the GGUF) by cosine; a clean table means the fault is dtype, not names.

---

## Quant / FP8 / W8A8 numerical findings

- **Recognize ComfyUI `fp8_scaled` format:** raw FP8 E4M3 (±448, mean abs ~14) + `.scale_weight` (F32)
  + `.scale_input` (F32) + a `scaled_fp8` marker. Plain Comfy Dev FP8 is pre-scaled (mean abs ~0.014,
  no companions). Z-Image single-file uses `.weight_scale` + `.comfy_quant` (U8). **Always inspect the
  safetensors header before writing the loader** — single-file checkpoints fuse QKV, drop patch-size
  suffixes, rename scale companions. 10 sec to inspect vs hours of KeyNotFound.
- **fp8_scaled companions must fold into `Tensor.Fp8ScaleFactor` (cuBLAS alpha)**; the `.scaled_fp8`
  zero-byte marker is skipped; `MmapHandle.PointerAt` bound check loosened `>=`→`>` for past-the-end
  zero-byte tensors.
- **The native fp8 GEMM rounds the ACTIVATION to E4M3, and a text encoder does not survive it.** On SM 8.9+
  (`NativeFp8Gemm=True` in the `[Cuda] perf flags` line, the default there; Vulkan's fp8 Linear does the same) an fp8
  weight's Linear quantizes its input to E4M3 with one per-tensor scale. Symptom: a wrong, prompt-dependent answer on
  a 4090 that a 3060 gets right from the same files, and `--set numerics.fp8Native=false` fixes it. Open Vision Banana
  4B painted a named class as background (bicycle mask 0 px on SM 8.9, 21,825 px on SM 8.6).
  Measured on CPU with the real Qwen3-4B fp8-mixed encoder and that prompt (132 tokens padded to 512, taps 9/18/27,
  a bit-exact port of `f32_to_e4m3` applied to the input of the 164 fp8 Linears the encode runs): each Linear input
  takes 2.6% relative error from E4M3's three mantissa bits, against 0.17% for the BF16 cast route and 0.02% for F16.
  (`Fp8ActivationRoundingMeasurementTests`, opt-in, reruns the comparison.)
  At the taps the features are 42% off on average over the 512 tokens the DiT reads (3 to 5% on the real tokens, 34%
  and 58% on the padding tokens at taps 18 and 27); the BF16 route is 1.6% off and F16 0.1%.
  **It is the mantissa, not the scale:** a per-row scale measures 38%, because the inputs are not outlier-crushed
  (largest input 91, crest factor 15 to 580, 0.08% of values rounded to zero on average and 7.7% in the worst
  Linear). So a finer activation scale, or an executor that refuses a wide dynamic range, fixes nothing.
  Fix: every LLM-style text encoder marks its weights `Tensor.SkipNativeFp8Gemm` at load through
  `TextEncoderTensorHelpers.KeepOffNativeFp8Gemm` (`LlamaStyleEncoder`, `Gemma4TextEncoder`, `GptOssEncoder`, the
  MiniMax-H3 language tower, `Qwen35TextEncoder`, and the `Qwen3VlVisionEncoder` tower that feeds them; T5 already
  did). A new text encoder calls it too. The mark follows the weight through `Reshape`, `SliceRows`, `ReinterpretAs`,
  `To` and the LoRA adjunct views; a dtype cast or a requantized copy is a new weight and starts unmarked. A DiT keeps
  the native route only on its own measured parity: Qwen-Image's fp8 DiT is the open case
  ([MULTI_GPU.md](../MULTI_GPU.md)).
- **An fp8 file's scale companions are not all weight scales, and one the fold does not know loads unscaled with no
  error.** `ApplyFp8ScaledDequant` folds a scalar `.weight_scale` / `.scale_weight` and reads `.input_scale` /
  `.scale_input`; any other companion passes through it untouched. Read the header's leaf names before trusting an fp8
  file from a new producer:
  - `nvidia/Qwen3-8B-FP8` (ModelOpt, per-tensor): `weight` F8_E4M3 with a rank-0 F32 `weight_scale` that is exactly
    absmax / 448, an `input_scale` (a calibrated activation scale, 7.6e-4 to 15.1 across the 252 Linears) and, on
    `k_proj` / `v_proj`, a `k_scale` / `v_scale` (KV-cache scales, exactly 1.0 on all 36 layers). Only `weight_scale`
    belongs to the weight: `weight * weight_scale` is 2.67e-2 relative RMS from `Qwen/Qwen3-8B` bf16 on every
    projection class, where the raw values are 2e2 to 3e3 off and `* input_scale` 0.5 to 14. The engine keeps
    activations in float, so the other three are for a runtime that quantizes activations: `TextEncoderQuantNormalizer`
    drops `k_scale` / `v_scale`, and `input_scale` lands in `Fp8InputScaleFactor`. Its readers are the native fp8 GEMMs
    (CUDA, Vulkan) and MiniMax-H3's modulate-to-fp8 step for a DiT weight; a text encoder's weights reach neither (the
    entry above).
  - `Qwen/Qwen3-8B-FP8` (128x128 blocks): the only scale is `weight_scale_inv`, shape `[rows/128, cols/128]`. Nothing
    folds it, so the E4M3 values would run as the weight. `TextEncoderQuantNormalizer` refuses an fp8 weight that
    still has a scale-named companion after the fold, naming the companion. The refusal covers text encoders only: a
    DiT opened through `CheckpointSource` with such a companion still loads unscaled.
  - A per-channel `weight_scale` (`RedHatAI/Qwen3-8B-FP8-dynamic`) is refused by the fold itself.
- **Qwen3-8B's massive activation is written by layer 6's MLP, and quantizing those three projections moves it.** Row 0
  of every prompt (the `<|im_start|>` token) has an RMS of about 355 where every other row has 1 to 5, so a flat error
  over the real rows is the error of row 0. An all-FP8 build (`nvidia/Qwen3-8B-FP8`) puts row 0 at 1.6e-2 to 1.8e-2 from
  diffusers bf16 at taps 9 / 18 / 27; the same build with `model.layers.6.mlp.{gate,up,down}_proj` in bf16 puts it at
  1.2e-3 to 3.3e-3 and leaves the other rows where they were (3.1e-2 / 4.7e-2 / 4.6e-2 on the prompt's own rows).
  Comfy's `qwen_3_8b_fp4mixed` keeps exactly those three projections in BF16, which is why its row 0 is 2e-3 to 3e-3
  while its other rows are 5.5e-2 to 1.2e-1 (173 NVFP4 projections). The tell in a ModelOpt file is the largest
  `input_scale`: 15.07 on `model.layers.6.mlp.down_proj`. Read a text encoder's error per row, never flat.
- **W8A8 real-checkpoint activations are 3–5× uglier than synthetic** (relL2 3–5.5e-3 synthetic →
  1.35–2.52e-2 real). **Local per-layer relL2 improvement does NOT predict e2e SSIM** — SmoothQuant
  dropped aggregate local relL2 29% yet **regressed** SSIM 0.9210→0.9144. Error terms add in
  **quadrature**, so with activation error dominating ~2:1, driving weight error to zero caps local
  reduction at ~10%. SmoothQuant fails the 0.95 SSIM gate because the weight-side quant floor is
  binding, not activation outliers.
- **cuBLASLt int8 TN routes to IMMA with plain column-major layouts on cuBLAS 13.1** — the
  COL32/COL4_4R2_8C interleave plumbing is a Turing-era caveat, obsolete here. Raw int8 GEMM 3.2–3.7×
  over F16 at DiT shapes (~78–94% of INT8 TOPS peak).
- **fp8 (E4M3) common-scale requant is exact for power-of-two scale ratios**, within ½ ulp for normal
  values; only weights below `s*·2⁻⁶` degrade — negligible at real ratios (≤~8×). Enables QKV/w1w3
  fusion but measured **neutral at ≥4k-token image shapes** (GPU is GEMM-saturated; launch savings are
  noise).
- **Q6_K GEMV was latency-bound, not bandwidth-bound** — interleaved load-then-use serialized on each
  load. Fix: issue all loads up front into named locals before any unpack/FMA (bit-identical, +6.4%).
  Q4_K/Q5_K already use upfront `uint2`/`float4` vectorized loads.
- **R4 row-interleave repack rejected on evidence:** decode GEMV is compute/memory co-limited (68.65%
  DRAM / 74.6% ALU), not bandwidth-bound; input-vector-reuse shared-mem staging measured an **11%
  regression** (`__syncthreads()` cost > redundant-read savings).
- **GGUF K-quant sign/rescale bakes (recurring):** Mamba `ssm_a` — GGUF already stores `A = −exp(A_log)`
  (llama.cpp bakes it), use directly, do NOT re-apply `−exp` (caught by ssm_a cosine −0.18→1.0).
  RWKV-6 — GGUF pre-divides deep-layer output weights by `2^(layer//rescale_every_n_layers)` → apply
  runtime `x *= 0.5` every 6 layers.

---

## Gated activations (GEGLU / SwiGLU / GLU)

- **Split along the LAST dimension, never the flat midpoint.** For `[..., 2D]`: first D per row = value,
  next D = gate. In a flat-indexed PTX kernel decompose `outerIdx = i/D, d = i%D`, then
  `inputX = outerIdx*2D + d`, `inputGate = inputX + D`. Flat split (`input[i]`, `input[i+totalOutput]`)
  is WRONG for any multi-row tensor → garbled vertical banding with **correct tensor statistics**
  (invisible to 1-row unit tests). Test with `[2,2,2D]`. PTX is especially dangerous (no shape metadata).
  Same bug appeared in the Vulkan GeGlu (`inputX=outerIdx*2*D+d` fix; `[2,2,2*D]` regression guard).

---

## Norm-layer architecture quirks

- **Gemma 2 has 4 norms per block** (pre-attn, post-attn sandwich, pre-FFN, post-FFN sandwich),
  **GeluTanh** (not SiLU), and **offset-from-1 RMSNorm scale** (stored = scale−1, apply `(1+weight)` —
  fold `+1` at load). Name-collision warning: Gemma's `post_attention_layernorm` is a real post-attn
  sandwich norm, not the pre-MLP norm.
- **Final-layer norm epsilon/type is exact:** Z-Image `norm_final` is
  `LayerNorm(elementwise_affine=False, eps=1e-6)` — literally 1e-6, not RMSNorm, not the config's 1e-5.
- **Final-layer modulation can be scale-only:** Z-Image outputs one chunk → `norm(x)*(1+scale)`, no
  shift/gate (unlike Lumina2's NextDiT 2×hidden scale+shift).
- **`AdaInstanceNorm1d` single-pass variance** `E[x²]−E[x]²` NaN'd via catastrophic cancellation on
  ~30k-sample HiFiGAN stages → use two-pass double-precision variance.
- **CLIP encoder missing final LayerNorm** → embeddings std ~5 instead of ~1 → 5× amplified
  conditioning → abstract patterns. Apply `final_layer_norm` per `CLIPTextTransformer.forward()`.

---

## VAE / latent scaling & encoder parity

- **VAE stride-2 downsample: asymmetric vs symmetric padding is a DIFFERENT operator, same output
  size.** diffusers/BFL/Comfy use `F.pad((0,1,0,1))` (right/bottom) + `Conv2d(padding=0)`; symmetric
  `Conv2d(padding=1)` samples the opposite pixel parity. Three stages compound → ~1-latent-pixel phase
  error → Flux Kontext maze/speckle on flat regions. **A same-engine encode→decode round trip CANNOT
  reveal this** (decoder is misalignment-agnostic); diff the latent against ComfyUI's `comfy.sd.VAE`. A
  correlation that *improves* under a (+1,+1) shift is the smoking gun. Conditioning paths
  (Kontext/Fill) are stricter than denoising.
- **VAE latent denormalization:** the decoder must apply `raw = latent·std + mean` from checkpoint
  `per_channel_statistics`; skipping → lattice/blotches (hit LTX-Video 0.9 AND LTX-2 22B).
- **VAE decode OOM at the pipeline stage boundary:** im2col temp buffers (300MB–4.8GB at 512ch/1024²)
  can't fit while the transformer/UNet is still resident. Fix: `backend.Sync()` then
  `backend.FreeWeights(model.EnumerateWeights())` after denoise, before VAE decode. (Recurring — applied
  in SD3, AuraFlow, Chroma, Lens.)
- **VAE attention: 3D→4D reshape before SDPA.** Passing `[B,seq,C]` to a 4D-expecting kernel makes
  `Shape[3]=0` (uninitialized) → head dim D=0 → zero-iteration loops → all zeros. Reshape to `[B,1,seq,C]`.

---

## Scheduler / flow-match / sampling

- **Flow-match Euler: negate the transformer output** (`noise_pred = -noise_pred`) before the step, else
  integration ascends in the noise direction → pure RGB static.
- **Timestep inversion:** flow-match `t = 1 - sigma`; forgetting conditions the model on the opposite
  schedule point every step.
- **Gates need `tanh()`** (`gate_msa = mod[1].tanh()`) or they blow up at init and modulated residuals
  dominate.
- **Euler scheduler needs `scale_model_input`:** divide latent by `sqrt(sigma²+1)` before each UNet call.
- **Euler step div-by-zero at final timestep (sigma→0):** for epsilon prediction the algebra simplifies
  to `derivative = model_output`; guard sigma for v-prediction.
- **Timestep embedding:** SD1.5 uses `flip_sin_to_cos=True` → `[cos, sin]` layout (not `[sin,cos]`), and
  frequency divisor `/(half_dim - 1)` not `/half_dim`. Hunyuan3D `max_period = time_factor = 1000`, not
  10000. F5-TTS uses a **×1000 timestep sinusoid scale**.
- **diffusers' flow-match sigmas are float32 arithmetic, not float64 cast at the end**, whenever the pipeline
  passes `sigmas = np.linspace(1.0, 1/N, N)` with a mu (checked for the FLUX.1-dev, FLUX.2 klein and Qwen-Image
  configs and Krea 2's pipeline defaults): the grid is cast to float32 first, then `e / (e + (1/t - 1))` with `e = float32(exp(mu))` and a float64
  mu. The algebraically equal `s*t / (1 + (s-1)*t)` on `1 - i/N` with `exp((float)mu)` differs on about half of all
  sigmas (up to 32 ulp), and one ulp of timestep moves every high-frequency phase of the timestep sinusoid (5e-5 on
  a tiny DiT under CFG). Build a dynamic-shift schedule with `FlowMatchEulerDiscreteScheduler.FromMu` and a float64
  mu; it is bit-equal to diffusers (`FlowMatchSigmaParityTests`). When the pipeline passes no sigmas, diffusers'
  scheduler uses another grid, `linspace(sigma_max, sigma_min)`: a different schedule, not a rounding matter.
- **Position IDs for DiT caption vs image tokens:** caption gets per-token frame indices `1..capPaddedLen`
  (h=w=0); image tokens share one frame `capPaddedLen+1` with varying h/w; pad slots stay (0,0,0). Use
  padded length, not real length (synthetic tests with real==padded mask the diff).
- **Sequence concat order** (`[image, caption]` vs `[caption, image]`) affects both the attention pattern
  and post-block slicing — verify against the reference line.
- **Step-cache gate signature is per-model** — check indicator schedule-informativeness before fitting a
  poly gate: Qwen informative (poly 1.20×), Ideogram uninformative (needs late-window gate, 1.39×),
  Flux.2 V-shaped (poly 2.49×), Wan/video negative under any reuse (use FVD not SSIM). Poly + late-window
  gates are substitutes, not additive.
- **CFG-interval paper result does NOT transfer** — skipping guidance on early high-noise steps (t>0.85)
  flips prompt category on text-prompt models (SSIM 0.35); only late-only bands (`0.15,1`) are
  quality-safe but marginal.

---

## GPU memory / caching / lifetime (CUDA)

- **After enabling GPU weight caching, ALL weight/bias access must route through the cache-aware
  `CopyToDevice`.** Direct `weight.DataPointer` for computation crashes (pointer=0) after CPU disposal.
  Audit all model code for direct `DataPointer` on weights.
- **Don't evict the GPU weight cache between pipeline stages.** Vestigial `EvictBackendCache("CLIP"/"UNet")`
  destroyed preloaded weights → `ObjectDisposedException` on the next stage.
- **In-place GPU ops must clear `_gpuSyncCallback`/`_gpuDisposeCallback` before `CacheActivation`.** The
  old callbacks close over the previous GPU pointer; re-caching fires them and `FreeAsync`'s the pointer
  you just modified → intermittent corruption depending on allocator reuse.
- **`cuMemFreeAsync` is stream-ordered — memory is NOT immediately reclaimed.** At stage boundaries
  explicitly `Sync()`+`FreeWeights()`; add an OOM-retry that syncs the stream (flushes pending frees) then
  retries `cuMemAlloc`.
- **Never mix synchronous `cuMemAlloc` with the deferred-free (`cuMemFreeAsync`) world** — a sync alloc
  can receive a VA whose earlier async free hasn't executed; the late free destroys the new buffer and the
  eventual free double-frees. Route all caches through the stream-ordered pool.
- **A raw `DataPointer`/`AsSpan` does NOT root a Tensor.** An undisposed tensor whose pointer is being read
  can be finalized mid-read; `~Tensor→AlignedFree` frees the live buffer and glibc `free()` writes tcache
  metadata (value `addr>>12`, high dword ≈ `0x7`) into bytes 0–7. Manifests as a "parallel-only native
  stomp" where class-set bisection never converges (co-running classes are only GC pressure, not writers).
  Prove it: forced `GC.Collect()+WaitForPendingFinalizers()` between write and read reproduces
  deterministically single-threaded. Fix: `using` declarations + `GC.KeepAlive` around raw-pointer copy
  loops. Same class: `ConvWeightSlices` cast-weight freed mid-loop → `GC.KeepAlive(wf)` after the write
  loops.
- **`FreeActivations` drops device-only data.** It frees every unpinned activation without a sync-back, so a tensor
  whose only copy is on the device afterwards reads its lazily allocated host buffer: zeros. Host-materialize
  (`backend.OffloadActivation`) or pin anything still read after a sweep. Signature in an image model: the same
  output for every seed, e.g. one flat gray image when a VAE decodes a zero latent (only the shift factor survives).
- **Pass-through helpers that MIGHT allocate are disposal traps.** `PadCaption`/`PadImage` returning the
  input unchanged when already aligned → caller disposes an aliased tensor → `ObjectDisposedException`.
  Guard `if (!ReferenceEquals(result,input)) input.Dispose();` or always allocate.
- **A step-graph capture that fails with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` (901) in a host running
  several engines usually wasn't caused by the model.** The compute stream is blocking, and while it captures,
  any use of the legacy stream in the same context invalidates the capture, whichever engine or thread makes
  the call (SwarmUI loads the image, audio and LLM extensions as separate engine copies on one context per
  GPU); the offending call itself fails with `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT` (906). The engine's own
  synchronous transfers (`CudaMemory`) run on the calling backend's stream for this reason, so look for a raw
  driver call on stream 0 or a context-wide sync. An owner runs the step eagerly when its capture is refused
  (`StepGraphCapture.TryCapture`: the batch scheduler, the SSM pipeline and the Csm frame streams) and stops
  trying once its `StepGraphFailureBudget` is exhausted, after three refusals. An exhausted owner stays eager
  until it is rebuilt. On hardware, 50 captures with a second thread making synchronous legacy `cuMemcpyDtoH`
  calls on the same context gave 10 captured and 40 refused (901; the copy itself returned 906) on the first
  measurement. Later runs of the same arm captured 0 and 4 of 50, so the count varies from run to run; the refused
  steps still ran eagerly and no request failed. With that thread idle or absent, 50 of 50 captured in every run.
  The same failure on every attempt means a capture-illegal op in the step itself.
- **`CUDA_ERROR_ILLEGAL_ADDRESS` (700) on the second generation of a loaded pipeline, with the context unusable afterwards** (every cleanup step then fails): a captured step graph is replaying against weights that were freed after the first generation and uploaded again elsewhere. Freeing weights does not invalidate the graph (an activation free does), so the denoiser must invalidate it before it frees its weights (`Hunyuan3DDit.InvalidateStepGraph`); a pipeline freed between runs never shows it.
- **`step-graph capture recorded a FREE of external device ptr` outside a capture step** means a capture window
  was left open. Look for the earlier failure that should have closed it: a `StepGraphReset` that threw, or a
  capture whose owner never reached its end.
- **"Operations that change non-concurrent collections must have exclusive access" in
  `GpuResidencyCache.CopyToDevice` means two threads used one backend's residency cache at once.** The live case
  was `InferenceEngine.FreeMemory` sweeping the backend without the device gate while an STT job ran on it. Every
  op scope, backend dispose and host-read sync now holds the cache's `ResidencyLock` (`IGpuResidency.EnterExclusive`),
  and a release or demotion from another thread is queued until the lock is free. A missed gate therefore costs a
  wait rather than a corrupted dictionary. A cache that is still found corrupted flags `ResetPending` and is emptied
  at the backend's next op. Any new whole-device release (`FreeAllDeviceMemory`, a backend `Dispose`) belongs under
  `DeviceGate`, taken after the service and audio locks.
- **`ResidencyLockCycleException` means two threads each held one backend's residency cache and waited on the
  other's**, typically ops on two backends reading each other's device-resident tensors from host at once. One
  request fails instead of both hanging. Give each branch its own tensors, or sync the shared ones before the
  parallel section.
- **DeepSeek/large-MoE memory:** expert split must be a zero-copy view over mmap (copying ~7GB → host
  OOM-kill); keep the untied embedding table host-only (not uploaded to GPU) to save ~0.8GB.
- **`TextService.EnsureRamHeadroomFor` refuses to load a GGUF unless free RAM ≥ 2.5× file size** (dequant
  headroom) — large models fail here before touching GPU; this is the loader protecting from OOM-kill,
  not a bug.

---

## GPU residency / throughput (CUDA)

- **A block-streamed DiT still needs its whole weight set in host RAM, and nothing plans for that yet.** Streaming
  saves device memory only: every block stays in host memory for the whole loop and is copied to the device each
  forward. Open Vision Banana 9B on a 12 GB card (FP32 release narrowed to F16, 6 of 32 blocks resident) measured
  36.5 GB of process commit and 35.5 GB of working set on a 48 GB Windows host (RTX 3060, 2026-12-02), and took the
  machine's available RAM to a few MiB. The 4B measured 21 GB resident and 18 GB streamed. When the host is short
  of RAM the copies page: the 9B's copy into pinned memory fell from 8.6 GB/s to about 2 GB/s, first steps took 25
  to 35 s, and the load took up to 11.5 minutes. Plan on 48 GB of RAM for the 9B with little else running; a 32 GB
  host will thrash or fail to commit. `Flux2EditPipeline` logs one `[VRAM] FLUX.2 reference edit: N blocks stream
  from host memory. Host RAM: ...` line when it places a streamed DiT (the DiT's bytes, the process commit and the
  machine's available RAM), and makes it a warning under 2 GB available. The planner has no host-RAM term.
- **Compare streamed and resident step times over a full loop, not two steps (cause OPEN, not diagnosed).** The
  first steps of a resident OVB-4B loop log about half the steady step time: a two-step run logged 2.4 s for its
  second step, and 28-step runs logged 2.7 to 2.9 s for step 1 and 3.4 s for step 3, then a steady 4.8 s, which
  the loop wall over steps confirms (4.7 to 4.8 s). In the parity harness the first loop after load logged 0.22 s
  a step and every later loop 0.95 s. Streamed loops did not show it (6.1 s in both two-step and 28-step runs).
  Until the cause is known, take a step time from the loop's wall clock over a full run.

- **OPEN, not diagnosed: CUDA graph decode and eager decode produce different text for the same greedy request.**
  Qwen3-4B Q4_K_M, 8,192 prompt tokens, 128 generated, seed 42, RTX 4090: the eager lanes give one text (SHA-256
  prefix 26c68e74a9df5f02, 777 characters) and the graph lane another (d490e1fc030bf1fd, 792 characters), parting at
  character 343. It is the same on the PR 02 pin and on the PR 12 candidate, and stable across 40 graph runs, so it
  predates the attention series. Nobody has found the token where the two decodes part: the campaign saved text, not
  token ids. A greedy decode can legitimately flip at a near-tie when two paths round differently, so this may be
  benign, but a captured graph replaying something stale would look the same. To locate it, save token ids and
  logits for both paths at the first differing step. Source:
  [the PR 12 report](../../benchmarks/attention/reports/pr12-qwen-primary.md).
- **A TRELLIS.2 or Pixal3D shape or texture flow step stops returning and nothing is logged (Windows).** The entry below is the cause. These flow stages now run a
  `StageWatchdog` (`HartsyInference.Core.Runtime`; the small structure flows are not watched): when no step finishes for ten times the median step so far (never under two minutes), it logs one `[Stall]`
  warning naming the stage, the free and total device memory as of the last finished step and the remedies, and the next finished step throws `StageStalledException`, so a run that would
  have crawled on is ended with a clear error. A slow first step (lazy uploads and kernel setup) only warns and is left out of the median, and a backend that reports no device memory (the CPU) is not watched. A step already
  running cannot be interrupted, so a stage that never returns is reported, not ended; stop the process. The plan's memory reason also says when a recorded peak is past the roughly 8 GiB
  Windows gives one process. Measured on the 3060 (2026-11-14): the 1024 cascade with 12 steps completes in about 15.5 minutes on an idle card, with F32 flows (11.9 GB card peak) and with
  `numerics.flowF16Weights` (11.7 GB; 13% less GPU time), but 9 of 12 fine-flow steps run at 33 to 36 s, three times a step that does not page; the earlier 23-minute stall at the first fine step
  happened while another program was also using the card.
- **A flow or DiT that takes 5 s runs 6 to 35 times slower, or never finishes a step, with no error and the GPU at 99% (Windows).** Not an
  attention route, a pool-accounting or an OOM-retry problem (`CudaMemory.OomRetries` stays 0). Measured on an RTX 3060 12 GB (driver 610.88,
  Windows 11 build 26200): one process that allocates in 64 MB steps sees `cuMemGetInfo` free fall linearly (3,141 MB free at 8,064 MB allocated)
  and then, between 8,064 and 8,192 MB, drop to 0 while 4 GB is still physically free. The DXGI video-memory budget of the process
  (`IDXGIAdapter3::QueryVideoMemoryInfo`) collapses from 11,347 MB to about 5,430 MB, and allocations go on succeeding (12.9 GB "used" on a 12 GB
  card), out of system memory. Whatever sits past about 8 GiB is paged, so a forward that needs it crawls; the collapse shows a moment after the
  allocation that causes it. A clean 1.3B TRELLIS.2 flow peaks at 8.2 GB and takes 5.5 s; with the previous stage's pool, cached weights and the
  F32-widened flow (4.9 GB) the process crossed it: 650 to 775 s per fine shape step, 360 to 460 s per texture step. A per-block `Sync`, a trimmed pool
  or a device sweep between stages (`Trellis2DeviceMemory`) only worked by keeping the peak under the limit. Confirm it: `cuMemGetInfo` free reading 0
  while the card is not full, or DXGI `CurrentUsage` above `Budget`; the log now says so once (`[Cuda] The device reports no free memory after a
  large allocation, which succeeded ...`). What the backend does about it (Windows only; `vram.overcommitReliefMb = 0` turns all of it off): (1) an explicit
  `PreloadWeights` stops when the device reports under 64 MB free, releases the last weights it uploaded from the host (never an activation promoted
  in place, whose device buffer may be the only copy) until `vram.overcommitReliefMb` (3072) is given back and free memory returns, and leaves the
  rest on the host, where they upload per op; `vram.preloadHeadroomMb` (2048) also keeps a preload from taking the last of the free memory, and a
  warning counts the weights it left on the host; (2) the first time a device reports itself full, the used-memory level it was at becomes that
  device's limit, which auto-promotion, cached weight casts and later preloads stay under (forgotten again if real use passes it with gigabytes free);
  (3) a large allocation that finds the device full trims the allocator pool (reserved-but-free memory, never a live buffer; at most once a second,
  and not while a step-graph capture is open, since the trim synchronizes the stream).
  Real generation, TRELLIS.2 `--grid 1024 --texture` with the stage sweeps removed, 3 steps per stage, bust, seed 1, 15-minute budget: before, the
  first fine shape step ran 720 s and 628 s (two runs, neither finished); after, 64 s, then 17.9 s, 17.8 s, 16.2 s per step, 13.5 s per texture step,
  and 16 of 17 progress steps in 277 s. With the sweeps in place (the shipped configuration) the output is byte-identical (vertex and index
  SHA-256) and the time unchanged, and no warning fires. Guard: `PreloadUnderPressureGpuTests` (benchmark lane; 11.2 GB of weights asked for on a 12 GB
  card: 0 MB free after the preload before the fix, 6,149 MB after, and a 12288x12288 matmul in 0.5 s). Not solved: a process whose working set simply
  needs more than about 8 GiB at once, which streams or pages whatever it does; keep stage peaks under it. Preloads by group
  (`PreloadWeightGroups`, the MoE LLMs) do not check the device and are not covered by the preload give-back.

- **A model is GPU-resident only if EVERY hot-path op is a backend op.** One `.DataPointer`/`AsSpan` read
  on a GPU tensor fires `cuStreamSynchronize`+D2H copy (lazy-sync). Ideogram 4's CPU "glue" (modulation
  split, gating, QK-norm, RoPE, slice/reshape, CFG/Euler) caused ~370 syncs/forward → 57 min/gen. Fix: a
  PTX kernel family for all glue; assert `GetD2hSyncCount()==0` per forward. `nvidia-smi` shows GPU idle.
- **GPU idle during a gen (low `nvidia-smi` util) = host/dispatch-bound — diagnose before tuning
  kernels.** `Tensor`'s ctor eagerly did `NativeMemory.AlignedAlloc + Clear` (zeroing page-faults the
  whole buffer) for every tensor, including device-only intermediates (a `[1,4121,12288]` F32 ≈ 202MB ×
  many × steps of host malloc+memset+free the host never reads). Fix: lazy host-buffer allocation
  (`EnsureHostBuffer()` on first CPU access); `CacheActivation` must not read `DataPointer` up front.
  Result: 45s→2s/step. Decisive probe: `nvidia-smi dmon -s u`.
- **Host `DataPointer` reads mid-forward drain the compute stream every block/step**, serializing GPU
  work. Recurring root cause across GEGLU loops, LayerScale, SwiGLU gates, per-step CFG/Euler. Fix: port
  the glue op to device so activations stay resident. Health assert: ~0 mid-decode D2H syncs; any per-token
  sync is a residency bug (MoE routing readback is a current offender at 2193–3225 syncs/rep).
- **A host-side cancellation check between async GPU ops stops issuing, not the device.** The host queues a
  long forward far ahead of the GPU: a 1.02 s RTX 3060 prefill (Qwen3-4B Q4_K_M, 695 tokens) had about 88 % of
  its 36 layers queued 110 ms in, so a per-layer `CancellationToken` check made `Generate` throw within 7 ms
  while the card ran on for another ~790 ms. Time "card free" (a `Sync()` right after the throw), not the
  throw; where early release matters, bound the run-ahead with the `IBackend` fences (`DeviceRunAhead`).
- **A step preview must not touch the step-graph's fixed buffer, and must not host-read the loop's packed
  tokens.** `numerics.ditGraph` is default-off for most models, so that buffer usually does not exist — a
  `SnapshotGraphLatent` preview hook threw `NullReferenceException` on every Z-Image generation from alpha.42
  to alpha.59. Preview by unpatchifying the loop's tokens with the backend op; a host unpatchify would
  D2H-and-free the device copy each step.
- **`CudaBackend.Concat` `dim>0` pathology:** issued one `cuMemcpyDtoDAsync` per outer element → ~280k
  tiny memcpy nodes/forward captured into a CUDA graph (hid ~300ms/fwd; Hunyuan3D DiT-loop 27.7→7.5s,
  bit-identical). Fixed with a single-launch `dit_concat2_f32/_f16` kernel. Shared win for any
  non-leading-dim concat (video/audio/LLM).
- **`ConvTranspose2d` silently ran on CPU** (`CudaBackend` never overrode it) — 1549ms for a 32²→64²
  upsample → 3ms with a gather-form kernel. Shared by ClipSeg/YOLO/Demucs/RVC/ResembleEnhance. Grouped
  `ConvTranspose1d` (`groups=768`, BigVGAN) was likewise rejected — add `groups` to the kernel.
- **Large convolutions: cuDNN's NCHW engines are the slow ones.** At VAE-decode sizes (BF16 3×3, 128-1024 channels,
  ≥ ~100M-element inputs) cuDNN reached ~40 TFLOPS over NCHW and ~155-165 over channels-last on a 4090, and its 3-D
  NCDHW engines were no better; below ~10M elements the two transposes cost more than they save. The CUDA backend
  now runs cuDNN convs channels-last above `ChannelsLastMinElements` (`numerics.convChannelsLast`). When a conv-heavy
  decode trails PyTorch, compare engines at the model's real shapes before touching the model.
- **F16/CUDA-graph only help when host-launch-bound:** `numerics.gemmF16` moving DiT time 0% proves it's
  per-op-launch-bound, not GEMM-bound; graph capture is then the real lever.
- **The lm_head dominates decode for large-vocab models.** Orpheus: the tied lm_head (3072→156,940 vocab)
  ran as an F32 GEMM at M=1 = 90% of the step. Fused BF16/F16 M=1 GEMV → 221ms→3.8ms/tok. Same class:
  `Qwen2Model` re-transposing weights per call via `WhisperOps.ProjectLinear` defeated the weight cache
  (~123× decode slowdown when non-resident). Whisper's was a scalar host loop — 60 % of a 10 s transcription,
  invisible in the per-op table because it was never a backend op.
- **A host read of an auto-promoted weight gives its device copy up for good.** Promotion plants a demote hook, so a
  `DataPointer` read drops the device copy and blocks re-promotion. A tied token table read on the host for the
  embedding lookup while it serves as the logits GEMM weight would re-upload the whole table on every step (159 MB for
  Whisper small). Read weights on the host through a pointer taken at load (they are never written), or preload them
  explicitly: an explicit `PreloadWeights` plants no hook.
- **Method rule (hard-won, stated twice):** instrument EVERY device op before concluding a bottleneck is
  "many small kernels / occupancy-bound" — an uninstrumented op (Concat, host FourierEmbed) hid the real
  wall repeatedly. Also **measure the premise/headroom of an optimization before building it** — the
  Concat fix silently invalidated the "batched CFG saves 3s" premise.
- **TripoSR triplane density decode:** the whole 25s wall was a host per-point loop over a 16.7M-point
  256³ grid; a GPU `triplane_grid_sample_f32` kernel → 354ms (beats Python's 469ms).

---

## CUDA / PTX kernel pitfalls & toolchain

- **PTX ISA version trap (recurring):** pip `nvidia-cuda-nvcc` floats `nvidia-nvvm` to 13.3 which emits
  PTX ISA 9.3; driver 580.x JIT caps at 9.0 → `CUDA error 222: Unsupported .version 9.3`. Fix: pin
  `nvidia-cuda-nvcc==13.0.88` **and** `nvidia-nvvm==13.0.*` (nvvm is the ISA-determining piece, not nvcc)
  into an isolated `pip --target` dir; **verify every emitted PTX starts `.version 9.0` before shipping.**
  No Linux box: `tools/nvcc-container/build_nvcc_kernels.sh` does this pinned install in a Docker container and rebuilds `int8_attn_v2`.
- **Pre-Ampere card (sm_75): `CUDA error 218: PTX JIT failed … requires .target sm_80`.** The shipped kernels are
  built for sm_80 (`build_common.sh` `KERNELS`), and PTX JITs forward only. `CudaKernels` reads each module's
  `.target` and skips what the device cannot load, logging `[Cuda] This device (SM 7.5) cannot load N kernel
  module(s)…` at startup; the sm_70/sm_75 modules still load. A later `CUDA_ERROR_INVALID_HANDLE` that carries the
  same note is a launch of a skipped kernel. A required module that stays unbound refuses the card at probe time, and
  `ProbeCuda` then falls to Vulkan. A `.sm75.ptx` whose header is sm_75 is picked on a Turing card, because the sm_80 baseline is too new for it.
- **"Drifted" PTX whose source is current — check the frontend first.** nvcc and nvrtc of one release stamp the
  same `// Cuda compilation tools, release 13.0, V13.0.88` line but emit different PTX for many kernels, so the
  header cannot say which one built a file. Rebuild the kernel with both before blaming the source: if one
  reproduces the shipped bytes, the source is current and only the domain's `NVCC_BUILT` list is wrong. A kernel
  that `#include`s another `.cu` (`moe_id_*` pull in the `lm/` GEMVs) also drifts when only the included file
  changed, which `git log` on its own `.cu` does not show. A pip `--target` nvcc dir that later took 13.3
  `nvidia-cuda-runtime`/`crt` wheels keeps a 13.0.88 nvcc but has no CCCL: `cuda_fp16.h` fails on `<nv/target>`
  until `-I <13.x headers>/cccl` is added (`build_common.sh` does this from `$CUDA_INC`). The header version made no
  difference to the emitted PTX for any kernel tested; CCCL is the only missing piece.
- **Which PTX loaded?** `CudaKernels.PtxPath` takes, among `<kernel>.ptx` and `<kernel>.sm*.ptx`, the file whose
  `.target` header is the highest the device can run. A tuned variant above sm_75 (`sm_89`, `sm_120a`) is used only on
  its exact compute capability, because family-specific PTX does not JIT elsewhere. The backend logs
  `[Cuda] SM x.y PTX variants: …` at startup when it picked any. A missing log line on a card that should have one
  means the file is absent from `Ptx/`, or its header does not match the card.
- **Integer overflow in im2col at 1024²+.** `channels×kH×kW×outH×outW` exceeds uint32 (512ch/3×3/1024² →
  `CUDA_ERROR_ILLEGAL_ADDRESS`; 256²/512² fit in 32-bit and pass). Cast to `long` before all GPU
  buffer-size multiplications in C#; use `cvt.u64.u32`+`mul.lo.u64`+`setp.ge.u64` in PTX.
- **CausalConv3d batched fast-path OOB write** (Wan/HunyuanVideo/LTX/Kandinsky5 3D-causal VAE): with
  `_spatialReplicatePad`, `padded` was allocated at unpadded spatial size (`hp=h`) but `BuildPaddedFrames`
  padded internally → wrote ~7.5 KB past the buffer. Manifested as `CUDA_ERROR_ILLEGAL_ADDRESS` on the
  24GB card, OOM on the 12GB card (same bug, different symptom). Fix: compute post-pad `hp=h+2·_padH` for
  the `spatialPre` case too.
- **2D right-operand in BatchedMatMul silently produced zeros.** `N = b.Shape[2]` returns 0 for a `[K,N]`
  2D tensor (uninitialized `_dim2`) → all-zero matmul → CLIP/VAE-attn became residual passthroughs
  ("brownish blob"). Detect rank-2, use `Shape[1]`. Same uninitialized-`Shape[3]` class as the VAE 3D→4D
  bug.
- **`MatMulKernels.LinearTransB` heap corruption (0xC0000374):** a wrong-shaped weight wrote past the
  output buffer with no stack trace. Now fails fast on `output.ElementCount != M·N`.
- **`UnidirectionalLstm`:** multi-layer with `InputDim < HiddenDim` reshaped the per-step buffer too small
  (only worked when input dim == hidden). Allocate per-layer at `dimIn`.
- **Exception-masking on CUDA crash:** a `using CudaBackend` disposes during stack-unwind on a broken
  context; Dispose throws its own error, .NET reports the *later* exception and discards the real one.
  Construct explicitly + try/catch/log-real-exception + Dispose in a finally that separately catches.

---

## Profiling pitfalls

- **`CUDA_VISIBLE_DEVICES=0` alone does NOT pin a specific GPU** — CUDA defaults to `FASTEST_FIRST`,
  silently selecting the fastest card. Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` too; verify by name via
  `nvidia-smi -L`. (Caused a phantom "we're faster than llama.cpp" reading that evaporated on re-run.)
- **Isolated-kernel `ncu` "Est. Speedup: X%" overstates** the achievable win on a co-limited kernel —
  it's against that one metric's ceiling, not the actual co-limiting bottleneck. Price against the
  SM/DRAM SoL balance, then confirm end-to-end tok/s.
- **`nsys --trace=cuda` undercounts kernels inside CUDA-graph replay** (260 vs ~33,000). Verify graph-only
  counts against an eager-inclusive trace.
- **`nsys` host/API overhead must be cross-checked against a clean unprofiled wall-clock** — instrumentation
  tax scales with graph-node count; an allocation-arena "win" was a pure measurement artifact.
- **`ncu` on GeForce:** `ERR_NVGPUCTRPERM` is a driver policy (admin-only perf counters). Bypass per-invocation
  with `sudo env HOME=… LD_LIBRARY_PATH=… CUDA_VISIBLE_DEVICES=n dotnet test …` (sudo resets env; engine
  resolves native libs relative to `$HOME`); `chown` report files back afterward.
- **`compute-sanitizer` pip wheel ships an incomplete layout** — needs manual symlinks for
  `libTreeLauncher*.so`/`TreeLauncher*` from the Nsight Compute bundle, else it silently no-ops.
- **Profile decode *sections* before scoping** (Orpheus mis-diagnosed 3× before a 1-gen env-gated
  Stopwatch nailed it). Always verify TTS with whisper `medium.en`, never `base.en` (actively misleading).

---

## Vulkan (SPIR-V / GLSL) pitfalls

Organised by theme. The GEMM-acceleration investigation is summarised at the end — its full
run-by-run history is in git and in `ROADMAP.md` §3.

### Dtype & output-buffer selection

- **Kernel-level dtype selection must be a function of the OUTPUT tensor, not the inputs.** FP8→F16 GEMM
  writing into a caller's F32 buffer (2 bytes written, 4 read) → every other element garbage → NaN within
  1–2 ops → all-black Flux. Cast FP8 inputs up to F16 for the multiply but land the result in an
  output-dtype buffer.
- **`Tensor.Fp8ScaleFactor` is a GEMM alpha on every weight dtype, not only on fp8.** The F16 block loops
  (`numerics.ditF16`: Flux.1, Flux.2, Chroma, Qwen-Image, Z-Image, Ideogram 4) put their residual damp on it for
  16-bit and F32 weights, and scale the bias values to match. A product path that reads the factor only for fp8
  runs a BF16 or F16 checkpoint's stream undamped: it overflows F16 and the image is solid black, while an fp8
  checkpoint of the same model is fine because its cast applies the factor. Tell: black on one checkpoint dtype
  only, and `numerics.ditF16=false` gives a clean image. On Vulkan, `Linear`, `QuantizedMatMul`, `MatMul` and
  `BatchedMatMul` pass `GemmScale(operand)` as alpha, and the two Linear paths without an alpha (`gemv_quant`, the
  INT8 Linear) decline a scaled weight. Other ops that take a weight do not read the factor, among them `Conv2D`,
  `Conv1d`, `ConvTranspose1d`, `ConvTranspose2d`, `Conv2dDepthwise`, `Fp8BlockLinear`, `BlockDiagonalLinear` and
  `MoeExpertsGrouped`; no F16 loop damps their weights today, so damping one of those needs the op taught first.
- **A step-graph capture that runs out of memory is not the cause of a wrong image.** Capture retains every
  intermediate of the recorded step (Flux.2 Klein 4B at 512²: 4.3 GB beside 7.4 GB of weights, so it never fits
  12 GB), the owner reruns the step eagerly, and the output is the eager output. The warning and its stack trace
  sit right before a black image in the log and read like its cause; rule it in or out with
  `numerics.ditGraphDefaultOn=false` (`numerics.ditGraph=false` does not turn off a default-on model).
- **Tensor-core/coopmat paths must store to whatever dtype the pipeline allocated.** An F16-only output
  guard made the coopmat path inert on Flux (Linears allocate F32 output) — 1.4% "improvement" = never
  launched. Relax to F16-or-F32 with an `OUTPUT_F32` spec-const. Gate coopmat on actual shape enumeration
  (`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`), not extension presence.
- **`VulkanGpuTransferHelper.ByteSize` computed `ElementCount * DType.SizeInBytes` — silently ZERO for
  every GGUF-quantized dtype** (Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K all have `SizeInBytes = 0`; their real size
  is packed as `BlockByteSize`/`BlockElementCount`, exposed via `DType.ComputeByteCount`). This is the
  single helper every upload/download/cache-size computation in the class routes through, so **any
  quantized tensor Vulkan was ever asked to upload has always either thrown
  (`ArgumentOutOfRangeException: Allocation size must be > 0`) or, on an unlucky code path, allocated a
  zero-byte buffer instead of erroring** — undetected because nothing had exercised a quantized tensor
  end-to-end on Vulkan before the Phase 5 GGUF dequant shader tests (`QuantizedMatMul`, the other
  quantized-tensor consumer, is CUDA-only per `IBackend`'s own contract, so it never touched this path).
  Fixed: `ByteSize` now delegates to `DType.ComputeByteCount(ElementCount)`, the same API CUDA's
  equivalent already uses correctly. The ~20 `output.ElementCount * output.DType.SizeInBytes` call sites
  in `VulkanBackend.cs` were NOT touched — `output` there is always a freshly-allocated GEMM/kernel
  result (F16/F32/BF16 by construction; no op in this codebase ever produces a quantized output), so
  those aren't live instances of the same bug, just the same textual pattern used safely.
- **matmul C buffer can't be `writeonly` when `beta≠0`** (residual-add fusion reads C).

### Subgroups, reductions & index math

- **Cross-subgroup reductions drop partials when `gl_NumSubgroups > subgroupSize`.** With `local_size=256`
  on small-subgroup devices (LLVMpipe/older Intel, subgroup 4–8 → 32–64 subgroups), the single-subgroup
  final combine reads only `subgroupSize` partials → wrong GroupNorm/LayerNorm/RmsNorm/Softmax. NVIDIA (32)
  and AMD (32/64) unaffected. Fix: strided fold `for k=SubgroupInvocationID; k<NumSubgroups; k+=SubgroupSize`;
  size `warp_*` shared arrays `[64]`. Alternative: pin `requiredSubgroupSize`≥16.
- **GeGlu flat-midpoint bug (same as the CUDA one):** decompose `outerIdx=i/D; d=i%D` then
  `inputX=outerIdx*2*D+d`; a multi-row `[2,2,2*D]` test is the regression guard.
- **`Span<T>(ptr,(int)(Size/sizeof(T)))` truncates 64-bit element counts** above int.MaxValue (Vulkan
  analogue of the CUDA im2col overflow) — throw instead of returning a partial view.

### Memory, synchronization & buffer lifetime

- **"Every-N-dispatches" auto-flush must respect op atomicity — drain only at op boundaries.** Mid-op
  flush freed shared Q/K/V upload buffers still in use by later SDPA heads → garbage from head 2 onward.
  Fix: an `OpScope`/`EnterOp()` RAII nesting counter; wrap public ops.
- **Deferred-free timeline tag must be `_value + 1`** (the NEXT tick the recording op will signal), not
  `_lastSubmitted`. Tagging with the already-submitted tick lets the next reclaim destroy a still-pending
  buffer → latent UAF.
- **Slab granularity matters more than allocation count near VRAM limit.** 256MB slabs OOM'd mid-load on a
  12GB 3060 (Flux ~12GB); 64MB/8MB slabs fit into post-deferred-free gaps. Add an `OnOutOfMemory`
  drain+retry.
- **Vulkan streams no weights, whatever the recipe declares.** It has no `StreamingCache`, so
  `BlockStreamingScope.Open` preloads every block; "model supports BlockStreaming" in the memory line is the
  recipe's capability, not the backend's. A DiT bigger than the card fills it and fails on some later
  `vkAllocateMemory` (MovieRoll's 33 GB F32 file on a 4090, 2026-12-05). Size fits from the header, and size
  files with `LinkedFileLength`: a symbolic link's `FileInfo.Length` is its own (83 bytes on that box). Resolve links segment by segment (`FileSystemPathIdentity.Canonicalize`), not by joining a relative target to the path as written: a Hugging Face snapshot shard (`../../blobs/<sha>`) under a linked model folder otherwise points outside the cache.
- **Cache-miss upload buffers must be tracked and drained** or each step leaks one `VkBuffer` per miss
  (Mesa validation catches it, the NVIDIA blob doesn't).
- **`VkAccessFlags2` sync2 constants are easy to get wrong** and NVIDIA over-flushes so tests pass anyway:
  `UniformRead=0x08`, `ShaderStorageRead=0x200000000`, `ShaderStorageWrite=0x400000000`,
  `ShaderSampledRead=0x100000000`. A wrong compute-to-compute barrier silently drops the write→read hazard.
  Pin with CPU-only constant regression tests. Same for coopmat sType values
  (`COOPERATIVE_MATRIX_PROPERTIES_KHR=1000506000`, `..._FEATURES_KHR=1000506001` — reverse of intuitive
  order).
- **`nonCoherentAtomSize` flush/invalidate must align both ends:** `start=AlignDown(off,atom);
  end=AlignUp(off+size,atom)` — computing size independently can miss the buffer tail (silent stale data on
  non-coherent/ReBAR drivers).
- **A host-side write into a small "control" buffer (decode-graph token-id/position/history/counter) can
  race ahead of an already-recorded-but-unsubmitted dispatch that still needs the OLD value.**
  `VulkanBackend.Dispatch()` batches multiple dispatches into one command buffer, submitted only at
  `FlushThreshold` or on an explicit sync — a mapped-memory host write bypasses that queue entirely and
  takes effect immediately from the CPU's perspective, regardless of whether the GPU has actually consumed
  the buffer's previous contents yet. Found via `ApplyRepetitionPenaltyStep_MatchesHfConventionWithRepeats`
  failing ONLY on llvmpipe (passed on the 3060): 5 token ids written in a loop, each immediately followed
  by a dispatch reading the CURRENT id — every dispatch ended up reading the LAST id written, since llvmpipe
  deferred all 5 dispatches' actual execution until later, by which point every write had already
  happened. This is a genuine race, not an llvmpipe-only quirk — it happened to not manifest on the 3060
  under this test's specific batch size/timing, which is not something to rely on. Fixed by having
  `VulkanBackend.WriteScalarBuffer` call `Sync()` (submit pending work + host-wait) before writing —
  correct but synchronous; a future optimization would record the write as a `vkCmdUpdateBuffer` into the
  same batched command buffer instead, matching CUDA's async-copy-on-an-in-order-stream approach with no
  host wait needed. General lesson: any op that writes host-visible memory a PRIOR, not-yet-flushed
  dispatch might still read must sync first, or its "before" write can retroactively become "after."
- **`VulkanMemoryAllocator` used to destroy a "dedicated" (>= 16 MB, `DedicatedThreshold`) block the
  instant its one allocation was freed** (`Free()` called `Dispose()` + `_blocks.RemoveAt(i)` whenever
  `IsDedicated && LiveAllocations == 0`), instead of pooling it like slab blocks. Any op producing a
  transient output >= 16 MB (`Silu`/`Gelu`/`RmsNorm`/`LayerNorm` all allocate a fresh `outBuf` per call)
  paid a real `vkAllocateMemory`/`vkFreeMemory` round trip on **every single dispatch** — measured
  (2026-07-28, RTX 4090) at a sharply non-linear ~30x cliff: 956 μs at 1.31M elements (5.24 MB, under
  threshold) vs 29,652 μs at 5.24M elements (20.97 MB, over threshold) for the SAME `Silu` op, a 31x time
  jump for only a 4x element-count increase. `BroadcastAdd` (writes in place, no fresh allocation) didn't
  show this at the same sizes — the tell that pointed at the allocator rather than the compute shaders.
  Fixed by removing the special-casing: dedicated blocks are now scanned for reuse exactly like slabs
  (any request that fits a block's free-list is served from it, not just an exact-size match — see
  `VulkanMemoryAllocator.Allocate`'s unified scan loop) and are only actually destroyed under memory
  pressure via the existing `ReleaseEmptySlabs()` OOM-retry path, matching how slabs already behaved.
  Result: the 5.24M-element case dropped from 29,652 μs to 4,420 μs (~7x). Regression-guarded by
  `VulkanLeakTests.Vulkan_100Iter_LargeTransient_PoolsInsteadOfReallocating`, which asserts BOTH that VRAM
  usage plateaus (no leak from keeping blocks alive) and that the live block count stays flat after a
  short warm-up (proving reuse, not just absence-of-leak) — note the warm-up needs ~20 iterations to reach
  steady state for a dual-large-buffer op (upload + output), not 1, because the transient-upload list only
  drains every `FlushThreshold` dispatches.

### Missing `VulkanBackend` overrides — the recurring bug class

- **`KvCacheAppendDev`/`FlashAttentionDev`'s device-position variants must actually READ the device
  buffer, not just accept and ignore it while forwarding the caller's other arguments.** Real callers
  (`GenericTransformer.ForwardGraphDecodeStep`) pass literal placeholder values for the plain
  `offset`/`kvLen`/`qOffset` parameters (e.g. `KvCacheAppendDev(kCache, k, 0, devicePos)` — the `0` is not
  a real offset, it's a "this doesn't matter, devicePos is authoritative" marker) — a passthrough that
  forwards those placeholders to the non-`Dev` method (`KvCacheAppend(buffer, newKv, offset)`) would
  silently append/attend at the WRONG position every step (e.g. always slot 0) the instant
  `GraphDecodeSupported` is on, corrupting the KV cache with no exception or visible symptom short of wrong
  model output. Caught in code review (an advisor pass), not by a test — the bug was invisible with
  `GraphDecodeSupported` left at its default OFF. Fixed by giving both a real device-buffer-reading kernel
  variant (`kv_cache_append_dev.comp.glsl`, `sdpa_flash.comp.glsl`'s `HAS_DEVICE_POS` compile flag) that
  reads the actual slot/length from `Pos_[1]`/`Pos_[0]` (the same `{kvLen, qOffset}` buffer
  `rope_decode_step` already reads). Regression tests deliberately pass a wrong/stale placeholder alongside
  the real devicePos value specifically to prove the placeholder is ignored, not merely that a plausible
  value happens to be correct by coincidence.
- **`ConvTranspose1d` on Vulkan rejected `groups != 1`.** The shader had no `groups` field, so depthwise upsamples
  (BigVGAN-style, Kokoro's pool) and grouped Mimi or PocketTTS calls threw `NotSupportedException`. The shader now takes
  `groups` with weight `[C_in, C_out/groups, K]`; the parity test is `VulkanConvTranspose1dParityTests`. If a grouped
  call throws now, check its weight and channel shapes against that layout first.
- **`SliceLastDim`, `ApplyRope`, `KvCacheAppend` had NO `VulkanBackend` override at all** — every call
  fell through to `IBackend`'s CPU-loop default, which reads `.DataPointer` directly. On a GPU-resident
  input that forces a full device sync + host readback (`GetD2hSyncCount`), and the next GPU op needing
  the result pays a fresh H2D re-upload on top (`GetTransferCacheStats`'s miss count) — invisible unless
  you're specifically instrumenting for it, which is exactly why Phase 2 built that instrumentation
  first. A synthetic LLM decode-step measurement
  (`VulkanLinearProfileMeasurement.Measure_LlmDecodeStep_ResidencyVsDispatchOverhead`) showed
  `SliceLastDim` alone accounted for 2 of 5 D2H syncs/step (the QKV split, and `GluActivate`'s own
  internal `SliceLastDim`-based gate/up split — fixing the shared primitive fixes both call sites via
  ordinary interface dispatch, no `GluActivate` override needed). Fixed by adding real GPU dispatches
  (new shaders `slice_last_dim.comp.glsl`, `apply_rope.comp.glsl`, `kv_cache_append.comp.glsl`) —
  2026-07-29, dropped the decode step from 2.581 ms/5.0 syncs to 1.461 ms/1.0 sync per step (see
  `benchmarks/scoreboards/VULKAN.md`). `ApplyRope`/`KvCacheAppend` mutate their buffer in place, so the
  dispatch re-caches the SAME tensor via `CacheOutput` after writing — without that, a later reader would
  either see stale pre-write data (if it happened to already be host-resident) or force a needless
  re-upload (if `GetBuffer`'s cache-miss path re-uploaded the tensor's now-stale host copy). `ApplyRope`'s
  CPU reference assumes q and k have the SAME `numHeads` (it loops `q.Shape[2]` for both) — GQA models
  with different Q/K head counts use `ApplyRopeSingle` per-tensor instead; the Vulkan shader matches that
  same MHA-only contract, it doesn't add GQA support IBackend's own default doesn't have.
- **`CopyTo` was unconditionally a host-side `Buffer.MemoryCopy`**, forcing a D2H sync on `source`
  whenever it happened to be GPU-resident (the common case — `CopyTo` is mostly used as shape-view glue
  between two GPU ops), then an H2D re-upload of `destination` the next time a GPU op read it. Fixed by
  adding `VulkanGpuTransferHelper.TryGetCached` (peeks the weight/activation cache **without** uploading
  on a miss, unlike `CopyToDevice`) so `VulkanBackend.CopyTo` can take a `vkCmdCopyBuffer`
  device-to-device fast path when `source` is already cached, falling back to the original host memcpy
  only when it genuinely isn't (a truly host-only source is cheaper to memcpy directly than to promote to
  the GPU). Closed the decode step's last D2H sync: 1.461 ms/1.0 sync → 1.382 ms/**0.0 syncs** per step.
- **No fused/online-softmax attention existed on Vulkan at all** — `ScaledDotProductAttention`
  materialized the full `[Sq,Skv]` score matrix (3 dispatches: matmul, softmax, matmul), which is the
  documented root cause of the Wan-video full-resolution OOM (a single self-attention call there needs a
  ~19-25 GB score matrix), and `FlashAttention`/`FlashAttentionDev` fell through to the CPU reference
  entirely. Fixed (2026-07-29) with `sdpa_flash.comp.glsl`: one workgroup per (batch, head, query row),
  each of 32 threads (`TILE`) owns one key within the current 32-key KV tile (so scoring a tile needs no
  cross-thread reduction, only a tile-level online-softmax combine done by thread 0 over 32 values) —
  standard tiled online-softmax flash attention with Br=1. Shared-memory budget: `TILE*MAX_D*4 bytes * 2
  arrays (K,V) = 32*128*4*2 = 32 KiB`, safely under the common 48 KiB limit; `MAX_D=128` bounds real head
  dims, the rare >128 case (some SDXL variants use 160) falls back to the old materialized path rather
  than corrupting shared memory. `VulkanBackend.ScaledDotProductAttention`/`FlashAttention` both route
  through one shared `DispatchFlashAttention` helper. Supports causal masking, GQA (query head `h` reads
  kv head `h/(hq/hkv)`), a sliding window, and (a separate `HAS_MASK=1`-compiled module, same convention
  as `snake`'s `USE_BETA`) an optional additive `[Sq,Skv]` mask broadcast across batch/head. Does NOT
  support softcap/sink/ALiBi (Gemma-2/GPT-OSS/MPT-class) — those fall through to `FlashAttentionKernels`'s
  CPU reference, a documented scope boundary (none of these appear at Wan-video scale, so it doesn't
  block the OOM fix). Sets `FlashDecodeSupported => true`, unblocking Zonos onto the GPU-resident path.
  Measured (RTX 4090): the exact previously-unrunnable shape (B=1,H=24,S=16384,D=128) now completes in
  9.8 s using only the Q/K/V/O tensors' own memory — see `benchmarks/scoreboards/VULKAN.md` for the full
  before/after and the honest ceiling (this is a correctness-first design, ~30-430× slower than CUDA's
  cuDNN-fused kernel depending on shape; Phase 5 tunes it).
- **Real bug the new tests caught before shipping**: the first `sdpa_flash` version indexed the K/V
  buffer's per-head stride using `skv` (the number of VALID kv positions to attend over), which is only
  correct when the buffer is EXACTLY that size. Any real KV-cache buffer — always over-allocated to a
  max sequence length, with only a prefix currently valid — would have silently read the wrong memory for
  every position past the first head's block. Every test using an untruncated K/V tensor (`skv ==
  key.Shape[2]`) passed regardless, which is exactly why this needs an explicit test shaped like a real
  KV cache (`Backend_FlashAttention_GqaAndKvLenLessThanBuffer_MatchesCpu`: `kvLen=9` into a
  `maxSeq=32`-capacity buffer) rather than trusting same-size tests to generalize. Fixed by adding a
  separate `kvCapacity` push-constant field (the buffer's real `Shape[2]`) distinct from `skv` (the loop
  bound), and using `kvCapacity` for the per-head stride.
- **Krea2 VAE decode ~2300× vs CUDA — root-caused to a missing `VulkanBackend` override, NOT a kernel-
  throughput ceiling; fixed** (2026-07-31, RTX 4090). Following on from the Phase 7 work above, a
  `HARTSYINFERENCE_VK_PROFILE=1` breakdown of the ~33s VAE-decode phase showed `Conv2D` (the decoder's
  visible GPU op) totaling only ~32ms — nowhere near 33s. The other VAE ops (`Add`, `Clamp`, `Fill`, `Scale`,
  `Silu`) don't call `EnterOp()` at all (see the profiler-blind-spot entry below), so they didn't even show
  up to explain the gap; the actual culprit, `WanRmsNormChannel`, had **no `VulkanBackend` override at all**
  — every call fell through to `IBackend`'s CPU-loop default, which reads/writes `.DataPointer` directly: a
  full D2H sync, a single-threaded scalar reduction over C with a cache-hostile stride-`spatial` access
  pattern (each channel step is a full `spatial`-sized row apart — at `QwenImageVaeDecoder`'s one call site,
  the decoder's FINAL head norm, that's `[1,96,1024,1024]`, ~402 MB, the worst possible shape for this
  fallthrough), then an H2D re-upload for whatever consumes the result. `CudaBackend` has always had a real
  kernel for this op (`wan_vae_rms_norm_channel.cu`) — Vulkan never did. Fixed with a straight GLSL port
  (`wan_rms_norm_channel.comp.glsl`, one invocation per `(b, spatial)` position, F32 only, matching both
  references) — **accumulates in `float`, not `double`**: the CUDA/CPU references use double for the sumSq
  reduction, but `shaderFloat64` isn't guaranteed device-wide (this backend targets AMD/Intel too) and C is
  small (≤ a few hundred), so the float-vs-double delta is negligible; don't reach for GLSL `double` on this
  codebase's Vulkan backend without checking `shaderFloat64` is actually requested as a device feature first
  (it isn't, anywhere in this codebase). Result: **VAE decode dropped from ~33.0s to ~0.5–0.65s (~50–65×,
  run-to-run jitter)** — now inside the normal hand-written-GLSL-vs-cuDNN band (~30–50×, consistent with the
  GEMM scoreboard), not a pathological outlier. Full generation: 331.1s → 296.2s (~10.6%). Regression-gated by
  `Backend_WanRmsNormChannel_MatchesCpu` (both the gamma and no-gamma paths), 3060 + llvmpipe, 132/132 suite
  green. Lesson for future op-gap hunts: grep every `backend.*` call site in the model against
  `VulkanBackend`'s actual method list BEFORE assuming a profiled-but-small op is actually the bottleneck —
  a call that never dispatches never shows up as a large number anywhere.

### Shader toolchain & `build.sh`

- **Older `glslangValidator` (Ubuntu 22.04) rejects `-O`** — ship unoptimized SPIR-V, let the driver
  optimize (~100ms colder first-pipeline build).
- **Ubuntu's `glslang-tools` package (15.1.0-2~ubuntu0.24.04.2, Noble) cannot compile
  `matmul_int8.comp.glsl`**: its GLSL frontend has no `GL_EXT_integer_dot_product` extension entry at all
  (confirmed via `strings` on `/usr/bin/glslang` — it knows the SPIR-V-level `SPV_KHR_integer_dot_product`
  opcodes but never registers the GLSL `#extension` pragma), so `#extension GL_EXT_integer_dot_product :
  require` fails with "extension not supported" regardless of `--target-env`. The LunarG Vulkan SDK's
  bundled glslang (1.4.357.0 / glslang 16.4.0) compiles it correctly. Fix: don't rely on the distro
  package for this shader; extract `glslangValidator`/`glslc`/`spirv-val` from the LunarG SDK tarball
  (`https://sdk.lunarg.com/sdk/download/latest/linux/vulkan-sdk.tar.xz`, no install/sudo needed — the
  `x86_64/bin/*` + `x86_64/lib/*` subtree runs standalone) and point `GLSLANG`/`SPIRVVAL` env vars at it
  when running `src/HartsyInference.Vulkan/Shaders/build.sh`. All 36 other kernels compiled identically (byte-for-byte) with
  either toolchain, so this is an isolated extension-table gap, not a broader compatibility problem.
- **A full `src/HartsyInference.Vulkan/Spirv/*.spv` rebuild (2026-07-28, LunarG glslang 16.4.0) reproduced all 37
  previously-committed files byte-for-byte identical**, and additionally produced `maxpool2d_{f32,f16}.spv`
  and `depthwise_conv2d_{f32,f16}.spv`, which `VulkanBackend.cs` (`MaxPool2D`/`Conv2dDepthwise`, dispatching
  `"maxpool2d"+DtypeSuffix`/`"depthwise_conv2d"+DtypeSuffix`) had been dispatching against with **no
  compiled artifact on disk** — calling either threw a shader-load failure. Root cause: no SPIR-V compiler
  was available on the dev box, so `build.sh` had never actually been run there; the C# dispatch code and
  GLSL source already agreed, only the build step was missing. Fixed by rebuilding; regression-pinned in
  `VulkanBackendSmokeTests.Backend_MaxPool2D_Matches_Cpu` / `Backend_Conv2dDepthwise_Matches_Cpu`. The
  `Tanh`/`Elu` "dispatches to a nonexistent op-code, produces silent zeros" comment on
  `VulkanBackend.Tanh`/`.Elu` (ops 8/9) turned out to be **stale** — the committed `elementwise_{f32,f16}.spv`
  already contains both ops (confirmed via `spirv-dis` showing the `Tanh` ExtInst, and via
  `Backend_Tanh_Matches_Cpu`/`Backend_Elu_Matches_Cpu` passing on real hardware) — the comment describes a
  state before someone rebuilt and committed the artifact but never updated the code comment.
- **A `.comp.glsl` file existing is not sufficient — it must also be listed in `build.sh`'s kernel
  arrays.** `conv1d.comp.glsl`, `conv_transpose1d.comp.glsl`, and `snake.comp.glsl` had real GLSL source
  and matching `VulkanBackend.cs` dispatch code (`GetKernel("conv1d"+DtypeSuffix, ...)` etc. — see the
  three throw sites) but were never wired because `build.sh`'s `DTYPE_KERNELS` array simply never listed
  them; `build.sh` silently produces exactly what its arrays name and nothing else, so a shader can sit
  unbuilt indefinitely with no error. Always cross-check a new/renamed shader against `build.sh`'s arrays,
  not just against its own file existing.
- **`snake.comp.glsl` never actually compiled — `flat` is a reserved GLSL keyword** (the interpolation
  qualifier), not usable as a variable name; `uint flat = gl_GlobalInvocationID.x;` is a syntax error on
  any real compiler. Because no SPIR-V compiler was available on the dev box, this had never been caught.
  Renamed to `idx`.
- **`snake.comp.glsl`'s `USE_BETA` binding gap:** `Beta_` (binding 2) was declared only inside `#if
  USE_BETA == 1`, but `Out_` was hardcoded to binding 3 unconditionally — so the vanilla (`USE_BETA=0`)
  module has bindings `{0,1,3}` with a gap at 2. `VulkanDescriptorManager.CreateSetLayout` always builds a
  *sequential* `0..N-1` layout sized by buffer count (it has no SPIR-V reflection), so a 3-buffer vanilla
  dispatch would bind a real buffer to slot 2 while the shader's `Out_` still expects slot 3 — silent
  wrong output, not a validation error. General rule for any `#if`-gated binding: every variant's *used*
  bindings must independently be contiguous from 0, since the C# side has no idea which bindings a given
  preprocessor branch kept. Fixed by making `Out_`'s binding itself branch on `USE_BETA` (2 in the vanilla
  arm, 3 in the beta arm) instead of only gating `Beta_`. `USE_BETA` is also a `#define`, not a
  `layout(constant_id=...)` spec constant like `conv1d`/`conv_transpose1d`'s `HAS_BIAS` — it needs its own
  compiled module (`snake_beta_{f32,f16}.spv`, added to `build.sh` as explicit `compile_one` calls since
  it doesn't fit the array-driven dtype-only loop), not a spec-constant toggle on the vanilla module.

### Driver & device quirks

- **NVIDIA Linux blob under-reports promoted core features.** 535-series advertises `apiVersion 1.3.x` but
  returns zeros for `shaderFloat16`/`timelineSemaphore`/`bufferDeviceAddress`/`synchronization2`/
  `subgroupSizeControl`/`shaderIntegerDotProduct` through the **consolidated** v1.2/v1.3 feature structs
  (original extension structs return the truth). Fix: trust `apiVersion` for guaranteed-promoted features,
  gated by vendorID (NVIDIA 0x10DE / AMD 0x1002 / Intel 0x8086). Re-check on driver upgrades.
- **Multi-GPU dev boxes: `VulkanBackend`'s default `deviceOrdinal: 0` is NOT nvidia-smi's index 0.**
  Vulkan's own enumeration order put the RTX 4090 at ordinal 0 and the RTX 3060 at ordinal 1 on this box
  (confirmed via `vulkaninfo --summary`), independent of `nvidia-smi`'s ordering. If another process (e.g.
  a live SwarmUI/ComfyUI session) has the ordinal-0 GPU's VRAM mostly claimed, Vulkan tests silently target
  the busy card and can spuriously `ErrorOutOfDeviceMemory` on workloads that would fit easily on an idle
  card — this is not a shader or backend bug. Mesa's `VkLayer_MESA_device_select` implicit layer (already
  present via `mesa-vulkan-drivers`) accepts `MESA_VK_DEVICE_SELECT=<vendorID>:<deviceID>` (list candidates
  with `MESA_VK_DEVICE_SELECT=list vulkaninfo --summary`) to pin ordinal 0 to a specific physical device —
  works even for pure-NVIDIA multi-GPU boxes, not just mixed-vendor ones. Useful for CI/benchmark scripts
  that need a deterministic, known-idle target.
- **`ErrorDeviceLost` from `vkQueueSubmit2` around large attention calls on a Windows display card** (driver event
  `nvlddmkm` 153; RTX 3060, driver 610.88, default watchdog settings). Seen twice, surfacing during a dense attention call: F32
  operands at 42,240 tokens and 8 heads, and BF16 operands at 14,080 tokens and 1 head (head dim 128). Block-sparse attention
  had run in the same process just before both, the first time as one unsplit 754 ms dispatch. **Cause not established, not
  fixed.** Long work in one submission is one candidate; `BlockSparseAttention` now splits large passes
  (`DispatchBlockSparse`), dense attention is unchanged. After a device loss, read the Windows System event log before running
  again, and size up from the smallest case. [Both runs](../../benchmarks/attention/reports/block-sparse-3060.md#device-losses-in-earlier-runs).
- **Push descriptors regressed 7% on NVIDIA** (pool-ring is highly tuned there) — not every "best
  practice" generalizes; kept default-off, opt-in `HARTSYINFERENCE_VK_PUSH_DESCRIPTORS=1` for AMD/Intel.
- **INT8 `dotPacked4x8` overload is selected by operand type:** `uint[]` → unsigned, `int[]` → signed.
  Same bytes, different interpretation.
- **llvmpipe gaps surfaced by a full-suite sweep (2026-07-28), not yet root-caused — tracked, not fixed
  here:** `Backend_Linear_FP8Weight_CachedCast_Matches_Cpu` fails on llvmpipe with large numeric errors
  (maxAbsErr ~7128) rather than gracefully throwing/skipping — `cast_f8e4m3_f16.spv` is unchanged by the
  2026-07-28 rebuild (byte-identical), so this is pre-existing llvmpipe FP8-cast behavior, not a
  regression. Separately, `PipelineCache_PersistsToDisk_AcrossBackends` fails on llvmpipe — the reloaded
  on-disk pipeline cache is 32 bytes (header-only) instead of >1KB, suggesting llvmpipe's
  `vkGetPipelineCacheData` doesn't retain pipeline blobs the same way the NVIDIA driver does. Both pass on
  the 3060 and 4090. Neither blocks NVIDIA-target work; flag for a dedicated llvmpipe investigation before
  treating llvmpipe as a full correctness oracle for FP8/pipeline-cache-dependent paths.
- **llvmpipe: a workgroup with most threads early-returning (`if (gid >= total) return;`, common when a
  dispatch's element count is smaller than one workgroup) produces wrong output for the threads that DON'T
  return** — observed as several dequant-shader output elements reading back as exactly `0`/`-0` instead
  of the correct value, specifically on the FIRST test pass which used a small (96-256 element) buffer
  that left the sole workgroup mostly idle. Bumping the test to an element count that's an exact multiple
  of the workgroup size (256) made it pass everywhere — which also happens to be the realistic case: real
  GGUF weight tensors are always whole numbers of quant blocks, so a real dequant dispatch only has a
  partially-occupied workgroup on its very last one (if at all), not throughout. Not root-caused (no
  `barrier()`/subgroup ops in these shaders, so this shouldn't matter architecturally) — tracked
  alongside the FP8-cast and pipeline-cache llvmpipe gaps above as a known, undiagnosed llvmpipe quirk,
  not something blocking NVIDIA-target work.

### Numerics

- **GLSL has no built-in `erf`** — use Abramowitz & Stegun 7.1.26 (max err 1.5e-7) for exact GELU.

### Testing & profiling

- **Env-var opt-in flags read into `static readonly` fields aren't unit-testable within one test process**
  (xUnit runs many tests in the same process, so the field is already frozen from whatever the env var was
  — or wasn't — set to at first touch of the type). `TryDispatchInt8Linear`'s gate started this way; fixed
  by moving to a settable *instance* property (`EnableInt8Linear`, defaulted from the env var in the
  constructor) matching `CudaBackend.EnableW8A8`'s existing pattern — tests flip it directly
  (`backend.EnableInt8Linear = true`) with no env var or fresh process needed. Prefer this pattern for any
  new opt-in switch that correctness tests need to exercise both on and off.
- **Run the whole Vulkan suite against a non-NVIDIA ICD before believing it is vendor-neutral.** Mesa ships a
  software Vulkan driver, so this costs nothing and needs no AMD or Intel card:
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json HARTSY_REQUIRE_BACKENDS=1 HARTSY_ALLOW_SOFTWARE_GPU=1
  dotnet test tests/HartsyInference.Vulkan.Tests --filter Category=GpuIntegration`. Two things make it worth the
  wall-clock: llvmpipe reports **subgroup size 8**, so any reduction that assumes a 32- or 64-wide wave is wrong
  there and only there (this is how the cross-subgroup fold bug in `VulkanCrossVendorTests` was found), and it
  advertises no cooperative matrix, so every coopmat path takes its fallback — the branch NVIDIA hardware never
  exercises. `HARTSY_ALLOW_SOFTWARE_GPU=1` is required or `BackendGate` refuses the device and the tests that use
  it fail for that reason rather than a real one. It is a correctness oracle only; never read a timing off it.
- **The Wan-video-scale smoke test (`Backend_FlashAttention_WanVideoScale_CompletesWithoutOom`) takes
  hours on llvmpipe** (measured: killed after 2.85 CPU-hours, still running) — software-rasterized
  scalar execution of 16384×24 = 393,216 workgroups × ~512 serial KV-tile iterations each has no
  business running on a CPU emulator. The test now skips itself when `Vk.DeviceName` contains
  "llvmpipe"; it proves no-OOM/finite-output on real hardware, which is not something llvmpipe's
  correctness-only role needs to cover — don't remove the guard to "get more coverage."
- **GGUF k-quant/legacy-quant dequant shaders added** (2026-07-29): `dequant_{q4_0,q5_0,q8_0,q4_k,q5_k,
  q6_k}.comp.glsl`, mirroring `native/cuda/dequant/*.cu`'s bit-packing exactly (block/super-block layouts,
  `get_scale_min_k4`, Q6_K's 4-outputs-per-thread pattern) — closes the explicit open `ROADMAP.md` §3
  item. Read as raw `uint[]` words (no 8-bit storage extension needed) via a `readByte(byteOffset)`
  helper that extracts one byte at an arbitrary — including unaligned — offset, and `unpackHalf2x16` to
  reinterpret two bytes as an FP16 scale without needing `float16_t` STORAGE support on the input side
  (core GLSL, no extension). Wired into `VulkanBackend.CastIfNeeded` — the SAME generic weight-dtype-cast
  path already used for FP8→F16 — so dequant happens lazily on first use exactly like
  `CudaBackend.CastOnGpu`'s identical quantized-source handling; there is no separate "model loading"
  step on either backend. Validated against `HartsyInference.ModelAssets.Gguf.GgufDequantizer` (the
  engine's own production CPU codec, not a hand-rolled test reimplementation) — all 6 formats matched on
  the first real run once the `ByteSize` bug above was fixed.
- **`HARTSYINFERENCE_VK_PROFILE=1` has a blind spot: `Add`/`Clamp`/`Fill`/`Scale`/`Silu`/`Gelu`/`Sigmoid`/
  `Tanh`/`Elu` never appear in its output, however expensive, because they call `DispatchElementwise`
  directly without ever opening an `EnterOp()` scope** (found 2026-07-31 while chasing the VAE-decode entry
  above — the first profile read as "`Conv2D` = 32ms" against a 33s phase, which is the profiler silently
  omitting the real cost, not measuring a fast op). `VulkanProfiler.Record` is only called from
  `OpScope.Dispose()`; any op whose public method dispatches without wrapping `using OpScope _ =
  EnterOp();` is invisible to the profile table regardless of how much host-wall or GPU time it actually
  costs. Not fixed this session (wrapping these would also change their auto-flush timing — `Dispatch()`'s
  own inline `_dispatchesSinceSubmit >= FlushThreshold && _opNestingDepth == 0` check currently fires
  differently for un-scoped ops than `OpScope.Dispose()`'s equivalent check would, a behavior change that
  needs its own verification pass, not a same-session bolt-on). When profiling a Vulkan phase and a
  suspiciously small op total doesn't add up to the phase's wall-clock, check for un-scoped elementwise ops
  before concluding the gap is unexplained.

### Correctness & verification discipline

- **"No NaN" is not "correct".** Forcing F32 activations on Vulkan removed a NaN and was recorded as a
  fix; the image it produced was pure noise. Every end-to-end claim needs the output actually looked at,
  not just checked for finiteness or for not-all-black.
- **Static call-site analysis cannot rule out runtime gaps.** Five real backend gaps were found only by
  re-running the same real-weight generation after fixing the previous one. Budget for iteration.
- **Graph/step capture is model-dependent.** A Vulkan-native capture mechanism (persistent command pool +
  reusable command buffer + fence) was proven correct in isolation but did not fit the model's memory
  profile. Prove the mechanism separately from proving it helps.
- **`dotnet test` prints `Passed!` after the test host crashes: a thread of the NVIDIA Vulkan driver.** Located,
  and the engine now keeps off the path that sets it off (below). On the RTX 3060 (driver 610.88, Windows 11) the LLM GPU
  lane (`--filter Category=GpuIntegration -f net10.0`) ended after about 10 seconds with `Passed! - Failed: 0,
  Passed: 100, Skipped: 19, Total: 119` where the same filter and framework list 345 tests. Further up, the console
  said `The active test run was aborted. Reason: Test host process crashed` and `Test Run Aborted.`; the TRX
  outcome was `Failed` and the exit code 1. A search for failed tests finds none.
  - **How often** (2026-11-21, one card shared with other sessions, so the rate moved with the load): the lane, about
    2 of 25 runs. `AttentionPreparationEvidenceTests` alone in its process: 3 of 25, 1 of 29, 1 of 8, 0 of 12, 2 of
    3, 3 of 11, then 1 of 28 once the machine was quiet. The test `--blame` names as running changes from crash to
    crash, and has been a CUDA test and a test that computes on the host only.
  - **What dies.** A native thread whose start routine is `nvoglv64.dll+0xA3D280`. Decoded from the DLL, it does
    `mov rbx, rcx; ...; mov rcx, rbx; call qword ptr [rbx+10h]`: it calls a function pointer held in its argument
    block, and that block holds garbage. So it faults at `nvoglv64.dll+0xA3D2A5` on a non-canonical address, or
    jumps to `0`, to `0xFFF000000F7`, or to an address inside the block itself, as a freed heap block would give.
    Its stack is `BaseThreadInitThunk` and `RtlUserThreadStart` and nothing else: no code of ours, so no managed
    exception and nothing on stderr. Windows records each one in the Application log (source `.NET Runtime`, event
    1026, `testhost.exe`, exception code `c0000005`). 32 crashed hosts were recorded from inside the process (see
    below), every one with this signature.
  - **What sets it off.** A process that creates a `VulkanBackend`, has it compile the cooperative-matrix attention
    pipelines (`ScaledDotProductAttention` at head dim 64 with the F16 permission, on a pipeline cache that does not
    already hold them) and destroys it, again and again, with no other Vulkan instance alive. That is necessary, not
    sufficient: the same loop, every round on an empty cache directory of its own, crashed 5 of 5 while other jobs
    shared the machine, 0 of 5 half an hour later when it was quiet, and 5 of 8 with every CPU core kept busy. The
    lane crashed about 2 of 25 times on the shared cache file, 10 of 12 on a private empty directory during a busy
    stretch, and 1 of 5 the same way on a quiet one. What the rate follows is not pinned down: load on the machine
    is the best lead, and an empty cache alone is not it. One process per variant: that loop ended the process in 9
    of 9 processes, at rounds 4 to 35, usually with the main thread inside `vkDestroyDevice`, twice while the next
    backend was being created, once during the next attention call. A pause of 1 s before the destroy did not help.
    The loop survived with only an instance (100 rounds), an instance and a device (100), a backend that ran nothing
    (100), a backend that ran `Scale` (40), a backend that ran the scalar attention kernel (40), and one backend
    reused for 200 cooperative-matrix calls. Reading the output back every round made it rarer: at 40 rounds the
    host crashed in 1 of 3 processes with the read and 3 of 5 without.
  - **What stops it.** One more Vulkan instance alive in the process. With an idle `VulkanInstance` held for the
    whole loop, or an idle `VulkanBackend`, 40 rounds survived, and a round cost about 0.2 s where it had cost up to
    1.8 s. So `VulkanInstance` creates one more instance before the first and never destroys it
    (`VulkanInstance.HoldsProcessInstance`); `diagnostics.vkKeepInstance` turns that off, and a process that never
    touches Vulkan (no backend, no `VulkanContext` device count, which `auto` asks for only when CUDA is not taken)
    never creates it. `VulkanBackendTeardownTests` is the loop, every round on an empty cache directory of its own:
    alone in its process, interleaved over one afternoon, it crashed the host in 10 of 18 runs with the setting off
    and 0 of 13 with it on. The lane, 5 runs each way on a quiet machine: 1 crashed with the setting off, 0 with it
    on, which by itself separates nothing (the lane runs its classes in parallel, so another class usually has an
    instance alive). A census of the threads that start inside `nvoglv64.dll` shows what the hold changes: with the
    setting off every backend starts 5 threads at `+0xA3D280` and ends them when it is disposed; with it on, one of
    those exists before the first backend and lives for the process, and each backend starts and ends 4. The same
    threads start whatever the backend then runs, so that does not say why only the cooperative-matrix path
    crashes, and that the crash runs into that one thread or its state is an inference, not something seen in the
    driver. Not checked: other driver versions, the RTX 4090, other vendors, Linux.
  - **Leads that did not hold** (the first was reported as the cause before it was checked):
    - a leak of the computed buffer in `VulkanBackend.CacheOutputCastingFrom`. **That report was wrong.** The method
      ends with `_xfer.FreeDevice(computed)`; it had been read through a command that cut off its last line. Read
      to the end of a method before calling it a leak;
    - a finalizer running after its device. The six Vulkan finalizers and `VulkanDevice.Dispose` were logged
      through a crashed run: 61 devices disposed, no finalizer ran. A forced-collection repro crashed 3 of 3 in one
      sitting and survived 6 of 6 an hour later on the same binaries, so it showed nothing about collection;
    - the `VulkanPipelineCache: failed to persist cache ... being used by another process` warning just before
      it, or a damaged cache file. The write is caught and logged, and nothing tied the file to the crash;
    - OBS Studio's capture layer. `graphics-hook64.dll` is loaded into every Vulkan process on a machine with OBS
      installed (the implicit layer `VK_LAYER_OBS_HOOK`), and it is on the stack of the thread inside
      `vkDestroyDevice`. Interleaved A/B on the evidence class, the layer on against
      `DISABLE_VULKAN_OBS_CAPTURE=1`: 3 crashed of 11 against 3 of 10, with the hook DLL confirmed absent in the
      second arm. So the crash does not need the layer; whether the layer changes its rate, that sample cannot say.
  - **How to capture a native crash like this one.**
    - `--blame` names a test, which here was not the cause. `--blame-crash` writes no dump without procdump.
    - `DOTNET_DbgEnableMiniDump=1` with `DOTNET_DbgMiniDumpType=2` fails on a process with a GPU context
      (`MiniDumpWriteDump - Only part of a ReadProcessMemory or WriteProcessMemory request was completed`). Type `1`
      writes a usable dump of about 300 MB, without the memory that names managed frames or the exception record.
    - What named the thread: a first-chance vectored exception handler (`AddVectoredExceptionHandler`) installed
      from a `[ModuleInitializer]` in the test assembly, with an `[UnmanagedCallersOnly]` callback. On an access
      violation that is not a managed null dereference it appends to a file the instruction and its module, the
      registers, `Environment.StackTrace` (the managed callers of the native call that faulted, when the thread has
      any) and the module of every return address on the stack, then lets the exception continue. It was a scratch
      file and is not in the tree; it is about 120 lines and worth making a test utility if a second native crash
      turns up.
    - Then a loop in one process per variant, each going one stage deeper, found the trigger in minutes where the
      lane had taken hours.
  - **A pass line alone is not a pass.** Compare the total with `dotnet test --list-tests` under the same
    `--filter` and one `--framework` (the repo builds two, and an unscoped listing doubles the count; a theory
    whose data cannot be serialized lists as one entry and runs as several, so allow for that), search the output
    for `aborted`, and check the exit code: a crashed run exits 1.

### GEMM acceleration: what was tried, and what holds

A long coopmat/performance investigation (2026-07-30 → 08-02, Krea2 on RTX 4090 + 3060 + llvmpipe) is
condensed here to its transferable conclusions. The blow-by-blow — per-run timings, reverted branches,
variance tables — lived in this file and was removed on 2026-08-06; it is in git history, and the standing
writeup is `docs/Checklists/ROADMAP.md` §3 plus `benchmarks/scoreboards/VULKAN.md`.

- **Coopmat1 requires M, N and K to all be exact multiples of 16** — it has no partial-fragment support
  without host-side padding. A DiT's joint sequence is `imgSeq + txtSeq`, and `txtSeq` is the encoded
  prompt length, so it essentially never lands on a multiple of 16 (measured: `imgSeq=4096`, `txtSeq=13`
  → 4109). Result: **0.8% (16/2112) of a real generation's GEMMs reached coopmat**; the rest fell to
  `matmul_tiled`. An F32→F16 compute-dtype gate looked like the blocker and was not — fixing it moved
  engagement by zero. **Shape is the blocker, not dtype.**
- **Do not pad M with a scratch buffer + a separate device-to-device copy.** That design passed a
  CPU-reference correctness test at the real non-aligned M, a 200-iteration no-`Sync()` stress test at full
  scale, and two full CLI runs — then produced `ErrorDeviceLost` on a longer run. Same-queue submission
  order does **not** guarantee memory-visibility ordering across separate `vkQueueSubmit2` calls; only a
  barrier *within* one command buffer does. The safe design is ggml's (`mul_mm.comp`): an `ALIGNED`
  specialization constant selecting between an unconditional fast path and a bounds-checked
  shared-memory-staged load/store, so everything stays inside one dispatch.
- **`VK_NV_cooperative_matrix2` is the one real win.** Workgroup-scope (not subgroup-scope), addressed via
  `tensorLayoutNV` + `coopMatLoadTensorNV`/`coopMatStoreTensorNV` against global memory, with built-in
  bounds clamping (`gl_CooperativeMatrixClampModeConstantNV`) — so M/N/K need not be tile multiples at all,
  which is exactly the coopmat1 blocker above. It is now default-on.
- **Register blocking (ggml's core coopmat optimization) was a net loss here.** The Vulkan-vs-CUDA gap is
  not primarily an arithmetic-intensity problem, so the usual data-reuse lever does not pay.
- **Nsight Compute cannot profile Vulkan** — it is CUDA-only, and pointing it at a Vulkan process reports
  `No kernels were profiled`. `vulkan-validationlayers` (apt) catches API misuse but not throughput.
  Budget for this before planning a Vulkan profiling pass.
- **Never compare benchmark runs across sessions on a shared box.** A reported "~5% coopmat2 regression"
  was cross-session variance, not a property of the code; a controlled same-session comparison reversed the
  sign. Report n, stdev and a Welch's t — a 3.9% mean difference at t≈0.92 is not a result. Also check for
  *other* processes on the GPU (an idle-looking ComfyUI backend held 12.7 GB mid-investigation and
  confounded a whole day of runs).
- **Step-graph capture's retain-everything design causes a one-time VRAM peak, not a leak** — it is
  deterministic and fires identically with the feature on or off. Diagnose from a per-cache breakdown
  (weight / activation / weight-cast / graph-retained), not from a running byte counter.
- **Still open:** full-process wall-clock is ~53× slower than CUDA per marginal denoise step, far beyond
  the ~8–16× isolated GEMM gap. An allocator pooling bug is real and worth fixing but was measured *not* to
  explain the per-GEMM-call cost. Root cause unresolved — see ROADMAP §3.

## LLM / GGUF loading gotchas

- See also GGUF sign/rescale bakes under [Quant](#quant--fp8--w8a8-numerical-findings) (Mamba `ssm_a`,
  RWKV-6 rescale) and the SigLIP mmproj swap under [Weight layout](#weight-layout--transpose--converter-parity).
- **Qwen3.5 Gated DeltaNet:** missing `q *= 1/√head_dim` before the recurrence produces fluent-looking
  word salad (not a crash).
- **A Qwen3.5-family GGUF writes `tokenizer.ggml.pre = qwen35`, which must select the Qwen3.5 split regex (`GgufTokenizer.Qwen35PreTokenRegex`) and NFC.
  Unmapped it fell to the GPT-2 default split, and a paragraph break after a full stop became two newline tokens (ids 198, 198) where the
  reference has one (271), a quiet difference in every prompt with a blank line. Found by encoding the same chat message through the GGUF's own
  template and tokenizer and comparing ids with the Hugging Face tokenizer (`SenseNovaLoopRealTokenizerTests`, `GgufTokenizerCorpusTests`).
  The SenseNova-Loop-9B release's own `tokenizer.json` has the Qwen2 split (no combining marks), the Qwen3.5 base and llama.cpp's `qwen35` have
  the mark-aware one; the engine follows the GGUF's name, so only text with combining marks (Hindi, Thai) differs from that release file.
- **Some llama.cpp Qwen3.5 GGUFs store the Gated DeltaNet value heads TILED when there are more value than key heads.** In the
  SenseNova fork at 24ea7bb (conversion/qwen.py `_LinearAttentionVReorderBase`) that covers qkv V rows, z, a, b, `A_log`, `dt_bias`,
  conv V channels and the `out_proj` columns. This engine and transformers use GROUPED order (value head `h` reads key head `h / repeat`).
  The layout depends on the converter version, not on the architecture name, and the version history of upstream llama.cpp was not
  checked. Only the SenseNova-Loop path un-tiles at load (`Qwen35Model.PrepareSenseNovaWeights`). A plain `qwen35` GGUF with unequal
  head counts (9B-class, Clef) is not converted and is suspected wrong until checked against the HF route; detecting the layout will need
  a signal in the file, since the architecture alone does not decide it.
- **nn.Linear GGUF weights need a shape relabel to `[out,in]`, NOT a data transpose** (bytes already
  row-major); only raw params like `mm.input_projection` need an actual transpose. Recurs across every VLM.
- **A GGUF codec that agrees with its GPU kernel can still be wrong** — a kernel written to mirror the host
  decode shares its mistake, and block-vs-block tests pass on both. Settle a format against real weights:
  `GgufRealFileCorrelationTests` dequantizes every tensor of a lower-bit file and correlates it with the Q8_0
  copy of the same model. Near 0.2 is a layout bug (a permuted scale read, a wrong sign table); 0.95–0.99 is
  the quantization's own loss. A model that loads and generates fluent garbage in one quant only is this.
- **A load-time quant cache that converts from spinning disks at a few MB/s is likely faulting its source page by page** (cause read from
  the code; the new reader's conversions on the box ran about 24 to 30 times faster, but the two causes were not separated, see the
  [Duo page](../Research/DUO_V1_WEIGHTS.md#quant-cache-converter-read-order-pr-1634-2026-12-04)). `ShardedSafeTensorSet` advised every mapped shard `MADV_RANDOM` (opt-in since, next entry)
  (`ShardSetOptions.AdviseRandom`, Linux only), which turns off readahead, so a CPU conversion that touches a whole tensor through the mapping
  reads it one page per fault. On the GPU box's RAID0 of two disks the Qwen3-VL-32B Q6_K conversion read 4.8 MB/s against 288 MB/s for
  `dd bs=16M`; NVMe serves the same faults fast, so PCs never showed it. `HfQuantWeightCache` now registers and converts weights in shard
  file order: one reader copies each weight and its scale companions into owned memory with 16 MiB positional reads
  (`HfQuantCheckpoint.ReadSource`, `ShardedSafeTensorSet.ReadCopy`), at most `ProduceAhead` weights ahead of the write, and the cache is
  written front to back in that order. Other code that touches a whole mapped tensor on the CPU needs the same treatment. `MappedUploadStaging` reads a registered mapped tensor by `pread` before its upload; whether every device upload
  goes through it was not checked.
- **CPU code that walks a whole mapped safetensors tensor at a few MB/s on spinning disks is likely faulting it page by page** (the cause is
  read from the code; one Linux run has isolated the advice, for LongCat's INT8 widening: see the measurement below the table). A shard mapped with `ShardSetOptions.AdviseRandom` gets `MADV_RANDOM` (Linux
  only), which turns off readahead. The GPU box's RAID0 of two disks served the old Qwen3-VL-32B Q6_K cache conversion (name order, four
  conversions at once, all through the mapping) at 4.8 MB/s against 288 MB/s for `dd bs=16M`. NVMe serves the same faults fast, so PCs never
  show it. `AdviseRandom` is now opt-in, for checkpoints too large to page in whose mapped tensors are touched sparsely. Code that converts a
  whole weight reads it into owned memory with 16 MiB positional reads instead of touching the mapping, each weight front to back:
  `HfQuantCheckpoint.ReadSource` (`ShardedSafeTensorSet.ReadCopy`) for the quant cache and the MiniMax-M3 loader, which also take the weights in file order, and
  `ShardedSafeTensorSet.ReadOwnedCopy` for every `QuantizedWeightPolicy` widening of a weight borrowed from a mapped safetensors file (a
  shard set or `SafeTensorsLoader`; LongCat's INT8 release on a CPU shard among them), which takes them in dictionary order. Per caller:

  | Caller | What touches the mapping | `AdviseRandom` |
  |---|---|---|
  | `HfQuantCheckpoint.cs:69`, `:92`: Qwen3-VL `Qwen3VlTextDecoder.cs:154`, MOSS-VL `MossVlTextDecoder.cs:135`, Haru `HaruPipeline.cs:66`, Drama 3 `FishAudioDrama3Model.cs:84` | quant cache converts through `ReadSource`; weights kept as stored stay views (Drama 3's expert offload reads a whole expert per miss); uses of the other views not traced | off |
  | `MossVlVisionTower.cs:87`, `CheckpointRepacker/Program.cs:919` | every tower weight borrowed or decoded; whole-file NF4 conversion | off |
  | `MiniMaxM3HfLoader.cs:41` | every text weight produced; converted ones through `ReadSource` in file order, stored-as-is ones stay views | off |
  | `LongCatCheckpoint.cs:89` | every tensor mapped; F32 to BF16 hold, FP8 FFN conversion, INT8 widening (`QuantizedWeightPolicy.cs:121`) | off |
  | `LongCatWeightFit.cs:37`, `KimiVisionInput.cs:81`, `ErgoLayerBytes.cs:21` | headers only | off |
  | `DeepSeekV41Checkpoint.cs:81` | routed experts mapped and touched sparsely, 475 GiB (the reason the advice was added) | on |
  | `KimiK31CheckpointWeights.cs:21` | packed routed experts stay views; dense weights widened once at load | on |
  | `BlockFp8CheckpointWeights.cs:31` (ERNIE-5.5, Sage S2.1 Flash, Maxwell) | FP8 weights stay views; Maxwell streams experts per forward; ERNIE and Sage not traced | on |
  | `ErgoHfLoader.cs:70`, `:109` | MXFP4 experts stay views of a 1.1T mapping; shared projections transposed once at load | on |
  | `Hy4FlashCheckpoint.cs:40`, `:41` | only the embedding and Engram tables are mapped, read by row; the rest is pread | on |

  **Measured once (JOB R, 2026-12-04, the GPU box: i7-6900K, RAID0 of two spinning disks; engine main `e77f456dc`).** `LongCatInt8WideningLoadTimeTests`, LongCat's INT8 CPU widening of `base_model_int8` (15.88 GB: 633 MiB of other weights and 15,113 MiB of INT8), page cache cold before each run, `MemoryMax 52G`. One run per arm is recorded, no repeat:

  | Arm | Time | Rate | Max RSS | `md0` read rate |
  |---|---|---|---|---|
  | A1, mapped with `MADV_RANDOM` (the old behaviour) | 416.3 s | 38.1 MB/s | 15.8 GB | median 38 MB/s (peak 47) |
  | A2, the policy path of PR #1637 (owned 16 MiB reads) | 79.6 s, includes Open | 199.0 MB/s | 33.4 GB | median 204 MB/s |
  | A3, mapped, readahead (no advice) | 85.2 s | 185.9 MB/s | 16.0 GB | not given |

  A2 passes the rule fixed before the run (at least 100 MB/s). A1 and A3 read the same bytes through the mapping and differ in the advice alone: 4.9 times, so the advice by itself costs the time. The two fast arms reach 186 to 199 MB/s, below the 290 MB/s raw sequential rate; a cause such as the smaller reads of the widening was **not tested**. A2's max RSS is about twice the mapped arms' (cause not examined). **Not measured:** the other loader folders on the box (`maxwell-v1-flash`, `deepseek-v4.1-flash`). The Diffusion test project is VSTest, so run it as `dotnet test <csproj> -o <dir> --filter LongCatInt8WideningLoadTimeTests`.

  Load-time walks that still go through an advised mapping, and fault page by page on Linux: Kimi widening its dense weights to F32, Ergo transposing its shared projections, and `DeepSeekV41HostModelLoader.cs:152-160` (`Reader.Matrix` and `Reader.Vector` dequantize whole dense projections to F32). They need `ReadCopy` before they run from spinning disks. Whether every device
  upload of a borrowed weight reads by `pread` (`MappedUploadStaging`) was not checked.

---

## TTS / STT lessons

- **When a model degenerates but the forward looks faithful, check the checkpoint version/source FIRST**
  — don't deep-layer-diff until reference and engine load the *same* weights. Dia-1.6B looped garbage
  purely because the old `nari-labs/Dia-1.6B` was downloaded instead of `Dia-1.6B-0626` (identical 343
  keys/shapes, only values differ). Orpheus "silent output" traced to weights/sourcing (unsloth mirror),
  not engine code.
- **Dia-1.6B-0626 "heard you" on the 3-sentence fox prompt: CPU runs fail to stop for some seeds; the 3060 passes.**
  - **Evidence.** The weights are the official files: `pytorch_model.bin` sha256 `8a5106c0…` (the HF main hash) and DAC
    `weights.pth` sha256 `a88eed82…`. The RAID safetensors repacks are byte-identical per tensor (343 Dia, 301 DAC), so the
    checkpoint is not the cause. Prompt: `[S1] The quick brown fox … [S2] Then it naps … [S1] What a lovely …`.
    On CPU, seed 42 emits EOS at step 954 (~11 s), seed 0 emits no EOS within 1000 steps, and seed 7 falls into a
    698-dominated loop (~3.4 s) after the first sentence. On the 3060 (CUDA, full 1720-frame budget, current head), seed 42
    emits EOS at step 771 (8.95 s) and seed 0 at step 1030 (11.96 s). Whisper base (not the `medium.en` this entry's own rule
    requires, so re-check with `medium.en` before relying on "exact") transcribes all three sentences in both, though seed 0
    has a silent gap at ~8 s and its most common code is 530 (138 of 1030 steps). The
    transformers 5.19 `DiaForConditionalGeneration` port on CPU, with the same weights converted by the `DiaWeights.Adapt`
    layout rules, also fails to stop for seed 0 on this prompt and on the July text. Its seed-42 July-text run ends at
    step 773, against 877 for the CPU engine. The port uses torch's RNG, so its seed 0 is not the engine's seed-0 trajectory.
  - **Repro.** CPU: `HARTSYINFERENCE_MODEL_CACHE=<cache> hartsy --settings-file <empty> --set diagnostics.diaDebugTokens=<file>
    speak "<text>" -m dia:1.6b -b cpu --seed N`. GPU: the same with `CUDA_VISIBLE_DEVICES=1` and `-b cuda:0` (the 3060).
    Read the dump's first EOS index and its distinct codes per second.
  - **Swarm.** AudioLab passes `-1` when no seed is set, and SwarmUI's `LockSeeds` (per source; not checked in a live
    journal) replaces that with a random seed. The 2026-10-16 09:08 Swarm output was much quieter (peak 0.15) than the
    3060 output (peak 0.99), so that run may not have come from this path. Its engine build and device are not verified here.
  - **Follow-ups.** Find why CPU and GPU diverge on seed 0 (a numerical difference or a CPU-only bug). Wire `StopGate` so a
    non-terminating loop fails fast. Re-run the Swarm `dia` case after the seed pin and a deploy, and record its engine
    version and device next to this run.
- **Always verify TTS with whisper `medium.en`, never `base.en`** — `base.en` was actively misleading in
  multiple cases.
- **English-only Whisper (`openai/whisper-*.en`, `distil-whisper/distil-*.en`): different special-token layout.**
  Symptom: empty transcript and a decode that runs to the max-length limit (~11 s per utterance on a 3060,
  ~100 s on CPU). Their 51864-entry vocabulary puts every special one below the multilingual ids (EOT 50256,
  SOT 50257, `<|transcribe|>` 50358, `<|notimestamps|>` 50362, `<|0.00|>` 50363) and the prompt is SOT +
  `<|notimestamps|>` with no language or task token (`forced_decoder_ids = [[1, 50362]]`). With the multilingual
  constants the prompt became `<|en|>, <|zh|>, <|transcribe|>, <|notimestamps|>` and the loop waited for an EOT
  (50257) the model never emits. Never hardcode Whisper special ids: read them from the checkpoint's
  `added_tokens.json`/`vocab.json` (`WhisperTokenizer.EotId`/`SotId`/…, `IsMultilingual`), stop on *that* EOT, and
  keep `WhisperConfig.VocabSize` equal to the embedding's row count (the decoder now refuses a mismatch; before, it
  read the next tensor in the file as a phantom logit). The HF files also name no-speech `<|nocaptions|>`, not
  `<|nospeech|>`.
- **Kokoro sounds flat, robotic or oddly stressed but every word is there:** check what feeds the prosody branch
  and the phonemes before the vocoder. The F0/N predictor must read the length-regulated DurationEncoder output
  `d` (640 ch, style-concatenated), not the PLBERT features: both are `[T, 640]` once style is appended, so the
  wrong one runs silently and only pitch/energy go wrong. Diff `pred_dur`/F0/N against `KModel` with
  `tools/kokoro/prosody_reference.py`. Phonemes must be misaki's, not a CMUdict mapping: Kokoro was trained on
  misaki's unstressed function words, flap `T` and `ᵊ`; compare `EnglishG2P` against misaki itself.
- **A Kokoro voice speaks the wrong language or accent:** the voice's first letter picks its front-end
  (`KokoroFrontend`: a/b English, e/f/h/i/p espeak). Spanish, French, Hindi, Italian and Portuguese need
  espeak-ng 1.52 data. Kokoro installs it into the model cache on first use (`EspeakDataInstaller`), and
  `ESPEAK_DATA_DIR` overrides it. Older system data (Ubuntu's 1.51) reads some words differently from what the
  model was trained on. Check a sentence against misaki `EspeakG2P` with `KokoroEspeakParityTests`.
- **espeak output differs from espeak-ng only inside sentences:** espeak reads a clause, not single words. Rules
  look into the next word, entries depend on position (`$atend`), the previous word (`$noun`/`$verb`) or the
  following words (multi-word entries), and `$u+` words are stressed only at the end of a clause.
  `EspeakSentenceParityTests` covers this.
- **espeak voice must be the model's own:** `EspeakPhonemizer.FromCache("en")` is the British voice (`əʊ`,
  non-rhotic vowels), and the language argument of `PhonemizeToIpa` is ignored once the phonemizer is built. Build it
  with the voice the model was trained on (`en-us` for ZipVoice and Piper) and compare tokens through the pipeline's
  own phonemizer, not one a test builds.
- **piper_phonemize is clause-by-clause, not text-by-text:** each clause is phonemized alone and followed by its mark
  (`. ? !` bare, `, ; :` plus a space), clauses join with nothing, a period before a lowercase word is an
  abbreviation dot, an ellipsis ends a clause with no mark and a spaced dash becomes `;`. Flattening the
  punctuation-preserving output with regexes matches only plain prose; `EspeakClauseReader` follows the rules.
  Symbols are single code points after NFD, so splitting on grapheme clusters drops `n̩` and `ɑ̃`.
- **pydub silence rules (ZipVoice, upstream F5):** RMS is `audioop.rms` on 16-bit samples truncated to an integer
  (a chunk at 103.8 counts as quiet), positions are whole milliseconds with `len()` rounded half to even (a slice can
  cut up to 12 samples off the tail or pad zeros), and `AudioSegment.silent` is built at 11.025 kHz and resampled,
  which drops the last two frames (200 ms is 4,798 samples at 24 kHz). `PydubSilence` reproduces all of it.
- **F5-TTS:** ConvNeXt filler-tail masking; ×1000 timestep sinusoid scale; erf-GELU stem vs tanh-GELU FFN.
- **Fish-Speech:** the fast depth-LM must take the **PRE-norm** slow hidden (`norm_fastlayer_input=False`).
- **espeak `MatchRule` RULE_PRE OOB:** indexed past the per-word buffer start on words like "Americans" —
  guard the OOB read as a space boundary; fixes all espeak TTS.
- **CosyVoice 2 load recipe (outlier worth keeping):** the LM is **not** a single extended-vocab softmax
  (keeps Qwen text embed + separate `speech_embedding`/`llm_decoder`/`llm_embedding`); the frozen S3
  tokenizer + CAM++ must load from **chatterbox `s3gen.safetensors`** because CosyVoice's ONNX export fuses
  Conv+BN (CAM++ `head.bn*` vanish); the AR loop needs F32 (`HighPrecisionGemm`); the flow decoder must
  trim the prompt-mel region or it replays the reference clip.
- **`AudioRuntime._genLock` is a global single-slot semaphore** — one slow request makes every queued
  request look "hung." Dia's real "hang" was 1152 unbatched `cublasGemmEx` launches/decode-step (16 heads
  × 2 CFG × 18 layers × 2), each a GEMV-as-GEMM at Sq=1; fixed via `cublasGemmStridedBatchedEx` (~32× fewer
  launches): 350–800s → 44–66s.
- **A recurrent layer that launches one backend op per timestep is a sync per timestep, not a GPU layer.**
  Kokoro's `BiLstm` ran `LstmCell.Step` (two `Linear` + `Add`, then a host gate loop reading `gates.DataPointer`)
  for every frame of every direction: 1552 device→host drains per 15-word sentence, 1145 ms on the 3060 for 5.6 s
  of audio, and `nvidia-smi` near idle. The shape (hidden 256, a 1 MB `W_hh` against a 1 KB state) is wrong for
  per-step launches in either direction; the fix is one GEMM for all timesteps' input projections (both directions'
  `W_ih` stacked), one readback, and the recurrence itself on the host with a SIMD dot per gate row — 9 syncs per
  synthesis, 165–191 ms across runs. StyleTTS 2 shares the layer; `UnidirectionalLstm`/`Gru` (EnCodec, Chatterbox,
  OpenVoice, RVC) still step per frame. Watch for: `Linear` call counts in the thousands with `avg_ms` ≈ 0.05 in a
  `diagnostics.profile` dump. Write the host dot with `Fma.MultiplyAdd`, not `Vector.FusedMultiplyAdd`: the latter
  does not exist on net8.0 (the target the SwarmUI extension loads), and the test lane only builds net10.0.
- **Host DSP that "runs in milliseconds" was 650 ms of a 1.1 s synthesis.** `Fft.DirectDft` (the n < 64 path)
  computed `Math.Cos/Sin` inline for every `k·t` — 2·n² transcendentals per frame — and an iSTFT vocoder at
  n_fft = 20 runs ~27 k frames per sentence each way. A cached per-size `[n, n]` twiddle table holding exactly the
  inline values (so the transform stays bit-identical, `DirectDftTests`) is the whole fix; the per-frame transforms
  and the NSF harmonic source then fan out over fixed frame blocks (the source records each block's starting phases
  in a sequential additions-only pass and jumps the xorshift noise state with `DeterministicRng.Advance`, so it stays
  bit-identical). A `diagnostics.profile` stage timer (`Audio/Diagnostics/StageTimer`) is what exposed it: the per-op table only
  labels backend ops, so host DSP between them is invisible there. Waveform correlation is the wrong parity metric
  for an NSF vocoder — a sub-cent F0 change drifts the harmonic phase and sinks it while the log-spectrum and the
  transcript are unchanged; compare log-magnitude STFTs.
- **Host fan-out in an audio kernel goes through `CpuParallel`, never raw TPL, and its partition must not depend on the
  core count.** A bare `Parallel.For` ignores `numerics.cpuThreads` (which the voice host lowers to keep cores for its
  RTP and audio threads), ignores `CpuParallel.EnterInline()` (which a real-time audio thread enters) and floods the
  shared thread pool that async continuations run on. Size blocks by per-frame cost (`FramePartition`), rent scratch
  from `ArrayPool`, and pin "same bytes under the default fan-out, a cap of 1 and inline" in a test.
- **A mel front end that rounds `n_fft` up to a power of two computes a different spectrogram, and clean-speech
  transcripts will not show it.** Zero-padding a 400-sample window into a 512-point FFT gives 257 bins at 31.25 Hz
  instead of 201 at 40 Hz; dropping `center=True` gives Whisper 2997 frames and 1499 encoder positions instead of
  3000 and 1500. Whisper still transcribed JFK 11/11 that way. Transform at the reference's own size
  (`MelSpectrogramExtractor.Config.ExactFftSize`; `FftPlan` runs 2·3·5-smooth sizes allocation-free) and check the
  frame count against `torch.stft` before comparing values.
- **A zero-shot clone that misreads short text: split the reference conditioning from the LM before touching
  sampling.** Teacher-force the AR LM once on upstream's dumped conditioning and once on the engine-derived one.
  Chatterbox matched to 1e-4 on the first and was off by 15 on the second; all of it came from the reference front
  ends (S3 tokenizer and flow mels at rounded FFT sizes, the voice encoder's missing silence trim and partial step).
  Upstream's own two resamplers flip about a sixth of a clip's S3 tokens against each other, so compare tokens on
  upstream's 16 kHz samples; from the engine's resample, exact T3 prompt tokens are not expected.
- **A flow-matching model that is right on long text and loud or odd on short text: check the solver's time grid.**
  CosyVoice 2 and Chatterbox configure `t_scheduler: 'cosine'`; a uniform Euler grid over the same 10 steps moved an
  8-token mel by 2.5 and pushed the waveform into the 0.99 clamp, while long utterances still transcribed. Compare the
  flow against the reference from the reference's own dumped noise (`x0Override`), not across different noise draws.
- **A default-precision A/B can sit below its floor on TF32 rounding alone — run a full-F32 arm before calling it a
  regression.** StyleTTS 2's prosody predictor is recurrent, so moving one GEMV from TF32 to exact F32 moved a
  15-word clone to log-spectral correlation 0.976 against the old build (identical length and transcripts); the old
  build against its own full-F32 output scores 0.973 and flips a duration on 30 words. With every TF32 path off on both
  arms (`numerics.highPrecisionGemm=true`, `numerics.noTf32=true`, `numerics.audioConvCudnn=false`) the two builds
  were waveform-identical (correlation 1.000000). Measure the model's own TF32-vs-F32 band first; a floor inside it
  cannot tell a regression from rounding.
- **Every new sentence length paid about 39 cuDNN heuristic queries, 60-80 ms on the 3060, so new text ran slower than a
  repeat.** cuDNN plans are shape-exact with the time extent included, and building one is ~97 % heuristic query (~2 ms;
  finalize ~0.01 ms; no runtime-compiled engines). A per-shape plan cache only helps repeats, and a call rarely repeats
  a sentence. Since alpha.232 a 1D conv takes its engine configuration (engine and knobs) from its conv family's
  power-of-two length bucket, chosen by the heuristic run at the bucket's own length, and a new length only finalizes a
  plan from it; `numerics.audioConvLengthBuckets=false` is the kill switch back to the per-length heuristic. The choice
  depends on the length alone, so the audio does not depend on which lengths came first; a configuration that does not
  finalize for a length falls back to that length's own heuristic. Measure before guessing: per-phase plan counters
  (`CudaBackend.CudnnConvPlanStats`) found it, while GPU clocks (P2 throughout), the per-job pool trim and cuBLASLt
  planning (0.3 ms) were ruled out by samples and counters.
- **A growing attention prefix paid a new cuDNN SDPA plan per length, about 40 ms on the first step of every FastFrames
  frame (3060 and 4090).** The opposite split from the conv case above: the heuristic query is about 1 ms and the
  finalize, a runtime compile of the fused kernel, is the 40 ms, so reusing the engine choice saves nothing. On cuDNN 9.21
  SM 8.6 no SDPA engine takes `IS_DYNAMIC_SHAPE_ENABLED`, and one plan at the longest prefix with a key bias would compute
  every padded key (more than the builds cost). The frame cache now names the next frame's prefix length
  (`KvPrefix.NextTokens`) and the layer asks `IBackend.PrepareAttention` for it once; CUDA finalizes that plan on a
  worker thread with a second cuDNN handle, and the next frame executes it on the compute handle. Same graph, heuristic
  and engine config, so the same bytes. Measure with `HartsyInference.GpuBenchmarks prefix-attention` (`--ahead 150`
  against no flag: first-call minus steady, per length).
- **A FastFrames clip with the frame cache offloaded to host memory got slower every frame, then fell off a cliff (L on
  the 4090: frames 16-21 at 52-115 s against 17-33 s, GPU busy 28% falling to 6%).** Each block's read staged every
  earlier slot from host memory: a fresh zeroed host copy of each slot, a pageable upload, a device concat, and a
  synchronizing copy back of each written slot, so the host's allocation churn and the bytes grew with the frame index
  and the GPU waited on the host. With the cache forced to host (`vram.frameCacheOffload=true`) on the 3060 (S, 49
  frames) the staging took 52 s of 64 s of step time, the process faulted in about 2 GB/s of fresh pages, and two frames
  took 18-21 s when free RAM fell to about 5 GB. The offloaded cache now keeps the rows in host memory in the cache's
  storage dtype, uploads only the rows a device buffer lacks into one of two staged buffers the attention reads in place,
  copies just the written slot back, and uploads the next block's rows on the upload stream while the current block
  computes (`IHostRowTransfer`). The second half of L's slowdown is host RAM: a streamed block is read from the DiT file
  through the page cache every forward (`MmapHandle.ReadAt`, 14 GB per forward for 21 streamed blocks), and the frame
  cache is anonymous memory that never pages out (swap full), so as it grows the page cache drops below the streamed set
  and a cyclic scan just above the cache's size hits almost nothing. Allocating and page-locking the whole 25.6 GB cache
  at the first frame made that happen from frame 2 (4090, 2026-12-03: 112 s per frame, SM 5%, 361 GB read from disk,
  the step's unprofiled time 97% of it). `FastFramesPipeline.PlanOffloadHost` now counts the streamed blocks: when the
  cache, the streamed blocks and a 6 GiB reserve fit what is available, the streamed blocks are kept as host copies
  (read from the file once) and the cache page-locks the rest; otherwise the cache leaves the streamed set its page
  cache and a warning says the blocks will be re-read. With both changes the L 81-frame clip ran in 419 s on the 4090
  (engine `0019bb086`, 2026-12-03; the earlier measurement was 928 s), with 30.5 GB read from disk in all, nearly all of
  it in the first forward. Measure with `diagnostics.stageProfile=true`: `cache upload`
  and `block stream` are now their own buckets, beside `nvidia-smi dmon -s pucvmet`, `vmstat 1` (`bi`) and a host-memory
  sampler.
- **A 2-5 s idle gap made host-bound synthesis 20-35 ms slower while the GPU stayed in P2 at full clock.** Kokoro's
  plan heuristics, NSF DSP and kernel launches run on the host, and the `schedutil` governor plus C6 had clocked the
  cores down during the gap (the CPU-only heuristic time rose from 61 to 73 ms per sentence with it). Sample host
  frequency next to `nvidia-smi` before blaming GPU clocks; the fix is an operator setting (governor, root), not code.
- **Audio models reloading on every STT↔TTS switch** (fixed alpha.218): the memory-pressure sweep compared the
  prefixed job key (`tts:…`) against the caches' bare keys, so once free host RAM dropped under
  `vram.audioEvictBelowGb` (default 14 GB) it evicted the model it was about to run. Symptom: an
  `[Audio] Switching to '…' (…) — unloaded …` line before every request, each followed by a full load. Jobs now
  carry an `AudioJob` (cache + bare key); `AudioRunnerCache.Pin` keeps a runner through pressure, and only engine
  release/backend switch still unloads pinned runners.
- **An audio model fails to load, or runs many times slower, only after other audio models ran on the card.** A
  runner that calls `PreloadWeights` throws `OutOfVramException`; a runner that relies on auto-promotion throws
  nothing and streams every weight whose promotion would leave less than `vram.autopromoteHeadroomMb` free, so its
  only symptom is the time. The switch to a model that is not loaded yet sizes it and logs
  `[Audio] Switching to '…' (needs ~N GB, …) — unloaded …` when it evicts; an out-of-VRAM run logs
  `… ran out of VRAM … retrying once`. A slow run with neither line before it means the check judged it fit: compare
  free VRAM before the run with the model's resident size, and look at `vram.audioEvictFreeVramFloorMb`.
- **A runner lease throws `ObjectDisposedException` after `FreeMemory`:** by design. Synthesizer and transcriber
  leases hold such a pin, and every engine release (`Dispose`, `FreeMemory`, `SetBackend`, `SetPlacement`) revokes
  them after waiting for the call in flight. A host that frees memory reopens its leases. An open that never
  returns means the caller awaited it while holding `DeviceGate` (opening takes the gate itself); open without the
  gate, then hold it around each call.

---

## Video-specific bugs

- **An OOM names the component that asked for memory, not the one that took it.** A component's own
  `… : N tensors` line against the safetensors header is the check — a fold that widens a packed weight
  halves the count. Info level, via `diagnostics.logLevel`.
- **LTX-2 `rope_type = "split"` vs interleaved:** the 22B config declares `split` (rotates two halves
  within each head, compact `dim/2` front-padded freqs) but only interleaved was implemented → persistent
  32-px lattice identical at 8 and 30 steps (colors survive because text cross-attn carries no RoPE). Key
  diagnostic: **a grid identical across step counts rules out under-denoising** and points at RoPE/VAE.
- **Caption projection rank-3 bug:** read the batch dim (`Shape[0]=1`) as token count, collapsing the
  caption to one token + GPU OOB write. Derive length from `ElementCount / lastDim`. Also truncate T5
  padding (unmasked ~120 PAD tokens dilute the caption).
- See CausalConv3d OOB and Concat-graph bloat under [CUDA kernel pitfalls](#cuda--ptx-kernel-pitfalls--toolchain)
  and [GPU residency](#gpu-residency--throughput-cuda) — both first surfaced on video VAEs.
- **LTX-2.5 diffusion-VAE symlink footgun:** `numerics.ltx2DiffusionVae` alone is not enough — the model
  folder carries the conv VAE, and `IsDiffusionVideoVae` is one boolean over the *merged* key set, so if both
  VAEs are present it silently falls through to (or corrupts) the conv decoder. You must **swap** the symlink,
  never add a second one; confirm via the `numerics.ltx2DiffusionVae set — … (310 tensors)` log line.
- **Deployed SwarmUI extension can refuse a model with a stale error message compiled into it**, while the
  engine itself is already correct — `deploy_extension.sh` only redeploys engine DLLs/PTX, not the extension
  assembly. If the extension's own source checkout doesn't contain the refusal string you're seeing, its
  deployed binary contains code no source tree has; reconstruct deliberately (verify the working path still
  works after), don't patch blind.
- **`public new` where you meant `override` silently keeps the base implementation.** It compiles, reads almost
  exactly like an override, and breaks virtual dispatch: a base method calling `FreeAllCached()` runs its OWN body,
  not the subclass's, so the subclass's version sits there looking correct and never runs. Cost a native
  `vkDestroyBuffer: Invalid device` crash at process teardown — three layers from the declaration — while moving
  Vulkan onto the shared residency cache. Same family as the `((IBackend)this).X()` entry below: an idiom that looks
  right, fails far from where it is written, and cannot be spotted by reading the subclass alone. A member the base
  calls on itself must be `virtual`/`override`; `new` is only ever right for a member nothing dispatches through.
- **Teardown is where a device-memory refactor breaks, not the hot path.** Three separate bugs in one migration, all
  invisible to a single generation and all fatal across a suite that constructs and destroys a backend per test:
  a deferred free at teardown is never serviced (there is no later flush, and the buffer's finalizer then destroys it
  against a dead device); `new` instead of `override` (above); and an ORPHANED buffer — an in-place op re-caches its
  tensor with a new buffer, overwriting the dictionary entry, and `ClearGpuBinding` only nulls the callbacks rather
  than releasing anything, so the previous buffer is owned by nothing. Iterating the caches at teardown therefore
  misses it; the owned-buffer SET has to be swept too. The tell for all three is a crash count that moves between
  runs (26, then 35, then 18 tests) — that is a finalizer racing, not a dispatch bug.
- **`((IBackend)this).X()` as a "call the managed default" idiom is infinite recursion, not a fallback** — the
  class method implicitly implements the interface member, so interface dispatch re-enters the override. Fix is
  a static `*Reference` method the override can call directly, not an interface cast. **Five instances so far**:
  a CUDA pixel-shuffle fallback and `VulkanBackend.AffineBroadcastLastDim`'s dtype-mismatch branch (2026-08), then
  `VulkanBackend`'s `WanRmsNormChannel`, `GatedResidualLastDim` and `RopeApplyDecodeStep` (2026-09-18). The
  recurrence rate is the point: the idiom reads as correct, and the failure is a process-killing stack overflow
  rather than a catchable exception, so nothing short of grepping for it finds the next one. `src/` is clean as of
  2026-09-18 — the only remaining matches are these warnings.
  - A default whose body is EMPTY needs a different answer than a static reference. `RopeApplyDecodeStep`'s
    default is `{ }` — the contract for a backend that cannot decode on-device at all — so "falling back" would
    have silently skipped the rotary embedding and returned a plausible wrong token. It throws instead, matching
    `EmbedGatherDecodeStep`/`ArgMaxInto`/`ApplyRepetitionPenaltyStep`.
  - Give the extracted `*Reference` an explicit dtype guard. `WanRmsNormChannelReference` reads every operand as
    `float*`; without the guard an F16 tensor is reinterpreted bit-for-bit into plausible garbage, trading a loud
    crash for a quiet wrong answer.

- **MovieRoll (and any video VAE decoded whole): a decode that spills or refuses.** The whole-clip decode holds the VAE's F32 weights (5 GB) and
  several copies of the last level's activations (`128 x frames x H x W` F32: 1.1 GB each at 17 frames and 480x272, 17 GB at 81 frames and 864x480).
  On a 12 GB card the driver gives the process about 8 GiB, the rest spills to system memory (the engine's "past the video memory it is given" warning) and
  the pipeline decode ran 55 s instead of 16 s (chunks of one); past 2^31 elements it refused the clip. Decode in latent-frame chunks (`HunyuanVideo15Vae.Decode(backend, latent,
  chunkFrames)`, the reference's T-cache scheme: causal-conv tails, attention history, first-frame upsample flag) and size the chunk from an activation budget
  (256 MiB for MovieRoll). Measured on the 3060: whole 42.5 s at 7,990 MiB, chunks of two 16.6 s at 8,929 MiB, chunks of one 13.9 s at 7,123 MiB.
- **An out-of-memory error right after a denoise step is not always the decode.** Match the refused size against the run's tensors first. Duo's 1.2 causal
  release at 640x832 (one block, RTX 4090, `cd1651d31`) asked for 71.1 MiB after its second step: one 2600-row key slice of 56 heads by 128, so the history
  commit, not the VAE decode. That commit held every transformer block's full keys and values and then sliced them all, beside about 10 GB of codec weights
  placed before the denoise (derived from the code and the log; after the fix 640x832, 640x1024 and 640x1280 completed on the 4090, JOB B1e). Slice each block as it finishes, place codecs only around their decodes, and plan
  both peaks before the load (`DuoMemoryPlan`).
- **A slow Duo conversation on a host that is full: what separated the cgroup cap from global reclaim (one run, the INT8 release's J6 under a 56 GiB cap on the GPU box).**
  The counters read were `memory.max` against the user slice, `pgsteal_direct` (0) against `pgsteal_kswapd` (118 million): no direct reclaim, so the cap was not the
  limiter. Then `MemFree` and `Cached` (0.4 GiB and 40.8 GB: the host itself was full), the resident share of each DiT shard (8.0 to 8.3 GiB of
  20.0 GiB, the latest-read shards whole and the others at 2 to 4 percent), and the disk's read rate against the refault rate (220 to 270 MB/s against
  56,000 to 66,000 pages/s: every page read from disk refaulted). The Intent's GGUF cache stayed mapped and fully resident after its upload (16.7 GB; the process's
  `RssFile` 19.8 GiB). A fix that gives those pages back is merged (PR #1647, 2026-12-07); at window 34 it ran 11:36 on against 18:42 off (G1w34, 2026-12-09). This reading is of that one run; the
  other slow runs (S1, J3, 416 to 537 s per chunk, cold DiT) were not diagnosed this way, and JOB B1c's 40G against 54G question stays open
  ([run](../Research/DUO_V1_WEIGHTS.md#conversations-on-released-weights-gpu-box-report-of-2026-12-05)).
- **A reference that draws its noise from one generator is not matched by reseeding per draw.** MovieRoll's rolling loop draws a chunk's noise and the context
  noise from one `torch.Generator`; seeding each draw with `seed + i` reproduces only the first. Keep the stream (`TorchCompatibleNoise.Stream`) and replay the
  reference's draws in call order when comparing.
- **A rolling distilled sampler cannot be compared at its final latents.** A small velocity difference (1e-4 with F32 weights, 3e-2 with F16) grows about six
  times per step because the later steps have larger `dt` and the network is sensitive to its input: MovieRoll's rollout on the same noise and text features ends
  0.125 (F32 weights) and 0.56 (F16 weights) from upstream's, and upstream's own bf16 differs from its F32 by 0.36 and 0.16 on its first two forwards. Compare each forward on
  the reference's own window (teacher forced), compare the Euler algebra, and report the rollout.
- **A video clip plans every DiT block resident, then runs out of memory in the first KV-cache write.** A flat headroom does not cover a cache that grows with the clip: MovieRoll's F32 cache is 13.5 GiB at 864x480 and 81 frames (26.5 MB per latent frame per block), beside a 15.2 GiB DiT, and the plan line printed "prefix 54 of 54".
  Read the plan line (`[VRAM] .../denoise plan: ... headroom ... prefix N of M`) against the clip's cache and activation estimate; size the headroom from the clip and let blocks stream (PR #1546; `vram.movieRollKv` forces the cache's type).
- **An SDPA stand-in for FlashAttention that runs out of memory at a few thousand tokens.** Torch's fused SDPA kernels need four-dimensional inputs; a 3-D `[H, L, D]` call takes the math kernel and builds the full `[H, Lq, Lk]` score matrix (3.6 GiB for an 11,000-token window in bf16).
  Call it on `[1, H, L, D]` and take the queries in chunks (`fa_shim/flash_attn_interface.py`).
- **A slow MovieRoll load is the disk.** The engine reads the DiT's 33 GB (F32 file), Qwen's 9.4 GB and the VAE's 5 GB at every process start: 453 s at 105 MB/s from an
  HDD. No engine setting shortens it; keep the models on an SSD and give the host RAM for the page cache. A load reading the whole DiT again at every forward
  (`numerics.movieRollStreamBlocks` on) is slower still on an HDD.
- **Upstream MovieRoll needs FlashAttention-3 (Hopper) at import.** Reference runs on other cards replace it with torch SDPA (`tests/python-reference/movieroll_reference/fa_shim`)
  and `safetensors.safe_open` maps a 33 GB file copy-on-write, which Windows charges to the commit limit ("the paging file is too small"): read tensors with
  positional reads instead.

---

## 3D / mesh bugs

- **TRELLIS `SparseDownsample`** = `scatter_reduce(reduce='mean', include_self=True)` → divides by
  **count+1** (zero self is in the mean), not count. A first-principles numpy port made the same mistake so
  it passed — only the real model exposed it.
- **TripoSR:** DINO pos-embed `+0.1`; a CUDA activation-cache reshape-identity bug; the triplane density
  decode host-loop (see GPU residency).
- **Hunyuan3D:** `Concat` per-slice memcpy graph bloat (see GPU residency); timestep `max_period=1000`.

---

## Vision / detection porting traps

- **Don't trust the class name — grep `class XYZ(` for the actual parent.** YOLO11 `C3k` inherits `C3`
  (3 convs, parallel cv1/cv2 both taking input), not `C2f` (expand→split→chain→concat). Wrong parent →
  wrong structure and weight keys.
- **Don't trust a default parameter because "every other call uses it."** Ultralytics `C2f`/`C3k` override
  Bottleneck `e=1.0`, but `C3k2(c3k=False)` uses default `e=0.5` (hidden compresses by half). The loader
  used actual tensor shapes so it didn't error at load — the mismatch surfaced as silent wrong output.
  Dump actual checkpoint tensor shapes per block type and verify against assumed channel widths first.
- **YOLO11 class branch uses depthwise-separable convs** (`DWConv 3×3 + Conv 1×1`) where YOLOv8 used plain
  convs — different key nesting, needs `Conv2dDepthwise` (weight `[C,1,kH,kW]`). Reusable for
  MobileNet/DINOv2 patch embed.
- **Verify what the transformer's `Forward` actually consumes — don't infer from the diffusers pipeline
  ctor signature.** Hunyuan Image 2.1 took a `ClipTextEncoder` param never used (no pooled conditioning);
  the model uses per-token T5-XXL + optional ByT5.

---

## Serving / production

- **`AccessViolationException`/corrupted-state exceptions from native code are uncatchable in .NET Core**
  — the process dies before any handler (incl. exception middleware) runs. Requires external process
  supervision (`Restart=always`), not a code fix. Verified live: a CPU-backend MoE kernel bug killed the
  whole process.
- **Scheduler integration lesson (not current API wiring):** an exception escaping `DynamicBatchScheduler`'s decode round previously
  killed the model's background loop silently — no crash, no log, every future request to that model hung
  forever. Wrap the round to fail only that round's sequences.
- **Readiness gap:** the current API /ready resolves Engine.BackendDescription; it does not inspect worker/model liveness. The retired ModelManager.UnhealthyChatModels/IsLoopAlive prescription (removed with the continuous-batching route) described a different serving path. When integrating background scheduling, expose actual health and fail queued/active requests on worker death. Keep /health cheap and use external process supervision.
- **`PagedKvCache.Gather` scratch realloc bug:** the size check was "changed at all" instead of "too
  small," reallocating a full GPU tensor every decode round for every sequence → grow-only, page-rounded
  fix.
- **CUDA-graph cold-capture bug:** the first-ever capture failed `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`
  due to weight auto-promotion during capture — hidden because every prior test warmed the backend with an
  eager call first.
- **MoE D2H-sync bug (open, high-sev):** olmoe/granite-moe do per-token host routing readback (2193–3225
  syncs/rep), invalidating the tok/s number and blocking graph decode. On-device MoE routing is the fix
  (tracked in ROADMAP).
