# Text, embeddings and vision-language models

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/LLM.md)

[MoE evidence](Parity/MoE.md) · [Qwen4](#qwen4-35b-a3b) · [Vision](#image-input) · [Tool calling](#tool-calling)

## CLI catalog-path verification (2026-07-22)

The real CLI pass verified coherent/correct outputs for qwen3 (including thinking/no-thinking), llama3,
mistral, gemma, phi, granite3, olmoe, granite-moe, gpt2, starcoder2, mamba, qwen25-vl, llava15, and smolvlm2.
Stablelm2 and gemma4 passed factual prompts; stablelm2 arithmetic quality and gemma4 short-run timing
were not conclusive engine diagnostics. These are recorded runs, not a fresh fleet verification.

Partial paths: qwen35 used ChatML fallback (real-template tool filter gap); RWKV-6-World was not
instruction-tuned for that prompt format; llama32-vision had variant-specific limitations; command-r
was host-OOM-killed (observed peak about 3.1× file size, above the loader's 2.5× estimate).

| Path | Evidence and remaining gap |
|---|---|
| GLM-4 Q4_K | Partial interleaved RoPE fixed; coherent prose recovered. Precise retrieval still failed on the same unsloth GLM-4-9B-0414-Q4_K_M GGUF that llama.cpp answered correctly. CPU F32 synthetic logits matched HF to maxAbs 1.3e-6 across 16 positions. This narrows the lead to quantized/shape-dependent behavior; it does not prove the exact kernel cause. |
| Gemma-3 vision | Vision tower cosine approximately 1.0. Removing erroneous sqrt(hidden) scaling of image embeddings changed output but did not resolve real-photo hallucinations. Mixed causal/bidirectional image-block attention remains a lead requiring verification. |
| DeepSeek-V2-Lite | Real checkpoint loaded but produced incoherent output; MLA cause unconfirmed. |
| GPT-OSS | MXFP4 type-39 codec gap fixed and byte-layout tested; this pass did not verify full-model generation. |
| Gemma-4 MoE | Fused gate/up expert splitting fixed. Per-expert down-projection scales were an unresolved numerics gap in this build. |

## Text runs

The table records examples, including architecture names used by related checkpoints.
Only the named configurations ran. Check the catalog for current verification state.

| Family | Verified | Notes |
|---|---|---|
| **Llama 1/2/3.x** | Llama-3.2-1B Q8 | Interleaved (NORM) RoPE; Llama3 `rope_freqs` divisor fix. |
| **Mistral / TinyLlama / SmolLM / Yi** | Mistral-7B-v0.3, SmolLM2-1.7B, TinyLlama-1.1B, Yi-1.5-6B | All run via the llama-family path unchanged. |
| **Qwen2 / Qwen2.5** | 0.5B Q4_K_M + Q8 | — |
| **Qwen3** | 0.6B (incl. `<think>`) | — |
| **Gemma 2 / Gemma 3** (text) | Gemma-3-1B, Gemma-2-2B Q4_K_M | GeGLU + √d embed scale + sandwich norm + dual-RoPE; attn + final logit soft-cap. SPM-from-GGUF tokenizer. |
| **Phi-3 / Phi-3.5-mini / Phi-4-mini** | all three | Fused QKV split, LongRope, partial rotary, non-pow2 head-dim fix, gpt-4o tokenizer. |
| **StableLM-2** | 1.6B | Partial rotary + QKV bias. |
| **Granite-3** | 3.1-2B | Embedding/attention/residual/logit scalar multipliers. |
| **Cohere Command-R** (cohere2) | Command-R7B | LayerNorm + parallel residual + interleaved RoPE + NoPE global layers + logit-scale. |
| **OLMoE** | 1B-7B-0924 | MoE wired from GGUF; whole-vector Q/K norm. |
| **Granite-MoE** | granite-3.0-1b-a400m | Scalars + MoE combined. |
| **Gemma-4** (E2B/E4B mobile) | Gemma-4-E2B-it Q4_K_M | Ported cold from llama.cpp's `src/models/gemma4.cpp` (no local reference model existed) — per-layer embeddings (PLE, Gemma-3n-lineage), per-layer head dim (global 512 vs local/SWA 256 on E2B — the Q/K/V/O weight shapes themselves differ, not just …  |
| **LFM3-1.7B** (LiquidAI, `lfm3`) | CPU only (2026-10-31) | Gated short conv (kernel 7) + full and sliding (256) GQA attention, per-head sigmoid output gate, QK RMSNorm, zero-tail partial RoPE per layer type, sandwich norms. Hugging Face directory via `Lfm3Model`; logits and greedy decode match transformers ([evidence](Parity/LLM.md)). Open: CUDA/Vulkan, quantized weights, packed documents, `hartsy text` catalog download (`CliDrivable` off). LFM Open License v1.0: commercial use only below USD 10M annual revenue. |
| **Spark-X2.6-4B** (XHToken, `spark2_5`) | CPU only (2026-11-01) | Dense GELU-gated decoder, fused QKV, head-wise sigmoid output gate, sliding (512) and full GQA attention with a partial RoPE per type, tied head. Hugging Face directory via `SparkModel`; logits and greedy decode match an F32 PyTorch script ([evidence](Parity/LLM.md)). Open: CUDA/Vulkan, quantized weights, `hartsy text` catalog download (`CliDrivable` off). Apache-2.0. |

Mistral 5 Nano and Ling also have [CPU text evidence](Parity/LLM.md).

## Mistral 5 Nano — local CPU text generation

The complete native checkpoint ran through Engine `TextService` from its indexed directory and a
verified consolidated safetensors file. The two layouts produced the same outputs and selected scores
across three short greedy prompts. Flash evidence covers trained components. See the
[Mistral 5 validation and CPU timings](../Research/MISTRAL5_ARCHITECTURE.md#complete-nano-cpu-generation).

## Ling-3.3-flash — CPU text reference

[Token IDs to logits](../Research/LING_33_FLASH_ARCHITECTURE.md#running-a-local-text-checkpoint) with streamed layers,
direct-gate KDA, compressed sparse MLA and grouped expert routing. Real-weight checks cover dense layer 0,
the layer-4 expert FFN, layer-7 attention and [one 72-layer BOS prediction](../Research/LING_33_FLASH_ARCHITECTURE.md#reproducing-the-bos-check)
using a routed subset. [Local engine chat](../Research/LING_33_FLASH_ARCHITECTURE.md#opting-in-through-the-engine)
requires an explicit host budget and the complete release. No full release generation, GPU or vision validation yet.

## Qwen4-35B-A3B

`qwen4exp` is ggml-org’s three-shard Q4_K_M with Q8_0 mmproj. `qwen4_moe` denotes
the HF architecture. Keep official, converted and fine-tuned scores separate.
See [checkpoint pins, consumer runs and numerical gates](Parity/Qwen4.md)
and [pod protocol](QWEN4_POD_RUNBOOK.md).

- Text ran on CUDA, including layer split and expert offload. Tiny CPU and GPU fixtures
  check the trunk. A GGUF comparison with llama.cpp leaves official HF release parity open.
  The series missed the decode speed target. Recheck step 8, sparse selection and long context.
- Two 4090s at `95d937830`, 2026-12-15/16. All 10 extension steps passed, including tool
  results, an image, stop and unload. Artificial device limits do not qualify a physical
  mixed-card or 62 GB host. Check the live instance and repeat the soak after #1863.
- GGUF image chat uses a sibling mmproj. One image ran through CLI, API and follow-up turns.
  Test first-image latency and memory after lazy tower loading. Two images and image + tools
  returned HTTP 501 in the recorded API run.
- Thinking defaults on when no effort/switch is given. Temperature/top-p/top-k/min-p:
  1.0/0.95/20/0 with thinking, 0.7/0.80/20/0 without. Specify presence penalties explicitly.
- Vulkan and LoRA are refused. MTP keys are skipped. Full released FP8 and NVFP4 coverage
  remains distinct from tiny loader checks. If adding adapters, account for trunk splits
  and apply the update separately to packed CUDA matrices.

## Checkpoint-specific limits

- Nanbeige4.3-33B has header/tokenizer checks only. `nanbeige43-3b`, `-q4km` and
  `-safetensors` are separate looped entries. The 3B model runs 22 layers twice with
  44 KV slots. Check [CPU reference scope](Parity/LLM.md) before claiming device parity.
- Mixtral 8×7B, Qwen3-MoE 30B/235B, DeepSeek-V2-Lite/V3, Kimi-K2 and GPT-OSS have
  partial coverage. A shared-expert, routing, attention-sink or codec test alone cannot
  establish generation quality. See [MoE architecture](../MOE_ARCHITECTURE.md).
- MiniMax-M3.1-Flash supports release-directory loading. Indexer names and metadata in
  GGUF are port-specific. Verify the released model, vision and indexer numerics.
- Muse Spark Open has synthetic text comparisons. Check graph decode, quantized CUDA
  kernels, real weights and a llama.cpp comparison. Flint and Kolibri-1 need full release
  comparisons. Kolibri Q4_K_M (44 GB) did not fit the recorded setup.
- Gemma-4 E2B evidence excludes the 31B dense and 26B-A4B MoE variants.
  Test those separately. T5/FLAN-T5 generation through `TextService` remains open.

## Large MoE

See [the ledger](Parity/MoE.md) for exact fixtures and scope.

- [Hy4 Flash](../Research/HY4_FLASH_ARCHITECTURE.md) has header inventories and tiny
  text/vision comparisons. Default host reference loading is capped at 1 GiB.
  Hy4.1 has BF16/INT4 slices and opt-in CPU streaming. Neither tiny evidence nor
  slice agreement establishes full checkpoint generation on every variant.
- [Sage S2.1 Flash](../Research/SAGE_S21_FLASH_ARCHITECTURE.md) has tiny CPU/CUDA/Vulkan
  evidence including block FP8. Remaining gaps include host loops, image/scientific
  input splice, shipped tokenizer, tools, memory guard and expert offload.
  Hy4 and Sage tiny-config acceptance excludes MTP, LoRA and SwarmUI.
- [GLM-5.4](../Research/GLM54_ARCHITECTURE.md) has one CPU token on selected tensors
  through 106 layer visits. Check full weights, multiple tokens, vision, MTP and GPU.
- Maxwell-V1.0-Flash ran FP8 through CUDA. Open items include BF16 upstream comparison,
  Vulkan, split placement, MTP, images, host memory guarding and batching.
- [ERNIE-5.5-Flash-Base](ERNIE55_REAL_WEIGHTS.md) has a 16-token 4090 TextService run.
  Check speculative MTP, release MTP parity, >2,308 tokens and memory guards.
  Licence excludes the EU, UK and South Korea.
- [Ergo](../Research/ERGO_ARCHITECTURE.md) `746d7568` is structural.
  See restrictions and `tools/ergo-reference` before a multi-GPU run.
  The ~622 GB device budget is a planner estimate.

## Image input

| Model | Notes |
|---|---|
| **Gemma-3-4B-vision** | ⚠️ Tower parity and simple synthetic-image generation; real-photo hallucinations remain unresolved. SigLIP + avg-pool/RMSNorm/Linear projector.  |
| **Unlimited-SVG** (`unlimited-svg`, Baidu, MIT) | 🧪 Image in, SVG text out (CLI `hartsy text -m unlimited-svg --image pic.png`; API `POST /v1/chat/completions` with one `image_url` part, `content` is the cleaned SVG and `hartsy_reply` the raw text and what was removed). SAM + CLIP tower at 2048 px (1,057 rows) and a 12-layer DeepSeek-V2 MoE decoder, greedy. **On the RTX 3060 (CUDA, 2026-12-16):** 263 tokens, about 30 s, peak 8.34 GiB; against an F32 reference (upstream tower unchanged, decoder transcribed) teacher-forced argmax equals ours at 263 of 263 positions; tower parts 1e-4 on CUDA and Vulkan. Pictures: shapes and large text close to exact, circles in logos can bend, "&" can become "S", neighbouring shapes can take over a colour. **Not run:** speed against upstream, the 20-gram guard, the released decoder in F32, Vulkan end to end. The SVG is untrusted text and is never run. ([details](../Research/UNLIMITED_SVG_ARCHITECTURE.md)) |
| **SmolVLM2-2.2B** | SigLIP + idefics3 pixel-shuffle projector. Tower corr 1.0; e2e correct. CLI-reverified 2026-07-22 against a real photo (not just a synthetic shape) — still correct. |
| **LLaVA-1.5-7B** | CLIP ViT (CLS token, pre-LN, quick-GELU, penultimate layer) + MLP projector. Tower corr 1.0; e2e "a red circle … a Japanese flag". CLI-reverified 2026-07-22 against a real photo — still correct. |
| **LLaVA-NeXT (1.6) Vicuna-7B** | `LlavaNextEncoder` (new): reuses `SiglipVlmEncoder`'s CLIP tower + `mm.0`/`mm.2` projector unchanged (identical GGUF tensor shapes to LLaVA-1.5) per-tile via composition, adding `LlavaNextImagePreprocessor` (anyres tiling: `select_best_resolution`/`get_patch_output_size`/pad+`divide_to_patches`, base tile + best-fit grid) and `LlavaNextFeatureMerger` (`pack_image_features` port: reshape/permute → unpad → `image_newline` insert → base-first concat).  |
| **Qwen2.5-VL-3B** | Own ViT — Conv3D patch embed, 2D-RoPE, window attention (full at 7/15/23/31), SwiGLU, 2×2 merger. All stages corr 1.0; e2e correct. |
| **Qwen2.5-VL-7B** | Same `Qwen25VlEncoder` + qwen2 text as the 3B.  |
| **Llama-3.2-Vision-11B (mllama)** | An internal run identified a red circle. The CLI had variant-specific limitations. |

MOSS-VL-Realtime identified two shapes via Vulkan GGUF on a 3060 (~31 tok/s).
Catalog validation remains pending. See [architecture](../MOSS_VL_ARCHITECTURE.md).

## Embeddings and reranking

| Model | Notes |
|---|---|
| **bge-small-en-v1.5** | `BertEmbeddingModel` (BERT encoder), CLS pooling. **cosine = 1.000000** vs HF transformers. |
| **all-MiniLM-L6-v2** | `BertEmbeddingModel`, mean pooling. **cosine = 1.000000** vs HF. |
| **nomic-embed-text-v1.5** | `BertEmbeddingModel` config-driven path: rotary position + fused QKV + SwiGLU + no biases. **cosine = 1.000000** vs HF. |
| **Qwen3-Embedding-0.6B** | `DecoderEmbeddingModel` (reuses the qwen3 decoder + last-token pooling). **cosine = 1.000000** vs HF. Covers gte-Qwen2 / e5-mistral. |
| **bge-reranker-v2-m3** (reranker) | `BertEmbeddingModel.Score` — xlm-roberta encoder + cross-encoder head (cls→tanh→out_proj). Logit matches HF (relevant 4.63, irrelevant −11.04). |

Bidirectional post-norm BERT + CLS/mean pooling + L2-normalize; `bert`/`nomic-bert` registered as passthrough archs.
E2E via GGUF-vocab `BertWordPieceTokenizer`: cos(cat,kitten) 0.91 > cos(cat,car) 0.78. Quant decode verified
(`GgufRealFileCorrelationTests`: every tensor of a lower-bit file against its Q8_0 copy — IQ4_XS 0.996, Q3_K 0.986,
Q2_K 0.955, IQ3_S 0.986, IQ3_XXS 0.978, IQ2_S 0.953 at worst; codecs for all K-quants, legacy and the whole IQ family —
IQ2_XS/IQ2_XXS/IQ1_S/IQ1_M by known-block test only, no small published file).

## Recurrent and typed decisions

| Family | Status | Notes |
|---|---|---|
| **Mamba-1 (SSM)** | ✅ verified | `MambaModel` — selective state-space scan + causal Conv1d, no attention. mamba-130m next-token logits **cosine = 1.000000** + argmax match vs HF. GGUF `ssm_a` is pre-baked `−exp(A_log)`. Mamba-2 / Falcon-Mamba reuse the path. |
| **RWKV-6** | ✅ verified | `RwkvModel` — WKV6 recurrence + data-dependent token-shift LoRA + GroupNorm. C# runs at **cosine 1.0** (argmax 281) vs the validated Python ref (= official `rwkv` package). No-copy `Reshape` relabel views to fit the 1.6B model in host RAM. RWKV-7 = near-variant. |
| **Hybrids** (Jamba/Zamba2/Granite-4) | ⬜ planned | Mamba + attention + MoE interleave (7c). |
| **Qwen3.5 dense** (Gated DeltaNet hybrid) | ✅ verified (0.8B; its image path has since changed to the aspect resize and the M-RoPE offset, and neither has been re-run on 0.8B) | `Qwen35Model` mixes gated recurrence with full attention. |

- Clef-Flash returned the expected overdue invoice status and a 0.973 `noul` score on
  `/v1/systemone`. Compare real weights against Python and check image/video handling.
  Cloudflare Clef is a separate Qwen3.5 hybrid.
- Nemotron 3.5 Decision 8B NVFP4 has [CPU/CUDA checks](Parity/LLM.md).
  Keep LICENSE and NOTICE with the OpenMDW-1.1 weights.
- Dory 1.0 supports 1–4 loops. Synthetic scalar-reference checks leave the pinned Q5_K_M open.
- [Inkling 2 Mini](../Research/INKLING2_MINI.md) supports mainline GGUF and native text and vision weights.
  [Verification](Parity/LLM.md#inkling-2-mini) covers the published IQ4_NL and Q8_0 projector on a 12 GiB
  RTX 3060, llama.cpp comparison, HTTP tools and SwarmUI chat. Other published weights have limited coverage.
- SenseNova-Loop-9B repeats physical layers 4–27 with separate KV and recurrent state.
  [Trunk evidence](Parity/LLM.md) is separate from the 2026-12-03 extension test
  (thinking on/off, tool execution and image). All old image answers predate the
  48×48 position-grid correction on 2026-12-10. Repeat the image and ~12,700-token cases.
  Bus image SHA-256 `c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63`.
- Recheck Qwen3.5 MoE, VL, 9B and KAT variants on appropriate hardware.
  Nemotron-H and Jamba/Zamba2/Granite-4 hybrids remain candidates.

## Tool calling

`ToolCallParsing.Install(EngineOptions)` opts into Hermes/Qwen, Llama-3, Gemma 4 or Mistral
parsing. `ToolLoop` returns results as `TextRole.Tool`. `ForceToolId` was unimplemented.
Special GGUF markers can disappear from output deltas and `JsonVocabText`, leaving a bare
payload and preventing sentinel activation. Check the real vocabulary. Template fixtures
cover Qwen2.5-1.5B and Qwen3-4B, including doubled braces. Verify an actual Qwen3-4B
turn through the parser.
