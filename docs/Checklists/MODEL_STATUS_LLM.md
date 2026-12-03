# LLM, text encoders, VLMs, and embeddings

[Legend](MODEL_STATUS.md) · [Numerical evidence](PARITY_VERIFICATION.md) ·
[Performance](../../benchmarks/scoreboards/LLM.md) · [Open work](#remaining-work).
Verification is checkpoint/path-specific; historical 12 GB hardware limits are not architectural limits.

## CLI catalog-path verification (2026-07-22)

The real CLI pass verified coherent/correct outputs for qwen3 (including thinking/no-thinking), llama3,
mistral, gemma, phi, granite3, olmoe, granite-moe, gpt2, starcoder2, mamba, qwen25-vl, llava15, and smolvlm2.
Stablelm2 and gemma4 passed factual prompts; stablelm2 arithmetic quality and gemma4 short-run timing
were not conclusive engine diagnostics. These are recorded runs, not a fresh fleet verification.

Partial paths: qwen35 used ChatML fallback (real-template tool filter gap); RWKV-6-World was not
instruction-tuned for that prompt format; llama32-vision had variant-specific limitations; command-r
was host-OOM-killed (observed peak about 3.1× file size, above the loader's 2.5× estimate).

Outstanding findings from that pass:

| Path | Evidence and remaining gap |
|---|---|
| GLM-4 Q4_K | Partial interleaved RoPE fixed; coherent prose recovered. Precise retrieval still failed on the same unsloth GLM-4-9B-0414-Q4_K_M GGUF that llama.cpp answered correctly. CPU F32 synthetic logits matched HF to maxAbs 1.3e-6 across 16 positions. This narrows the lead to quantized/shape-dependent behavior; it does not prove the exact kernel cause. |
| Gemma-3 vision | Vision tower cosine approximately 1.0. Removing erroneous sqrt(hidden) scaling of image embeddings changed output but did not resolve real-photo hallucinations. Mixed causal/bidirectional image-block attention remains a lead requiring verification. |
| DeepSeek-V2-Lite | Real checkpoint loaded but produced incoherent output; MLA cause unconfirmed. |
| GPT-OSS | MXFP4 type-39 codec gap fixed and byte-layout tested; this pass did not verify full-model generation. |
| Gemma-4 MoE | Fused gate/up expert splitting fixed. Per-expert down-projection scales were an unresolved numerics gap; consult the newer variant details below before generalizing. |

Resolved integration traps: catalog directories passed where a GGUF file was required; literal RWKV
chat-template sentinel; Jinja boolean/slice support; VLM repetition defaults; image-embedding scaling;
Qwen2.5-VL host RoPE; pre-scaled graph embedding tables for non-unit EmbeddingScale.
Granite graph embedding-table math was tested, not a full eager-vs-graph generation comparison.

Follow-up measurements: verify graph decode on eligible starcoder2/phi3/stablelm2; profile unsupported
fused quant variants and BERT rotary/MoE host work. T5 generation recomputes its growing decoder prefix
without a KV cache and is not wired into TextService. SSM recurrence performance needs dedicated kernel
work, not a claim that the family is unimplemented. Current throughput belongs in the scoreboard.

## LLM — verified end-to-end (✅, Runnable@3060)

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
| **Gemma-4** (E2B/E4B mobile) | Gemma-4-E2B-it Q4_K_M | Ported cold from llama.cpp's `src/models/gemma4.cpp` (no local reference model existed) — per-layer embeddings (PLE, Gemma-3n-lineage), per-layer head dim (global 512 vs local/SWA 256 on E2B — the Q/K/V/O weight shapes themselves differ, not just … ([details](#gemma-4)) |
| **LFM3-1.7B** (LiquidAI, `lfm3`) | CPU only (2026-10-31) | Gated short conv (kernel 7) + full and sliding (256) GQA attention, per-head sigmoid output gate, QK RMSNorm, zero-tail partial RoPE per layer type, sandwich norms. Hugging Face directory via `Lfm3Model`; logits and greedy decode match transformers ([evidence](PARITY_VERIFICATION.md)). Open: CUDA/Vulkan, quantized weights, packed documents, `hartsy text` catalog download (`CliDrivable` off). LFM Open License v1.0: commercial use only below USD 10M annual revenue. |
| **Spark-X2.6-4B** (XHToken, `spark2_5`) | CPU only (2026-11-01) | Dense GELU-gated decoder, fused QKV, head-wise sigmoid output gate, sliding (512) and full GQA attention with a partial RoPE per type, tied head. Hugging Face directory via `SparkModel`; logits and greedy decode match an F32 PyTorch script ([evidence](PARITY_VERIFICATION.md)). Open: CUDA/Vulkan, quantized weights, `hartsy text` catalog download (`CliDrivable` off). Apache-2.0. |

Qwen-MoE shared-expert path is unit-test-verified against an HF reference (no 14 GB GGUF needed).

## LLM — build-defer (🔧, wired but >12 GB)

| Model | Notes |
|---|---|
| **Mixtral 8x7B** (47B) | `llama` arch + experts, interleaved RoPE, renorm; config + mapper + stacked-expert split wired. |
| **Qwen3-MoE 30B-A3B / 235B** | `qwen3moe`, per-head Q/K norm, no shared expert. 30B-A3B Q4_K_M runs end to end (2026-10-10): one RTX 4090 at 24.6 tok/s decode (19.6 GB peak), a 3060+4090 split at 20.2 tok/s, and expert offload on the RTX 3060 alone at 4-5 tok/s. Greedy agreement with the 4090 on 10 prompts: offload 4/10 identical, the all-GPU split 4/10, so offload's divergence is within the cross-device spread. No reference-logit comparison yet. |
| **DeepSeek-V2-Lite** | MLA + DeepSeek-MoE built + `MlaTests` pass; loads but OOMs the 3060 at preload. |
| **Flint 40B-A2.5B** (`flint`, official int4 GGUF) | 🔧 MoE (256 experts, top-6 sigmoid + shared expert), learned sinks, 513-token sliding RoPE layers and NoPE full-attention layers, on the existing GGUF transformer path. A tiny random model matches transformers; the real GGUF's header, tokenizer and template match ([evidence](PARITY_VERIFICATION.md)); the real model has not been run (Q4_1 is 26 GB), so it is not CLI-drivable yet. Apache-2.0. |
| **Nanbeige4.3-33B** (`llama`, bartowski GGUF) | 🔧 Plain Llama on the existing GGUF path. Header, tokenizer ids and chat-template ids match transformers ([evidence](PARITY_VERIFICATION.md)); no forward pass run (33B does not fit the dev box). Needs a 24 GB+ GPU for Q4_K_M (20.8 GB). Apache-2.0. |
| **DeepSeek-V3 671B / Kimi-K2 1T** | MLA + MoE + **V3 node-limited routing (sigmoid + e_score bias + group top-k + routed_scaling) + q-LoRA query** all built & **slice-verified** (`MoeTests` group-routing vs HF `noaux_tc`, `MlaTests` q-LoRA block vs host ref). e2e >12 GB. |
| **GPT-OSS 20B / 120B** | Per-head **attention sinks** built (CPU+CUDA, PTX recompiled) & **slice-verified** (`FlashAttentionTests.Flash_Sink_*`); `gpt-oss` arch/mapper/config wired. MoE + o200k tokenizer reused. MXFP4 tensor-type decode added 2026-07-22 (`DType.MXFP4`/`Codec_MXFP4`) — the load-time crash every public checkpoint hit is fixed. e2e 20B+ still deferred (VRAM, not an engine gap anymore). |
| **MiniMax-M3.1-Flash** (`minimax-m3`, 428B-A23B) | 🔧 Architecture, weight loading and Text-path hosting of a release directory (no catalog entry). `MiniMaxM3HfLoader` reads the release directory's text decoder (MXFP8 attention through `HfQuantCheckpoint`, compressed-tensors NVFP4 experts, `text_config` through `MiniMaxM3HfConfigReader`) into `GenericTransformer` weights; the same layers also run from a `minimax-m3` GGUF. Block-sparse attention (a per-layer indexer scores earlier keys, max-pools per block, keeps its top-k blocks after boosting the local ones so they count against k, with its own key store), the clamped alpha-SwiGLU, sigmoid routing with a selection bias and routed scaling, Gemma-form norms and partial RoPE match transformers on a tiny random model, through both loaders ([evidence](PARITY_VERIFICATION.md)); the first rows of real layer-3 attention and expert weights dequantize to a plain-Python reference. The block selection reads the projected index queries and keys on the host and builds the bias there, and CUDA and Vulkan refuse the attention call that carries that bias (the flash route takes no additive bias), so only the CPU backend runs it; a prompt step's dense block bias is capped at 1 GiB per layer (chunk long prompts); the indexer keys follow the KV cache when it is rolled back, but a prefix restored from another cache has none, so that is refused; graph decode, batched decode and tensor parallelism refuse it. The release's `tokenizer.json` and `chat_template.jinja` load through `HfChatAssets` and give the ids transformers gives. `TextService` hosts the directory on the CPU backend, so the matrices are F32 there: the real model needs over a terabyte and cannot run until the indexer has a device path. A tiny model in the release layout generates through `TextService`. **Not done:** a catalog entry (it would download 250 GB for a model nothing can run yet), the device indexer, the vision tower, any run of the real model. The GGUF tensor names for the indexer (`indexer.attn_q`, `attn_k`, `attn_q_norm`, `attn_k_norm`) and metadata keys (`minimax-m3.attention.indexer.*`, `swiglu_alpha`, `swiglu_limit`) are this port's own. Architecture, checkpoint layout and license: [research note](../Research/MINIMAX_M31_ARCHITECTURE.md). |
| **Llama-3.2-Vision-11B (mllama)** | ✅ **VERIFIED e2e on the 3060** (leafspark Q4_K_M + mmproj-F16, low-VRAM): red circle→"red", blue square→"a blue square with a white outline…". ([details](#llama-32-vision-11b-mllama)) |
| **Gemma-4 31B-dense / 26B-A4B-MoE** | Same `gemma4` arch/config/forward path as the verified E2B row above — the 26B-A4B variant additionally exercises `ParallelDenseMoeBranch` (routed-expert FFN running IN PARALLEL WITH the dense/"shared" branch, each own pre/post norm, summed — a genuinely different pattern from every other MoE arch here, which fuses a shared expert into the router output instead) and `ComputeRouterLogits`'s separately-normalized router input. ([details](#gemma-4-31b-dense--26b-a4b-moe)) |
| **Muse Spark Open** (`muse-spark`, 816B-A42B, text) | 🔧 Text decoder built and checked on synthetic weights only: GGUFs from llama.cpp's muse-spark converter load (every quant type it writes); logits match transformers on every quant, reasoning and `<atem:invoke>` tool calls are parsed. HF-format weights map only through the library API: the engine does not load a Muse Spark HF directory. Not run on the real checkpoint; no GPU measurement. ([details](#muse-spark-open)) |

## VLMs (vision-language) — mixed verification

| Model | Notes |
|---|---|
| **Gemma-3-4B-vision** | ⚠️ Tower parity and simple synthetic-image generation; real-photo hallucinations remain unresolved. SigLIP + avg-pool/RMSNorm/Linear projector. ([details](#gemma-3-4b-vision)) |
| **SmolVLM2-2.2B** | SigLIP + idefics3 pixel-shuffle projector. Tower corr 1.0; e2e correct. CLI-reverified 2026-07-22 against a real photo (not just a synthetic shape) — still correct. |
| **LLaVA-1.5-7B** | CLIP ViT (CLS token, pre-LN, quick-GELU, penultimate layer) + MLP projector. Tower corr 1.0; e2e "a red circle … a Japanese flag". CLI-reverified 2026-07-22 against a real photo — still correct. |
| **LLaVA-NeXT (1.6) Vicuna-7B** | `LlavaNextEncoder` (new): reuses `SiglipVlmEncoder`'s CLIP tower + `mm.0`/`mm.2` projector unchanged (identical GGUF tensor shapes to LLaVA-1.5) per-tile via composition, adding `LlavaNextImagePreprocessor` (anyres tiling: `select_best_resolution`/`get_patch_output_size`/pad+`divide_to_patches`, base tile + best-fit grid) and `LlavaNextFeatureMerger` (`pack_image_features` port: reshape/permute → unpad → `image_newline` insert → base-first concat). ([details](#llava-next-16-vicuna-7b)) |
| **Qwen2.5-VL-3B** | Own ViT — Conv3D patch embed, 2D-RoPE, window attention (full at 7/15/23/31), SwiGLU, 2×2 merger. All stages corr 1.0; e2e correct. |
| **Qwen2.5-VL-7B** | Same `Qwen25VlEncoder` + qwen2 text as the 3B. ([details](#qwen25-vl-7b)) |
| **Llama-3.2-Vision-11B (mllama)** | See build-defer table above for the original engine-internal verification (red circle→"red" etc). ([details](#llama-32-vision-11b-mllama-2)) |

Shared `SiglipVlmEncoder` (SigLIP + CLIP towers, 3 projectors auto-detected) + dedicated `Qwen25VlEncoder` +
`MllamaVisionEncoder`, behind `IVlmImageEncoder` / the mllama cross-attention path. Production wiring done: real
`SamplerChain`, reusable `VlmImagePreprocessor`, real PNG decode path. All four small VLM families + the two
larger ones (Qwen2.5-VL-7B, Llama-3.2-Vision-11B) are now verified e2e on the 3060.

## Embeddings — verified end-to-end (✅)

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

## Non-transformer architectures

| Family | Status | Notes |
|---|---|---|
| **Mamba-1 (SSM)** | ✅ verified | `MambaModel` — selective state-space scan + causal Conv1d, no attention. mamba-130m next-token logits **cosine = 1.000000** + argmax match vs HF. GGUF `ssm_a` is pre-baked `−exp(A_log)`. Mamba-2 / Falcon-Mamba reuse the path. |
| **RWKV-6** | ✅ verified | `RwkvModel` — WKV6 recurrence + data-dependent token-shift LoRA + GroupNorm. C# runs at **cosine 1.0** (argmax 281) vs the validated Python ref (= official `rwkv` package). No-copy `Reshape` relabel views to fit the 1.6B model in host RAM. RWKV-7 = near-variant. |
| **Hybrids** (Jamba/Zamba2/Granite-4) | ⬜ planned | Mamba + attention + MoE interleave (7c). |
| **Qwen3.5 dense** (Gated DeltaNet hybrid) | ✅ verified (0.8B; its image path has since changed to the aspect resize and the M-RoPE offset, and neither has been re-run on 0.8B) | `Qwen35Model` (new `HartsyInference.LLM.Ssm.ISsmModel`, not `GenericTransformer` — mixes TWO attention mechanisms per model, not pure-recurrent like the rows above). ([details](#qwen35-dense)) |
| **Clef-Flash** (`clef-flash`, typed decisions) | 🧪 | Qwen3.5-9B trunk (`Qwen35Model.FromHuggingFace`) + joint schema head, `POST /v1/systemone`. Trunk and head match the official modules on tiny checkpoints (`tools/clef/`); the encoder matches `encode_record` with the real tokenizer. Real-weight CPU run 2026-10-06 (3.5 min, 2 requests): README examples answered correctly. **Live Swarm run 2026-10-07 (`LLMAssistantDecide`, release downloaded by the extension onto the model RAID):** the README invoice example answered `status` = `overdue` (0.973) and the `large` question ("total above 1000 USD?") with a `noul` score of 0.973 (`noul` is Clef's true/false question type, not a typo). Not done: image/video input, numeric comparison against python on the real weights. Apache-2.0. |
| **Kolibri-1** (`kolibri1`, Aleph Alpha 78B MoE GGUF) | 🧪 | Native runtime: GGUF key map (sandwich norms, Q/K norm, router bias), local/global + NoPE attention, sigmoid-logit-add routing, `kolibri1` pre-tokenizer; unit-tested. Real-weight run 2026-10-07 on the swarm server (64 GB RAM, 4090 + 3060 layer-split): the Q2_K quant (26.7 GB, downloaded through the Swarm API onto the model RAID) loads and starts a coherent German reasoning trace, then degrades into garbled tokens after a few hundred (Q2_K is lossy; the model card reports KL 0.13 for it). The pinned Q4_K_M (44 GB) did not fit: with no host offload in the text engine it needs an estimated 48 GB of VRAM (never loaded). Fixes found on the way: the host-RAM guard no longer demands 2.5x the file for a quantized load (alpha.269/270), and Q2_K/Q3_K stay compressed on the GPU. Not done: a Q4_K_M run, numeric comparison against the reference. Apache-2.0. |
| **Clef** (`clef`, Cloudflare Clef GGUF) | 🧪 | 64-layer Qwen3.5 hybrid VLM, Q2_K GGUF + f16 mmproj from `bartowski/Cloudflare_clef-GGUF` (~11.7 GB), loaded through the existing `qwen35` path; catalog pins both LFS SHA-256s. Wired, **not validated**: no real-weight run yet (`ClefGgufRealWeightTests`, opt-in via `CLEF_GGUF_PATH`), so the catalog status is ValidationPending. |
| **SenseNova-Loop-9B** (`sensenova-loop-9b`, SenseTime, Apache-2.0) | 🧪 | Qwen3.5-9B trunk with physical layers 4-27 run twice (every execution slot has its own KV cache and recurrent state) and a two-stream mHC around each sublayer in that range, YaRN RoPE (factor 2, original 262 144). Built by extending `Qwen35Model` (`SenseNovaLoopConfig` plan, `Qwen35Model.Loop.cs`; weights aliased per slot, state per slot), not `Looped/`. **Done (PR L1, CPU F32, synthetic):** HuggingFace loader and the hyper-connection block, matching a float64 transcription of `modeling_sensenova_loop.py` (relRMS 1.4e-6 with 2 and 4 streams; negative controls for the mix orientation and for YaRN fail as they should) and the module itself under torch on a tiny random checkpoint (relRMS 6.4e-6; transformers 5.24.0 in the CPU container, the card names 5.18.0). **GGUF (PR L2, CPU F32, tiny file written in the fork's layout):** `Qwen35Model.Load` reads arch `sensenova_loop` (execution slots, aliasing of later visits, fused `attn_qkv_gate` / `ssm_beta_alpha` split, value heads moved from llama.cpp's tiled order to grouped, `hc_*_fn` routers, YaRN keys); the loaded model matches the HF route (negative control: no un-tiling gives relRMS 1.1). A Q8_0 tiny file loads with the expected dtypes but was not run (the CPU backend cannot multiply by quantized weights). **Catalog and template (PR L3):** catalog id `sensenova-loop-9b` (Q4_K_M GGUF + F16 mmproj from `sensenova/SenseNova-Loop-9B-GGUF` @ b489b15c, sha256 pinned, ValidationPending); the shipped chat template compiles and renders in the engine's Jinja (system and user turns, thinking open by default and off on request, image span, tool block, a tool-call history turn, a think-block history turn) with no ChatML fallback for those shapes (`SenseNovaLoopChatTemplateTests`); two engine gaps the review found were fixed for this (the `items` filter that tool-call history needs, and negative list indexing that `split(...)[-1]` needs). The RAM headroom check for a load asks 2.5x the file (about 14.5 GB free for the 5.8 GB Q4_K_M). **Image input (PR L4):** `Qwen35VlGenerator` now gives the image's placeholder run grid positions (`MRopePositions`, `MRopeTable`, YaRN frequencies) and decodes the text after it at `start + max(T, H, W)` through `Qwen35Model.RopePositionOffset`, where it used the sequence index before (this also changes Qwen3.5-VL GGUF image answers; those were verified only on 0.8B before and have not been re-run). A prefill-then-decode check on the tiny looped model equals one pass over the same rows (1e-5; without the offset the logits differ, so the test has power), and the positions and hidden states for an image prompt match transformers' `get_rope_index` and module run on committed torch fixtures (see PARITY_VERIFICATION). Images take an aspect-preserving resize (`smart_resize`, factor 32, lower bound 65 536 px, `VlmImagePreprocessor.PreprocessAspect`, bicubic as PIL), and the grid is read from the resized pixels. The engine caps the upper bound at 768×768 px (576 merged tokens) by default, because full attention is quadratic in tokens; the checkpoint's own 16 777 216 px bound is available but not used. Against the checkpoint's own slow processor (`Qwen2VLImageProcessor`, PIL) on a synthetic noisy 237×411 photo: relRMS 0.0009, median and p99 0 levels of 255, max 1 level. (A hand-built PIL reference differed by up to 16 levels; the processor run shows the port is within 1.) This also changes the Qwen3.5-VL 0.8B GGUF image answers, which were verified only on the square squash before. **Real-weight run (2026-11-24, CUDA, RTX 3060, Q4_K_M + F16 mmproj, Debug CLI; prompts and limits in [PARITY_VERIFICATION](PARITY_VERIFICATION.md)):** one text answer (peak 9.6 GB GPU) and one image answer on an untracked local `bus.png` (sha256 96f297ce…, 197 121 bytes; not in git, so the source is unknown; peak 9.8 GB GPU), run on the older 768×768 squash, not the resize above; objects were described correctly, the small route-sign text was misread. The reproducible image for the next run is the Ultralytics sample `https://ultralytics.com/images/bus.jpg` (810×1080 JPEG, sha256 c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63). **Real-weight image run on the resize, RTX 3060 on the GPU server (not this PC; 2026-11-26, commit f93da9bcf, merged as 15e1c2e20):** `text` with `--no-thinking` on `docs/Research/images/world-viewer-w-held.jpg` (1024×640, sha256 fc5b0b89…), re-encoded to PNG for the run because the CLI then refused JPEG. rc 0 in 54 s, stop, grid 18x30, 565 prompt tokens, two sentences with no reasoning text, process peak 8734 MiB (GPU-wide 9029). The scene matched; the answer swapped the on-screen pitch and strafe keys. Evidence on the server: `/home/hartsy/evidence/sensenova-f93da9bcf/3060-png/`. JPEG input is now decoded by `JpegDecoder` (baseline only): against Pillow on the two photos, median 0 levels, p99 5, max 41 at chroma edges (nearest-neighbour chroma upsampling). **Vulkan:** tiny F32 and tiny Q8_0 run on the NVIDIA GeForce RTX 3060 (Vulkan, this PC; `SenseNovaLoopVulkanTests`, 2026-11-26: F32 relRMS 2.6e-6 against the CPU HF route, bound 1e-3; Q8_0 through the device quant GEMV relRMS 0.12 against the F32 file, bound 0.5). No real-weight Vulkan run. **Real-checkpoint parity (2026-12-03):** the real BF16 release run layerwise under transformers 5.18.0 / torch 2.11 gives the reference for one 95-token prompt; the engine's Hugging Face route on the real BF16 shards (CPU) matches its F32 pass to relRMS 1.7e-6 at every slot (mean KL 4.6e-12); the engine's Q8_0 GGUF on the RTX 3060 is within the BF16 reference's own rounding of the F32 reference (mean KL 3.2e-4 against 6.0e-4 for BF16 itself) and the Q4_K_M at mean KL 0.058 with the same top-1 token at the last position, error rising smoothly through the 56 slots (numbers and limits in [PARITY_VERIFICATION](PARITY_VERIFICATION.md)). The GGUF tests were re-run at d116ce0f8 (the last commit that changed code) with the same numbers. **Speed (2026-12-03, CLI Release build, Q4_K_M + mmproj, RTX 3060, `--no-thinking --temperature 0`, 48 new tokens, text prompt, four runs):** decode 16.1 to 18.4 tok/s with eager decode and the mHC on the host (no graph decode); the same file in the llama.cpp fork was not run, so there is no comparison with upstream speed (the card's bandwidth bounds a 4.85-bit 14.3 B-parameter read near 40 tok/s by arithmetic, not measurement). That check found and fixed the `qwen35` GGUF pre-tokenizer mapping (paragraph breaks) and dropped the 4 GB F32 embedding copy of a quantized Loop GGUF. **Not done:** the HF route on CUDA (24 GB card), a service loader for the BF16 release folder (only the GGUF is loadable), the speed and VRAM comparison with the llama.cpp fork, thinking, tool-call and long-context quality runs. The real-weights image run on the resize is done on the server RTX 3060 (commit f93da9bcf); the thinking-on case passed on the server RTX 3060 at cee7dcf57 (PR #1325; rc 0 in 46 s, grid MRopeImageGrid { T = 1, H = 18, W = 30, Tokens = 540 }, prompt 563 tokens, stop, two sentences matching the image, no reasoning text or think tags, app GPU peak 8766 MiB, GPU-wide 9061 MiB, evidence `/home/hartsy/evidence/peer-job-an/`). **Device-side mHC (2026-12-03):** the hyper-connections now run on the backend (the existing `Hc*` ops; no `hc_mix` kernel was needed), with the streams kept on the device: decode on the 3060 went from about 18.5 to about 20.5 tok/s, real-checkpoint parity unchanged (see the PR for the table); the step is now bound by the device work, so graph decode, which is still off for the looped model, is expected to add little; graph decode needs device mHC (`Qwen35Model.GraphDecodeReady` is false for the looped model; decode is eager, graph decode not measured); a quantized CPU run: the tiny Q8_0 file runs on the CPU with the weights expanded to F32 at load (the engine's SSM branch passes the CPU dequantize flag; `SenseNovaLoopCpuQuantTests`, relRMS under 0.5 against the F32 file, no real-weight claim). The 9B on the CPU would expand to about 36 GB of F32, so it is not run on this box; a CPU quantized GEMV for the Q4_K_M 9B is the remaining work. **SwarmUI (2026-12-03, a throwaway instance, not the live one):** LLM and VLM models reach SwarmUI through the SwarmUI-LLMAssistant extension's `LLM: Local (HartsyInference GGUF)` backend (the engine's `ITextService`; GGUFs under `<ModelRoot>/llm`, the mmproj beside it is a companion), not through the HartsyInference backend extension. A private SwarmUI root (core v0.9.8.4 built from the user's checkout, LLMAssistant @ 3741999 = origin/main, its own data dir and a junction to the model folder, port 17811) with the engine at main a5505456a plus a188c7268 (the `qwen35` pre-tokenizer fix, #1565) and b60189854 (the embedding gather, #1566) merged in a scratch branch, RTX 3060, Windows: the model list shows the Q4_K_M with family `sensenova_loop`, vision true and a context length of 524 288 (the GGUF's own value; the engine accepts 8 192, below). `LLMAssistantRunTurn`: a thinking-off answer on the sky question (three sentences, correct; 71 s including the model load, 3 715 prompt tokens of which almost all are the extension's default system prompt and its 12 tools); a thinking-on bat-and-ball question answered correctly (the reply carries only the answer; whether a reasoning block was generated was not inspected); a `memory_read` tool call executed by the extension and summarized correctly (`toolCalls` populated, 2 rounds); an image turn (upload to a chat thread, then the streaming socket with the 1 024x640 `world-viewer-w-held.jpg` attached) gave a two-sentence description matching the scene, 13 s of generation. The process held 10.9 GB of device memory after the turns until `LLMAssistantUnloadModels`, peaked at 11 641 MiB with 1 096 MiB before the first request, and logged the engine's warning that the process had gone past the video memory Windows gives it (about 8 GiB on a 12 GiB card) on the image turn (read from the instance log during the run; the log was not kept). A prompt of about 12 700 tokens is refused with `FixedKvCache overflow: current=0, adding=12722, max=8192` (a context cap of 8 192 in `Qwen35Model.Load` and the generation pipeline for every Qwen3.5-family GGUF; the card claims 256K-512K). Not covered: the browser UI, Vulkan, a second user, the catalog download route; the catalog entry stays `ValidationPending` (`ModelCatalog.cs:772-782`) until the manager decides.
| **Encoder-decoder** (T5/FLAN-T5) | ✅ verified | `T5Model` — full seq2seq (rel-pos bias, no 1/√d scaling, cross-attn, GeGLU). flan-t5-small encoder + decoder **cosine = 1.0** vs HF; e2e "Das Haus ist schön." BART is a near-variant. |

## Looped (latent-recurrent) architectures

| Family | Status | Notes |
|---|---|---|
| **Nemotron Dory 1.0 4B** (`dory`, NVIDIA looped nGPT) | 🧪 | `LoopedTransformer` (`HartsyInference.LLM.Looped`, its own `IGenerationModel` adapter, not `GenericTransformer`): input/recurrent/output blocks, the recurrent block run 1-4 times per request (`TextRequest.Loops`, `loops` on the OpenAI route, `--loops`), hybrid sliding-window/full attention, per-loop and last-loop KV caches, fused QKV and gate/up, batched decode grouped by loop count, speculation, CUDA graph decode step. Checked on synthetic weights against a scalar reference only ([parity](PARITY_VERIFICATION.md)); the pinned Q5_K_M (`dory` catalog id) has not been run. ([details](#nemotron-dory-10)) |

## Text / vision encoders

| Encoder | Status | Notes |
|---|---|---|
| **GenericTransformer** (Qwen2/Qwen3/Llama-3) | ✅ | Parity tests; backs the text encoders + native LLM. Llama-3 RoPE NTK-by-parts validated. |
| **T5 / UMT5 / Pile-T5 (AuraFlow) / BERT / SigLIP / Qwen3-VL vision tower** | 🔬 | Diff tests present (`T5EncoderDiff`, `BertModel`, `Siglip`, `Qwen3VlVisionTower`); Pile-T5 == UMT5 (per-layer rel-attn-bias). |

## MOSS-VL-Realtime — runs on Vulkan (🧪 validation pending)

OpenMOSS 48-layer VLM with 12 gated cross-attention layers, a Qwen3-VL-style ViT with deepstack taps, and a realtime
streaming mode. Architecture and gaps: [MOSS_VL_ARCHITECTURE.md](../MOSS_VL_ARCHITECTURE.md). Catalog id `moss-vl-realtime`:
the community GGUF (`SkyContact/MOSS-VL-Realtime-GGUF`, Q4_K_M, 8.4 GB, vision tower inside) plus the tokenizer and JSON configs
from `OpenMOSS-Team/MOSS-VL-Realtime-SGLANG`; variant `bf16` is the official 22.7 GB checkpoint. Apache-2.0, not gated.

Run: `hartsy text -m moss-vl-realtime -i photo.png "What is in this image?"`. A request without an image is refused by name.

- ✅ Config (`config.json`, or the GGUF's `moss_vl.*` metadata for a GGUF without it) and key layout (895 keys).
- ✅ Vision tower with deepstack merger from either source; the GGUF's padded qkv is un-padded at load. Parity against a numpy
  transcription: safetensors 2.7e-6, GGUF 1.9e-6 (CPU); 5e-4 on Vulkan (16-bit weights).
- ✅ Image preprocessing from raw pixels (`MossVlImageProcessor` on the shared `Core.Imaging`): grids identical to `transformers`,
  0.2–0.3% of values one 8-bit level off.
- ✅ Text decoder: layers 0–2 match at 9.8e-8 (CPU F32), 2.9e-5 (Vulkan, BF16 cast to F16), 5.0e-3 (GGUF); prefill and decode
  logits ~1e-6; tokenizer matches the HF library.
- ✅ Multi-image prompts (per-image cross-attention groups); both images are described.
- ✅ End to end on Vulkan through the CLI (GGUF, RTX 3060): a red disc and a blue square are named correctly; decode about 31 tok/s.
  Video prefill (one image group per frame) after alpha.415: 16 frames 0.9 s, 32 frames 2.3–3.4 s, 64 frames 10.2 s; decode stays
  near 31 tok/s up to 32 frames (20 tok/s at 64). The vision tower takes about 325 ms per 256×256 frame.
- ✅ Weights load in stored precision for the backend (BF16 on CUDA, F16 on Vulkan, packed GGUF quants).
- ❌ CUDA not run here (cuBLAS 13 missing; the cuBLAS autofetch, `paths.cublasAutofetch`, downloads it on first CUDA use and has
  not been run against the real redist). Full BF16 generation needs about 21 GB of device memory; `--precision q8_0` on the BF16 folder halves that.
- ✅ Video: `--video` (ffmpeg) or `--frames-dir`; frames sampled and sized as the reference does, one timed vision block. A moving red disc is described as moving left to right (Vulkan).
- ✅ Appendable decode session: segments continue positions and append vision once; on Vulkan, two segments equalled one forward exactly before alpha.415 and agree within 1.2e-3 relative after it (alpha.415 changed the cross-attention row ranges).
- ✅ Host API (alpha.420): `TextService.InputCapabilities(path)` (images/video/live without a sidecar), MOSS-VL in `LoadedPlacements`,
  `paths.ffmpegDir`, and downloadable `bf16`/`nf4`/`fp8` variants (`hartsy pull moss-vl-realtime --variant nf4`,
  `ModelDownloader.DownloadVariantAsync`, `POST /admin/models/pull` with `variant`). Unit-tested on the CPU lane; the downloads
  were not run (the same files were fetched earlier by hand, and the listed hashes match them).
- ✅ Live sessions: `hartsy text --realtime --frames-dir … "question"` (or `--video`), the Engine's `OpenRealtimeAsync`, and SSE
  routes under `/v1/native/realtime/sessions`. On Vulkan, frames of a red disc with "What color is the circle?" give "The circle is
  red."; a frame folder replayed at 1 fps answers "Red" as each frame arrives.
- ✅ NF4 and FP8 releases (`OpenMOSS-Team/MOSS-VL-Realtime-NF4`, `-FP8`) load from their folders: NF4 → Q4_K, FP8 → Q8_0 where the
  backend keeps them packed, converted once into `_gguf-cache`. Decoded weights against BF16: NF4 9.3% relative RMS (12.2% after
  Q4_K), FP8 2.7% (2.7% after Q8_0). `--precision` re-quantizes the BF16 projections a release leaves unquantized. On Vulkan
  (12 GB), both name the red circle and blue square:

  | Release | `--precision` | decode |
  |---|---|---|
  | NF4 | q8_0 | 28.8 tok/s |
  | NF4 | (none, BF16 layers as F16) | 6.4 tok/s (over the card's memory) |
  | FP8 | q4_k | 9.7 tok/s |
  | FP8 | q6_k | 3.8 tok/s |

  NF4 as Q4_0 produced garbage: the second 4-bit rounding let outlier activations run away within 16 layers; Q4_K held.

## Remaining work

Distilled from the retired PHASE_12_LANGUAGE / LLM_MODEL_COVERAGE / LLM_CLI_CATALOG_HANDOFF /
VPS_GPU_HANDOFF / QWEN35_GPU_VERIFICATION plans. The "Remaining for FULL LLM support" (Phases 6-9) section
above already tracks the hybrid families, build-defer e2e, and serving items; this section captures the rest.
Items now ✅ above (Llama-3.x / Mistral / Qwen coverage, flash-attention, the small VLMs, gpt2, starcoder2,
`--thinking`/`--no-thinking`, `--image`) are omitted.
See [ROADMAP.md](ROADMAP.md) for cross-cutting infra (multi-GPU, kernel perf, quant, serving).

### Architecture coverage frontier
- [ ] Nemotron-H (Mamba-proper hybrid — beyond the Jamba / Zamba2 / Granite-4 hybrids already in Phase 7).
- [ ] Maxwell-V1.0-Flash (`maxwell-v1-flash`, `model_type` `maxwell_moe`, 35B total / 3B active, Apache-2.0): the Text path runs the real FP8 checkpoint on CUDA through TextService (RTX 4090, 2026-11-25): a 40-token greedy answer, coherent, in 22.8 s including load. Token budget: the CLI default `--max-tokens` is 256. The 40-token TextService run above stopped on the length limit. The 4090 session's runs of 2026-11-26 on engine `f4aa196b6` are recorded as reported in `PARITY_VERIFICATION.md` row 368 (no evidence file in the repo yet): the CLI at 40 tokens returned rc 0 with an empty response (188 s with `-q`, 35 s without), the API at 40 tokens returned HTTP 200 with the text empty and the reasoning filled, and the CLI at 1,024 tokens returned rc 0 in 405 s and stopped on length. No run produced a finished reply, so the token budget a full reply needs is unmeasured. Catalog status is `ValidationPending` with `CliDrivable = true` (the CLI `hartsy text -m maxwell-v1-flash` and `/v1/native/text` resolve it through TextService; the CLI/API real-weight run on the 4090 is pending, see `PARITY_VERIFICATION.md` row 368). Paths: CUDA on real FP8 weights, yes (above); tiny-config parity on CPU and CUDA, yes; CPU on real weights, not run; Vulkan, refused by name (`RequireMaxwellPlacement`); split placement across GPUs, refused; quant, only the checkpoint's native FP8 e4m3 with 128x128 block scales (no re-quant, no `--precision`); LoRA, none. Reference token comparison on real weights, not run: the reference is the BF16 repo (73.6 GB, not on disk; C: had 15 GB free), and the release file imports only under transformers 4.46.3 in the Docker image. Still open: Vulkan, a split placement (refused by name), the MTP layer (not loaded), image input, a host memory guard (the engine logs that none is checked), and batch decode runs one sequence at a time.
  The TextService load keeps the dense weights resident and sizes a device-only expert cache from free VRAM after 2 GiB of headroom: 18.20 GiB on the 4090, which held 4,477 experts. The direct-model run on the RTX 3060 (4 GB cache, 26.1 s prefill, 1.33 tok/s) is the earlier reference.
- [ ] Sage S2.1 Flash (`sage-s2.1-flash`, `model_type` `glm5_next`, 320B total / 18B active, MIT per the model card): structural; no real weights have run (642.7 GB BF16, 328.3 GB FP8).
  Bar (policy: huge MoE LLMs, here Hy4 Flash 220B and Sage S2.1 Flash 320B, are verified at tiny-config parity only):
  - Required: parity of every component on the tiny fixture against transformers; the catalog entry; status and PARITY rows that match what ran; no host loops on a device route. **Open:** the host loops below.
  - Waived: real-weight generation and parity (328 GB FP8 and 643 GB BF16 not downloaded); the real `tokenizer.json`; the MTP layer (the reference ignores it); LoRA (not implemented).
  - Deferred in writing: SwarmUI verification. The manager decided this on the user's delegation, for the same reason as Hy4 Flash: the released checkpoints cannot load on this machine, so the evidence is tiny-config only.
  - Device tiny parity (PR #1305): 4 of 4 facts pass at `b671bebea` (CUDA on an RTX 3060, Vulkan on an RTX 4090; see the PARITY row). FP8 forward parity on CPU: the tiny block-scaled checkpoint (`tests/HartsyInference.LLM.Tests/Fixtures/Glm5Next/tiny_fp8`, PR #1347) matches transformers on its dequantized weights at 4.158e-5. FP8 forward on CUDA and Vulkan: prefill passes on the RTX 3060 (see the PARITY row). Pending: image and scientific input on the Text path (the parts match their references; the splice is open).
  `Glm5NextModel` runs the text decoder on the host over `IBackend` ops: 34 Kimi Delta Attention layers and 11 NoPE MLA layers with the compressed-pool indexer (`Glm5NextKpoolIndexer`), mHC (`HyperConnectionConfig.GlmFlash`), 3 dense then clamped-SwiGLU sigmoid MoE layers, the stream mean and the LM head.
  The Text path loads it through `Glm5NextTextModel` (real `chat_template.jinja` through the engine Jinja engine with `hfWhitespace`, tokenizer from `tokenizer.json`) on one device; FP8 weights read through `BlockFp8CheckpointWeights`. Evidence is tiny-config only, rows in `PARITY_VERIFICATION.md`: decoder, vision tower, template, projectors against transformers `glm5_next` at 52bac5d0 and upstream `modeling_projector.py`.
  Paths, as run: CPU, CUDA and Vulkan tiny runs, see the device row in `PARITY_VERIFICATION.md`. Quant: projection and expert FP8 weights stay packed with their 128x128 `weight_scale_inv` grid on `QuantInfo` and run through `IBackend.Fp8BlockLinear`; only callers that need F32 (vectors, embedding rows) decode through `ProjectionOps.EnsureF32`. `Glm5NextFp8ReaderTests` covers the reader; `Glm5NextFp8ParityTests` (PR #1347) covers the forward on CPU.
  Host loops (**OPEN**): the token embedding gather (`Glm5NextModel.Embed`, one `SliceRows` per token) and the compressed-pool indexer (`Glm5NextKpoolIndexer.Select`, documented as the host reference), both as host loops over F32 arrays. The mHC stream expand and read-out mean in `Glm5NextModel.ForwardHidden` now run as the `HcPostMix` and `HcPreMix` backend ops (PR #1319), but the stream itself is still a host `float[]` between ops.
  Not done: `reasoning_effort` (the template renders its default `max`), tool-call output parsing, any memory guard, expert offload placement. The scientific encoders (CHGNet, ESM-2, REVE, ProteinMPNN and others) are not shipped by Sage and are not ported. Architecture notes and key-layout traps: `docs/Research/SAGE_S21_FLASH_ARCHITECTURE.md`.
  A real run would need the FP8 repo (328 GB) on fast storage, at least 384 GB of host RAM to keep it mapped, and a 24 GB card for the resident part, plus your approval of the download.
- [ ] ERNIE-5.5-Flash-Base (`ernie-5.5-flash-base`, 288 GB FP8, `model_type` `ernie5_5_moe`): structural. Real-weight run plan and open items: `docs/Checklists/ERNIE55_REAL_WEIGHTS.md`. `Ernie5Model` runs the whole
  forward on the CPU, CUDA or Vulkan backend (every op goes through `IBackend`; the residual stream and layer glue are host arrays, so each op round-trips). FP8 linears stay E4M3 with their 128x128 F32 `weight_scale_inv` grid on the weight and run `Fp8BlockLinear` on every backend (`Fp8BlockDispatch`); MoE experts run per expert through the same linear. With `ResidentWeights` on a GPU the load preloads every layer's per-token weights (7.6 GB on the real checkpoint); routed experts stay mapped on the host and upload per call, or, opt-in, run through a device expert cache (`ExpertOffloadSetup.AttachDeviceOnly`, used only by `Ernie5RealCheckpointTests` with `ERNIE_REAL_EXPERT_CACHE=1`; no service attaches it). The CPU decodes each FP8 weight into a transient F32 copy per call. Real checkpoint on CUDA (RTX 4090, 24 GB): every decoder layer's residual stream matches a CPU torch reference at cosine >= 0.999 for a 5-token prefill (`tools/ernie5-reference`), and at every position of 8 decode steps after it (13 positions, the same final argmax); a 2,308-position input (compressor and indexer selection) matches through layer 6 at every position and in the final argmax, with 22 single positions after one MoE routing near tie at layer 7 below cosine 0.999; TF32 production precision passes the 13-position parity; MTP is not compared. `Ernie5ModelGpuParityTests` checks the synthetic FP8 and F32 checkpoints' logits against the CPU on CUDA and Vulkan, and `Ernie5Fp8ReferenceTests` checks the FP8 path against its dequantized F32 twin. It covers all layers (37 HCA + 6 DSA layers, mHC, SiTU dense and latent MoE, multimax head) and maps every
  key of the real index. With `Ernie5LoadOptions.Mtp` it also runs MTP layer 43 (`Ernie5Model.MtpForward` / `MtpHidden`: e/h
  projections, a DSA + latent-MoE block under mHC, its own hc head and `shared_head.norm`, the shared LM head); otherwise its keys
  are skipped. The Text path loads it through `Ernie5TextModel` (tokenizer, chat template, `Ernie5GenerationModel`
  adapter) without MTP, on the one device the request names: resident with the dense preload on a GPU, streamed on the CPU. A split over
  two or more devices or a tensor-parallel degree above 1 is refused. Scheduler rounds take the device gate. The base checkpoint ships no
  `chat_template.jinja`; Baidu serves it through `/v1/completions` with a raw prompt, so the Text path prompts it as plain text
  (`RawCompletionTemplate`, messages joined by a blank line) wrapped in the special ids its `tokenizer.json` post-processor adds
  (`<|ERNIE_MASK|>`, id 2, first), the ids `tokenizer(prompt)` gives. Tools and the thinking toggle have no slot there and are ignored, as with
  any template without one. Its tokenizer matches the Hugging Face `tokenizers` library on 12 inputs (`Real_CompletionPrompt_MatchesTheHfTokenizer`
  with `tests/python-reference/dump_ernie55_tokenizer_cases.py`), including the `\p{Nd}{3}+` digit grouping that `OnigurumaPattern` rewrites
  for .NET. Real generation through the Text service on CUDA (RTX 4090, 24 GB; `Real_TextService_GeneratesFromAPlainPrompt`, greedy, 16
  tokens): "Large language models are" continues as " a type of artificial intelligence that can generate human-like text. They are trained on".
  Timings, the decode profile and the run record are in `ERNIE55_REAL_WEIGHTS.md`; with the routed-expert prefetch, decode on a
  4090 reading the checkpoint from a network volume is bound by that volume's read speed. Missing: MTP speculative decoding in the Text
  path (draft, verify, MTP cache rollback), MTP parity on real weights, parity beyond 2,308 tokens, and a host or device memory guard. Reference code is in `baidu/vLLM-ERNIE` (`src/vllm_ernie/models/ernie5_5/`). License excludes
  the EU, UK and South Korea.
- [ ] Ergo (`ergo`; Amazon, 1.1T-parameter MoE with sliding-window and NoPE global attention, `model_type` `ergo`; MXFP4 repo `Amazon-FMR/Ergo` @ `746d7568`): `Structural`, not CLI-drivable, no download offered. Status ladder, each rung its own claim: architecture implemented (ungated ReLU² experts, per-expert and shared-expert output norms, sandwich norms with learned residual gates, per-head QK norm, interleaved RoPE, sigmoid routing with `sum + 1e-20`); tiny-checkpoint parity against transformers at the pinned commit on CPU (largest difference 5e-6; negative controls move the logits by 7e-2 to 4e0), CUDA (3e-6 to 4e-6 from the CPU) and Vulkan (3e-6 to 4e-6); real MXFP4 weights read for three layers only (layers 0, 1 and 3: dense, sliding MoE, global NoPE MoE; CPU 1.5e-5 to 5e-5 against largest values of 17 to 50, CUDA layer 1 1.1e-2) and the packing confirmed byte for byte against the BF16 repo; hosting on the Text path with a byte-weighted layer-split planner, fit check and admission, covered by unit tests and a CPU end-to-end run on the tiny checkpoint. **Not run:** the full 64-layer stack on any hardware, any real multi-GPU placement, the real embedding and head, HTTP serving, throughput; expert cache, tensor parallel and expert parallel are not built. **Refused by name:** LoRA (none exist), GGUF (no upstream converter), image input, `Amazon-FMR/Ergo-mxfp8`, `Amazon-FMR/Ergo-dspark` (no speculative-decoding throughput is claimed for the base model), tensor parallelism, layer splits off CUDA, the 2.2 TB BF16 repo at real size. Architecture, key map, precision contract, licence (Amazon Ergo Open-Weights License: free including commercial use under its Acceptable Use Policy; a model-as-a-service business above US$20M revenue needs a separate agreement) and the real-weight evidence: [ERGO_ARCHITECTURE.md](../Research/ERGO_ARCHITECTURE.md). References: `tools/ergo-reference/`. Next: a rented multi-GPU run (about 622 GB of device memory; five 141 GB cards or four 180 GB cards fit by the planner) with `reference_stack.py` and `compare.py`.
- [ ] Hy4 Flash (`hy4-flash`, `hy4-flash-fp8`, `hy4-flash-base`; Tencent, 220B MoE with 12B active, `model_type` `hy_v4_flash`, text and image input): config reader, key map and a host-reference text forward (`Hy4FlashModel`: iHC, indexed and sliding gated MLA, latent MoE, Engram, head), matched stage by stage to the HF classes on a tiny random config (see PARITY_VERIFICATION). `Hy4FlashConfig` and `Hy4FlashWeightMap` check every key,
  shape and FP8 scale grid of the three real header inventories (`Hy4FlashWeightMapTests`, headers only). Text path wired (host reference loader, catalog rows hy4-flash, -fp8, -base; refused above 1 GiB of weights). Thinking: enable_thinking false, or a reasoning effort of 50 or less, selects no_think. Image chat through the service on the tiny checkpoint: an image request runs the expanded prompt (`EncodeWithImages`), the vision tower and the model's image prefill (`Hy4FlashVisionGenerator`, `RunHy4Vision`); the prefill matches the HF dump at 3.3e-7, and the route runs end to end in a test. The released checkpoint is refused by size. Reasoning split: the Hy4 think markers (`<think:opensource>`, `</think:opensource>`) are read on the text and image routes; the route's split helper (`TextService.SplitVisionReasoning` with the Hy4 markers) is tested on its own (`SplitVisionReasoning_SplitsOnTheHy4Markers`); a live reasoning reply through the route is not run, because the random tiny checkpoint never writes the close marker. Paths: CPU tiny-config parity, yes; CUDA and Vulkan, not built (a CUDA or Vulkan request loads the checkpoint on the CPU with a warning, `TextService.ReplaceWithHostBackend`); quant, BF16 and native FP8 e4m3 with 128x128 block scales, on tiny checkpoints only, no re-quant; LoRA, none (`q_lora_rank` and `kv_lora_rank` are MLA latent widths, not adapters). Architecture, licence (Tencent Hy License 1.0: separate licence for MaaS above US$50M revenue or 100M MAU, no territory limit) and plan:
  [HY4_FLASH_ARCHITECTURE.md](../Research/HY4_FLASH_ARCHITECTURE.md). The reference is an unmerged transformers PR; the HF-class dump script ran in the reference container and its outputs are committed under `tests/python-reference/hy4_flash/data` (see PARITY_VERIFICATION). Bar (policy: huge MoE LLMs, here Hy4 Flash 220B and Sage S2.1 Flash 320B, are verified at tiny-config parity only; a CUDA or Vulkan device path is not required):
  - Required: parity of every component on the tiny config against the HF classes; the catalog entry; status and PARITY rows that match what ran. No host loops on a device route: there is none to check.
  - Waived: real-weight generation and parity (287 GB FP8 and 440 GB BF16 not downloaded); the released tokenizer normaliser (not read); the MTP layer (the drafter's tensors are counted as skipped MTP keys); LoRA (none, see above); a CUDA and Vulkan device path (not built, not required by policy).
  - Open on the tiny bar: none. Decisions (2026-11-26, manager), recorded in writing:
    - SwarmUI: deferred. The released checkpoints are refused by size (host reference, up to 1 GiB), so no SwarmUI instance can run them; only the tiny configs run, and the bar does not require a SwarmUI run for them.
    - CLI: run by model path on the tiny synthetic checkpoint (2026-11-26, the CLI built from engine `082834c19`; this PR changes only a comment and this record): `hartsy text "What is this?" --model-path <tiny dir> -b cpu --max-tokens 4 --temperature 0`, exit 0, `stopped_on length` after 4 tokens (random weights, so the reply text is not meaningful). The catalog rows keep `CliDrivable = false`: a catalog id would refuse the released checkpoint by size, and the CLI cannot run it.
    - A live reasoning reply through the image route is an accepted documented limit: the random tiny checkpoint never writes the close marker; the split helper is tested (`SplitVisionReasoning_SplitsOnTheHy4Markers`).
- [ ] Muse Spark Open on real weights and GPU: graph decode for the gated residual block, CUDA kernels for the quant types
  it widens to F32, then an A/B against llama.cpp CUDA ([details](#muse-spark-open)).

### Tool calling
- Engine plumbing (alpha.220): tool schemas reach the chat template (`tools` in Jinja, Qwen2.5-shaped `# Tools` block in
  the ChatML fallback), messages carry `tool_calls`/`tool_call_id`/`name`, the `<tool_call>` sentinel grammar is armed,
  and an `ITextStreamFilter` installed through `EngineOptions.TextStreamFilterFactory` can emit `NativeToolCall`
  chunks and stop generation as `StopReason.ToolCall`. The engine itself parses nothing; `ForceToolId` is not
  implemented.
- Parsing lives in Engine's opt-in `ToolCalling` namespace (a separate package until alpha.402): `ToolCallParsing.Install(EngineOptions)` plugs a
  per-format parser (Hermes/Qwen, Llama-3, Gemma 4, Mistral) into the seam, `ToolRegistry`/`ToolSchema.FromDelegate`
  describe tools, `ToolLoop` runs dispatch → `TextRole.Tool` → re-run. See [TOOL_CALLING.md](../Research/TOOL_CALLING.md).
  Trap: in every local GGUF the markers (`<tool_call>`, `<|python_tag|>`, `[TOOL_CALLS]`, Gemma's `<|tool_call>` and
  `<|"|>`) are CONTROL/USER_DEFINED tokens, which `GgufTokenizer` treats as special and `PassthroughOutputParser`
  (`includeSpecial:false`) drops from the deltas, so the filter sees only the bare payload; the parser reads that form.
  The same token typing means `JsonVocabText` (built with `Decode`, which skips special ids) never contains the
  `<tool_call>` text, so the armed sentinel grammar does not activate on these checkpoints (found, not fixed here).
- The verbatim Qwen2.5-1.5B and Qwen3-4B `chat_template`s render tools, `tool_calls`, `<tool_response>` and the
  `enable_thinking` stub through `JinjaEngine` (unit fixtures in `JinjaToolsRenderTests`), so neither falls back to
  ChatML for a tool turn. Third-party Qwen2.5 GGUFs differ in one literal (`{"name": …}` vs `{{"name": …}}`); Jinja
  renders each as written, and the Hermes parser reads the doubled form (one outer brace pair removed).
- [ ] End-to-end: a real Qwen3-4B tool turn yields a parsed call once the Tools package supplies the parser.

### CLI catalog
- [ ] Reconcile remaining catalog variants/assets against the recorded CLI pass; rerun only unverified or changed paths.
- [ ] Wire the T5 / seq2seq generation loop in `TextService` (T5 is not reachable via `hartsy text` today).
- [ ] `glm4` still FAIL — root-cause the quantized (Q4_K) precise-retrieval bug (the F32 path is proven correct).

### Qwen3.5 GPU verification (OOM'd the dev box — needs a big-VRAM GPU)
- [ ] `moe-text` (35B-A3B), `moe-vl`, `vl9b`, `kat` tiers unrun.
- [ ] Flip `qwen35moe` to Verified once green on a big-VRAM GPU.

### Testing
- [ ] Refresh checkpoint-specific parity/long-context evidence where it is absent; do not treat old phase counts as a gate.

## Details

Verification evidence, bugs found, and caveats for the rows above. Moved out of the status
tables on 2026-08-06 so the tables stay scannable — no content was dropped.

### Gemma-4

Ported cold from llama.cpp's `src/models/gemma4.cpp` (no local reference model existed) — per-layer embeddings (PLE, Gemma-3n-lineage), per-layer head dim (global 512 vs local/SWA 256 on E2B — the Q/K/V/O weight shapes themselves differ, not just RoPE theta), cross-layer KV-cache sharing (donor-layer formula from llama.cpp's kv-cache `reuse` callback), weightless V RMSNorm, optional per-layer output scale, per-layer FFN width (derived from the loaded weight's own shape, not a config constant — some layers are 2× wider). Found 3 real bugs along the way, none Gemma-4-specific: our GGUF parser silently discarded BOOL-typed arrays (`sliding_window_pattern` is a genuine per-layer array, not a broadcast period — every layer was reading as "global"); our `Linear`'s `Tensor.Shape[0]`=outDim/`Shape[1]`=inDim convention got reversed in my first pass; `tokenizer.ggml.model="gemma4"` wasn't routed to the SentencePiece tokenizer (fell through to generic BPE, dropping the `▁`→space substitution — coherent but "Thecapitalof..."). Also fixed 4 general Jinja chat-template bugs surfaced by Gemma-4's tool-calling template (unary minus, block-form `{% set %}...{% endset %}`, `range()`, `is sequence`). Verified live: coherent, factually correct, properly-spaced multi-sentence generation.

### Nemotron Dory 1.0

Looped normalized-GPT decoder ([architecture](../Research/DORY_ARCHITECTURE.md)): every physical layer is one sublayer
(sliding attention, full attention or gated MLP) joined by the hypersphere interpolation, no norm weights, learned scale
vectors baked at load, and the shared recurrent block re-run with the input block's output re-injected and unit-normed
before every pass. Loaded from llama.cpp's `dory` GGUF (PR #30306, unmerged as of 2026-10-17) through `DoryKeyMapper` and
`LoopedConfigFactory`; `LoopedLanguageModel` is the single-device load path (no layer split, tensor parallelism or
expert offload). The loop count is a per-sequence property (`LoopedSequenceState`): a retained conversation prefix is
reused only by requests with the same count, and a batched decode round groups sequences by count. Gaps:

- Real weights: not run. The HF repo is gated (no `config.json` read) and the swarm box's model rule needs a Hartsy.ai
  repack of the GGUF before it can sit on the RAID.
- The NVFP4 / MXFP8 safetensors derivatives are not loaded (GGUF only).
- No llama.cpp speed comparison yet (no Dory-capable build existed on the box).
- Graph decode and the F16 KV cache are wired but untested on a GPU; eager CPU paths are what the tests cover.

### Muse Spark Open

Text decoder only (`GenericTransformer` with `MoeFeedForward`): weightless embedding norm; sigmoid-gated attention with a
per-head output norm; NoPE full-attention layers; sliding-window RoPE layers; norm-preserving residual gates; and a latent
MoE (256 experts, top-8 sigmoid routing with a selection-only bias, pre/post expert projections, per-expert output norm).
The real checkpoint has not been run: at 816B it needs multi-GPU or expert offload. On CPU it does not fit, because the CPU
backend widens every quant to F32.
Evidence is on synthetic weights ([parity](PARITY_VERIFICATION.md)). Gaps:

- Real weights, and a GPU run against llama.cpp CUDA. Graph decode refuses the gated residual block. CUDA widens Q4_1, Q5_1,
  the IQ and TQ types, Q1_0, Q2_0 and MXFP4 to F32 at load, and its indexed MoE kernels cover Q4_K, Q6_K and Q8_0 only.
- CPU speed, small random model, 4 threads (`llama-bench` pp512/tg128): engine 1.7-1.9k tok/s prefill and 70-75 tok/s
  decode on every quant; llama.cpp 10.8-13.5k prefill, 147 (F32) to 270 (Q8_0) decode. The 202k-row LM head is 11.5 of
  the engine's 15.8 ms per token.
- The engine loads Muse Spark from GGUF only. `MuseSparkHfConfig` and `MuseSparkCheckpointMapper` map HF-format weights as a library
  API, but `HfTextDirectoryLoader` still accepts only DeepSeek-V4.1 and refuses a Muse Spark directory.
- Not wired: the vision and audio towers, the request's numeric `ReasoningEffort` (the template defaults to `xhigh`),
  tensor parallelism (refused), the HF NVFP4 checkpoint format and GGUFs converted from it with ggml's NVFP4 type (40).

### Llama-3.2-Vision-11B (mllama)

✅ **VERIFIED e2e on the 3060** (leafspark Q4_K_M + mmproj-F16, low-VRAM): red circle→"red", blue square→"a blue square with a white outline…". The only splice-free VLM — vision feeds gated cross-attention layers `[3,8,13,18,23,28,33,38]`. `MllamaVisionEncoder` (560px ViT, class embd, pre/post-tile + dual-gated position embeds, 32 local + 8 gated-global, intermediate-concat `[3,7,15,23,30]`→7680→`mm.0`→4096) **reference-validated cos=1.000000 on every stage** (`dump_mllama_vision_ref.py`). Key finding: Ollama's converter **pre-tanh's all gates** (and `1−tanh` for `position_embd.gate`, splitting HF's single gate into two) so the forward multiplies gates directly; MLP names clip-swapped; q/k permute is a no-op (no vision RoPE). `MllamaCrossAttentionLayer` slice-verified (`MllamaCrossAttentionTests`); `MllamaGenerator` (no token splice, `crossStates` threaded through `ForwardEmbeds` every step). Covers the whole mllama family.

### Gemma-4 31B-dense / 26B-A4B-MoE

Same `gemma4` arch/config/forward path as the verified E2B row above — the 26B-A4B variant additionally exercises `ParallelDenseMoeBranch` (routed-expert FFN running IN PARALLEL WITH the dense/"shared" branch, each own pre/post norm, summed — a genuinely different pattern from every other MoE arch here, which fuses a shared expert into the router output instead) and `ComputeRouterLogits`'s separately-normalized router input. Built and compiles; not e2e verified (>12 GB, exceeds the 3060 — per user directive, no local load attempted). Real checkpoint's fused `ffn_gate_up_exps` MoE tensor now handled correctly (2026-07-22, was a `KeyNotFoundException`) — `ffn_down_exps.scale` still unsupported, see the follow-up pass section above.

### Gemma-3-4B-vision

SigLIP + avg-pool/RMSNorm/Linear projector. Tower corr 1.0 vs reference; e2e coherent on simple synthetic shapes. 2 bugs fixed (swapped SigLIP MLP names; relabel-not-transpose). ⚠️ **CLI pass 2026-07-22 (real photo, not a synthetic shape) found a real, still-unresolved FAIL**: `hartsy text -m gemma3-vision -i <bus photo>` consistently hallucinates an unrelated scene despite the vision-tower math independently re-verified as numerically correct (fresh PyTorch parity replay, cosine ≈1.0 every stage). **Follow-up same day**: found + fixed a real bug (image embeddings were erroneously scaled by the √hidden normalizer that should only apply to text tokens, confirmed against HF `transformers` source — ~50.6x overamplification) — re-verified live, hallucination persists with different fabricated content, so a SECOND real gap was identified (this engine's LLM decode attention is unconditionally causal; real Gemma-3 gives image tokens bidirectional attention within their block via a mask this engine has no mechanism for) but not fixed (genuine new engine capability, out of scope). See MODEL_STATUS_LLM.md's "CLI verification evidence" section. Simple-shape tests (red circle, blue square) are apparently not sufficient to catch this; a real-photo regression test is worth adding.

### LLaVA-NeXT (1.6) Vicuna-7B

`LlavaNextEncoder` (new): reuses `SiglipVlmEncoder`'s CLIP tower + `mm.0`/`mm.2` projector unchanged (identical GGUF tensor shapes to LLaVA-1.5) per-tile via composition, adding `LlavaNextImagePreprocessor` (anyres tiling: `select_best_resolution`/`get_patch_output_size`/pad+`divide_to_patches`, base tile + best-fit grid) and `LlavaNextFeatureMerger` (`pack_image_features` port: reshape/permute → unpad → `image_newline` insert → base-first concat). Both new pieces ported from the REAL installed `transformers` source (not memory) since llama.cpp's own LLaVA-NeXT merge is a known-buggy reference (base tile last, no unpad, unused `image_newline`; ggml-org/llama.cpp#8457) — HF's own docstrings in `modeling_llava_next.py` even contradict each other on (H,W) vs (W,H), resolved empirically against `select_best_resolution`'s actual body. Merge/tower numerically validated by feeding identical Python-computed pixels through the C# tower+merge: corr ≥0.99994 on both `unpad_image` branches (portrait bus.png → 2352 tokens/crop-width branch; the same photo rotated 90° → 2340 tokens/crop-height branch — closes the H/W-swap-prone conditional both ways). C#'s own tiling (bilinear, not HF's bicubic — same approximation already accepted for every other family's resize) checked structurally: corr 0.996 vs HF's real image processor, tile count/dims exact, pad-then-normalize order confirmed (`-mean/std` in padded regions, not 0). CLI e2e 2026-07-24 on a real photo: correctly read on-image text ("Cero Emisiones"), bus color, two people crossing. Catalog id `llava16` (`cjpais/llava-v1.6-vicuna-7b-gguf`). ⚠️ **VRAM finding**: the anyres tile grid can push image-token count to 4x+ LLaVA-1.5's (2352 vs 576 for a 2×2 grid), and `FixedKvCache` sizes to `seqLen+maxTokens` with no paging — this OOM'd repeatedly on the 3060's 12GB (recovered via allocator retry, but corrupted the timing); the RTX 3060 comfortably fits LLaVA-1.5 but LLaVA-NeXT needs more headroom (verified clean on the 4090). **Perf pass vs llama.cpp** (same 4090, `llama-cpp-python` 0.3.34 CUDA, `Llava15ChatHandler` — the only handler llama.cpp has for any LLaVA variant): llama.cpp decode 129.35 tok/s / ttft 642ms vs this engine's 100.82 tok/s / 2047ms prefill — BUT llama.cpp's log shows it only encodes ONE 576-token image slice (`clip_image_batch_encode: output embedding shape [4096, 576, 1]`), i.e. its documented merge bug appears to make it skip the anyres grid entirely and process only the base/overview tile, not the 4x-richer 2352-token sequence this engine's (transformers-verified-correct) pipeline produces — so the decode-speed gap partly reflects llama.cpp doing structurally less visual work, not a clean apples-to-apples comparison. Not chased further (would require patching llama.cpp itself to force full anyres, out of scope).

### Qwen2.5-VL-7B

Same `Qwen25VlEncoder` + qwen2 text as the 3B. **Verified e2e on the 3060** (unsloth Q4_K_M + mmproj-F16, low-VRAM): blue→"Blue.", red→"Red." in ~5s. Bring-up fixes: metadata-based Qwen mmproj detection (`clip.projector_type`, not filename) + a CUDA int-overflow in the cast byte-size math that OOM'd the 152k-vocab Q6_K lm_head (`count * SizeInBytes` widened to 64-bit — affected any large-vocab quantized head). CLI-reverified 2026-07-22 on the 4090 against a real photo — best result of the whole VLM CLI pass, correctly read on-image text ("cero emisiones").

### Llama-3.2-Vision-11B (mllama) (2)

See build-defer table above for the original engine-internal verification (red circle→"red" etc). CLI-reverified 2026-07-22 against a real photo: PARTIAL — correctly identifies the broad scene (bus, street, people, trees) but gets the bus color wrong and doesn't reliably stop at content end (free-runs into a hallucinated follow-up turn past a normal token budget; confirmed the eos token IS registered in StopIds, so this is model behavior, not a stop-token wiring bug — a lower `--max-tokens` truncates cleanly).

### Qwen3.5 dense

`Qwen35Model` (new `HartsyInference.LLM.Ssm.ISsmModel`, not `GenericTransformer` — mixes TWO attention mechanisms per model, not pure-recurrent like the rows above). Every 4th layer (`full_attention_interval`) is regular GQA + partial RoPE + KV cache (Qwen3-style QK-norm, plus a fused query+gate projection unique to this arch — query and a sigmoid gate share one projection, de-interleaved per head); the rest are Gated DeltaNet: causal Conv1d over a fused QKV projection, per-head L2-norm on Q/K, then a sequential delta-rule recurrence (`S_t=α_t·S_{t-1}+β_t(v_t−S_{t-1}k_t)k_t^T`, `o_t=S_t·q_t`) → gated RMSNorm(o, silu(z)) → out_proj. Ported cold from llama.cpp's `src/models/{qwen35.cpp, delta-net-base.cpp}` (no local reference model existed). Text-only M-RoPE degenerates to ordinary partial-rotary RoPE (every section gets the same position when there's no multimodal input) — no M-RoPE machinery built. **Real bug found and fixed via live testing**: missed the `q *= 1/√S_k` scale llama.cpp applies right before the recurrence (present in the reference, easy to miss reading it once) — produced word-salad, not a crash; fixing it flipped straight to coherent, factually correct, grammatically clean output. Verified live: 0.8B, ~100 tokens, stable. 2B/4B/9B share the identical code path, untested (same-tier VRAM as tested, likely fine, just not run). `qwen35moe` (the 35B-A3B/122B-A10B/397B-A17B MoE tier) **is now implemented (2026-07-27)**: same hybrid GDN/full-attn trunk, every trunk layer gets a `MoeFeedForward` (256 experts, top-8, softmax + top-k renorm) + a sigmoid-gated shared expert; stacked `ffn_*_exps` stay quantized and are split into per-expert views; MTP/NextN block skipped; device-step + CUDA-graph decode disabled for MoE (`GraphDecodeReady=false`). Compiles + dense/VL regressions pass; 35B real-weight run deferred (OOMs the dev box). **Vision (2026-07-27): Qwen3.5/3.6-VL now works** — `Qwen3VlEncoder` (`v.blk.N.attn_qkv` fused-split, LayerNorm, GELU, full attention, 2D-RoPE, learned `v.position_embd` bilinear-interpolated, `mm.0/mm.2` merger) + `Qwen35VlGenerator` (embeds-in prefill via new `Qwen35Model.ForwardEmbedsLastLogits`/`EmbedLookup`) drove an accurate OCR/VQA caption of `bus.png` on Qwen3.5-0.8B-Q4_K_M + its `mmproj-F16.gguf`. Loader fix: `clip`→`PassthroughKeyMapper` (fused `attn_qkv` was making `PhiKeyMapper` steal the mmproj). Deepstack-free (this mmproj has no deepstack tensors); text-side spatial M-RoPE not yet applied (degenerate scalar, as with Qwen2.5-VL).
