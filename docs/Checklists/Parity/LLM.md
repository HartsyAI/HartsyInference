# Language, vision-language, embeddings and encoders

[Parity index and scope](../PARITY_VERIFICATION.md)

## [Ling-3.3-flash](../../Research/LING_33_FLASH_ARCHITECTURE.md)

🔬 CPU layers

Official FP8 release dc830a57, F32 expansion. All 20,480 values vs pinned PyTorch and FLA, cosine 1.000000 to six places and max absolute error 1.20e-7 or less for both five-token prefill and cached 4 + 1 at layer 0. Layer 4 router matched 104/104 IDs and the first-row FFN matched within 4.08e-10.

Layer 7 attention matched within 4.77e-6 with the released and reduced budgets. Official Jinja prompt IDs match Python with thinking on/off. BOS 156891 through 72 layers with the 544 selected experts matched token 2, top ten IDs and all 157,184 logits within 1.24e-5. Full-checkpoint chat unverified.

## Native LLM decoders

✅ (`GenericTransformer`)

Verified e2e on 3060: Llama1/2/3.x, Mistral, TinyLlama, SmolLM, Yi, Qwen2/2.5/3, Gemma-2/3, Phi-3.5/4-mini, StableLM-2, Granite-3, Command-R7B, OLMoE, Granite-MoE. Config-driven (preset + key-map).

## VLMs

✅ (Gemma-3, SmolVLM2, LLaVA, Qwen2.5-VL 3B+7B)

Vision towers reference-validated **corr=1.0** (per-stage torch dumps) + e2e correct. `SiglipVlmEncoder` (SigLIP/CLIP) + `Qwen25VlEncoder`. Qwen2.5-VL-7B verified e2e (blue→Blue, red→Red); caught + fixed a CUDA cast int-overflow on large-vocab quantized heads.

## Llama-3.2-Vision-11B

✅ (mllama)

The splice-free VLM (vision → gated cross-attention layers). `MllamaVisionEncoder` **cos=1.000000 every stage** (`dump_mllama_vision_ref.py`: seq/blk0/postln/cat/embeds); `MllamaCrossAttentionLayer` slice-verified. e2e on 3060: red circle→"red", blue square→"a blue square with a white outline…".

Ollama-converter gate quirk decoded (gates pre-tanh'd; `position_embd.gate`=1−tanh).

## Qwen3-VL dense chat

(`Qwen3VlChatModel`, generic; Duo's Intent base) ✅ CPU

2026-12-04, against transformers 4.57.1 `Qwen3VLForConditionalGeneration` (torch 2.6.0, CPU F32).

Tiny random model (untied head, deepstack, interleaved M-RoPE, image + two-block video): positions exact, prefill logits 5–6e-7, captured `hidden_states[k]` 3–5e-7, 8 greedy steps 3–7e-7 with identical tokens, vision tower and deepstack 3–5e-7, processor 0–4e-8 (`dump_qwen3_vl_tiny.py`, committed fixture).

Real weights: Qwen3-VL-4B (`qwen3vl_4b_bf16.safetensors`, tied head, Instruct config) with a 256×256 image and a 4-frame 2 fps video, prompt ids identical to the processor's, 30 greedy tokens identical to `generate` (to the end-of-turn token), step logits ≤ 8.9e-6, `hidden_states[24]` 8.4e-7 (`dump_qwen3_vl_real_greedy.py`, `Qwen3VlChatModelRealWeightsTests`, env `HARTSY_QWEN3VL_META`/`_WEIGHTS`/`_REFERENCE`).

Re-quantized at load (Duo Intent fit, B8, 2026-12-04, PR #1618 head `14168acf7`, CPU, Windows PC, tiny random models, `Qwen3VlQuantizedLoadTests`), against the engine's own BF16 load, not transformers: prefill-logit relRMS Q8_0 4.9e-3 to 1.5e-2, Q6_K 2.2e-2, Q5_K 3.7e-2, Q4_K 8.1e-2, greedy tokens equal over 16 steps; a two-stage CPU layer split equal to one backend bit for bit ([details](../../Research/DUO_V1_WEIGHTS.md#intent)).

**Not verified:** CUDA/Vulkan, an untied head on real weights, pre-quantized (FP8, NF4, GGUF) checkpoints (the re-quantized load converts a plain float checkpoint only and refuses the others), the re-quantized load against BF16 or transformers on real weights (it has run on the 32B Duo Intent at Q6_K and Q4_K on CUDA with no reference: Engine checks, JOB I1), resizing (engine bilinear, transformers bicubic: both checks use sizes the processors keep).

## Embeddings

✅ (bge-small CLS, all-MiniLM mean)

`BertEmbeddingModel`, **cosine=1.000000** vs HF transformers. Quant decode Q8/Q5/Q4/Q3 all >0.99 vs F32.

## T5 / UMT5 / Pile-T5 (AuraFlow) / BERT / SigLIP / Qwen3-VL vision tower

🔬 Encoder diff tests (`T5EncoderDiff`, `BertModel`, `Siglip`, `Qwen3VlVisionTower`). Pile-T5 shares UMT5 **encoder architecture** but has its **own LLaMA-derived SentencePiece tokenizer** (vocab 32000, `pile_t5xl_spiece.model`) — NOT the t5_xxl/umt5 vocab; using the wrong one silently mistokenizes (see [diagnostics](Diagnostics.md), AuraFlow).

Also attn scale = 1.0 (faithful T5), not 1/√d.

## MOSS-VL-Realtime

🔬 (11B cross-attention VLM)

2026-11-09, real weights, RTX 3060, against numpy transcriptions of `modeling_moss_vl.py` (`dump_moss_vl_{vision,text}.py`, no checkpoint code run) and `transformers`' Qwen2-VL fast processor (`dump_moss_vl_preprocess.py`). Vision tower: safetensors 2.7e-6, GGUF (un-padded qkv) 1.9e-6 on CPU, 5e-4 on Vulkan.

Text layers 0–2: 9.8e-8 CPU F32, 2.9e-5 Vulkan (BF16 cast to F16), 5.0e-3 GGUF Q4_K; cross-layer delta checked separately (gates ~1e-2). Prefill and decode logits ~1e-6, same greedy token. Preprocessing: identical grids, 0.2–0.3% of values one 8-bit level off.

End to end (CLI, Vulkan, GGUF): synthetic red disc and blue square named correctly. Video: a five-frame clip is described as a red circle moving left to right; a stream built in segments matched one forward exactly before alpha.415 and within 1.2e-3 relative after it (alpha.415 changed the cross-attention row ranges).

Live session: frames of the disc with "What color is the circle?" answer "The circle is red." (`MossVlRealtimeTests`).

NF4 and FP8 releases: decoded projections against BF16 9.3% and 2.7% relative RMS (`MossVlQuantCheckpointTests`); the NF4 folder's BF16 layers 0–2 match the reference at 2.9e-5 on Vulkan; both releases name the test image correctly end to end (NF4 as Q4_K, FP8 as Q8_0).

**Not verified:** CUDA (cuBLAS missing here), full BF16 generation (needs ~21 GB), the FP8 release without re-quantization, ffmpeg-backed `--video` and `video_url` (no ffmpeg here).

Env vars: `HARTSY_MOSS_VL_INDEX`, `_GGUF`, `_REF`, `_TEXT_REF`, `_NF4_INDEX`, `_FP8_INDEX`, `_BACKEND`, `_PROFILE`, `_PROFILE_FRAMES`, `_GREEDY`, `_SWEEP_LAYERS`. Tests in `tests/HartsyInference.LLM.Tests/Parity/MossVl*` and `MossVl*Tests`.

## MoE / MLA build-defer

(Mixtral, Qwen3-MoE, DeepSeek-V2-Lite/V3, Kimi) 🚧 Historical coverage before the individual model runs below

Built + slice/unit-tested; e2e pending >12 GB hardware (V2-Lite loads, OOMs at preload).

## Nemotron 3.5 Decision 8B NVFP4

🔬 `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` at `ef1a265d`, `model.safetensors` SHA-256
`a2da22b9…c443`. Three requests (138, 135, 553 tokens) covered five questions, including two
booleans, two- and three-option choices and a three-level score. Inputs included Unicode,
escapes and a null description.

### CPU against the same NVFP4 file

2026-12-15, `NemotronDecisionParityTests`. The reference `tests/python-reference/nemotron_decision_reference.py`
decoded the NVFP4/FP8 weights layerwise in torch 2.6 F32. It transcribed the Ministral-3 block
and YaRN from transformers `modeling_ministral3.py` at `bdc94eee` and prompt/answer logic
from the BF16 release's `decision_utils.py` and `decision_template.jinja` at `23d5cfcf`.

- Engine F32 compute with F16-widened weights. Open 72 s, requests 120/82/342 s.
  Probability differences ≤2.0e-6 and label logits ≤7.5e-4. Best option, level, confidence and
  legend identical. `NemotronDecisionPromptTests` matched every ID from `tokenizer.json`.
- First question hidden-state differences at layers 0/16/33 were 5e-7, 1.9e-4 and 4.4e-5.
  Before #1834, `ProjectionOps.Fusable` dropped FP8 scales during QKV and gate-up fusion
  even for equal scales (first-layer error 5e6). `Fp8ScaledFusionTests` covers refusal when
  any part has an FP8 scale or static `input_scale`.

### Upstream BF16 cross-check

2026-12-16, `hartsy-ref:cpu`, transformers 5.25.1, BF16 repo's `NemotronForDecision` via
`tests/python-reference/nemotron_decision_upstream.py`. Different weights and compute paths limit
this comparison.

- IDs matched on seven requests, including four using `sanitize_control_tokens` before BPE.
  On the three saved requests, upstream BF16 chose the same winners as the transcription.
  Worst probability difference 3.9e-4, others 9.6e-5 to 2.3e-4.
- `NemotronDecodeAgainstBf16Tests` measured relative RMS 8.31% across 139 NVFP4 projections
  and 2.65% across 99 FP8 projections, with no isolated outlier. Simple rounding does not explain
  all values. In layer 0's `down_proj`, 0.5% fell beyond half a step, near zero. Two of 71 BF16
  tensors (layer norms) differed by ≤3.1e-5.

### RTX 3060 and HTTP

2026-12-16, CUDA SM 8.6, same three requests against the CPU transcription.

| Route | Probability error | Timing and memory |
| --- | --- | --- |
| `ForResidentNvfp4`, 139 packed groups unpacked per GEMM, zero native | 4.0e-6 / 1.1e-6 / 2.4e-5 | Open plus first read 90 s, including 59 s first read with lazy uploads. Warm 135/553 tokens 6.7/1.7 s. Whole card 10,117 MiB peak from ~1,634 MiB baseline (~8.5 GB model). |
| Previous `ForNvfp4Consumer` FP8 fold | Worst 8.5e-5 | 3.8–9 s, 11,033 MiB. Retired. |

At `1cd9e7366`, `Decide_OnCuda` reproduced the packed errors with test-host working set
6.99 GB and card peak 9.15 GB (0.58 GB baseline). The table gives `POST /v1/systemone` timings in seconds.

| Read | Cold | Warm |
| --- | ---: | ---: |
| No UL | 6.00 | 0.33 |
| Choice, 135 tokens | 1.56 | 0.33 |
| Three scores | 1.10 | 1.05 |
| 2,930 tokens | 32.4 | 32.4 |

Cancelling after 2 s returned 499. The next request took 0.54 s. Duplicate JSON keys return
400 to prevent Python and .NET parsing different prompts. Clef still accepts them
(`SystemOneRepeatedKeyRouteTests`).

### Server rerun and remaining limits

2026-12-16, `1cd9e7366`, same release, catalog model and tokenizer SHA-256 matched,
`HARTSY_REQUIRE_REAL_WEIGHTS=1`, no skips.

| Backend and test | Time | Absolute differences |
| --- | ---: | --- |
| CPU `Decide_MatchesTheReferenceAnswersOnTheSavedRequests` | 3m52s | Probability 2.02e-6 (`score_mixed`), 3.1e-7 on the other two |
| CPU `Score_MatchesTheReferenceLabelLogitsOnTheSavedIds` | 4m31s | Logits 7.49e-4 (`score_mixed/urgency`), 1.99e-4 (spam), 2.37e-4 (topic) |
| RTX 4090 CUDA `Decide_OnCuda` | 6 s | Worst probability 6.46e-6 (`noul_urgent`) |

CPU tests used peak **system** RAM 25.1/28.1 GiB (`free` every 5 s), ≥36.0 GiB available,
swap growth ≤8 MiB. Process peak and 4090 VRAM were unmeasured.

`DecisionService` widens on CPU and keeps packed weights on devices. All three FP8-scaled
projection sets use `SkipNativeFp8Gemm`. These results exclude calibrated `input_scale` activation
quantization, native FP8 on SM 8.9+, Blackwell native NVFP4, upstream's own NVFP4 class run,
Vulkan, batched requests and reads over 16,384 tokens.

## Inkling 2 Mini

2026-12-31, Windows, Intel Core i7-9700K CPU. [Formats and pins](../../Research/INKLING2_MINI.md).

- Real IQ4_NL GGUF metadata and the official tokenizer JSON matched the expected thinking-on and thinking-off
  prompt IDs for `Hello!` in `Inkling2ChatTests`. The GGUF check reads the header without loading weights.
- A separate .NET 10 consumer restored the local Engine package `2.0.0-alpha.578.inkling2.1`. On the real GGUF
  header, `BuildTokenizer`, `BuildTemplate` and `Encode` matched all 17 IDs with thinking on and all 15 with it off.
  The package also generated three tokens from the tiny GGUF through `ITextService`.
- `Inkling2ParityTests` uses `dump_inkling2_tiny.py` and Transformers 5.27.1, PyTorch 2.6.0 CPU F32.
  The 8-layer model runs its four core layers three times. All 348 logits for 12 tokens match to absolute
  error below 5e-5 with chunk sizes 12, 5 and 1. The test crosses the four-token window, three-token
  relative extent and log-scale floor. `Inkling2HfParityTests` matches the same logits from the corresponding
  246-tensor native layout. A 96-token test compares chunked prefill and an embedding override. Other tests
  cover a rejected draft, cancellation and retry on a continued sequence.
- `Inkling2VisionParityTests` uses `dump_inkling2_vision.py` with the same reference versions. A 5×3 input
  padded to 8×4 produces two features of width four. Absolute tolerances are 2e-5 for the tiny native
  BF16 and GGUF F32/F16/BF16 cases and 0.02 with Q8_0 on the first projector matrix.
- `Inkling2DsparkTests` checks proposals from synthetic HF and GGUF drafts against NumPy F64 token IDs
  after context injection, suffix rejection, replay and partial blocks. No speedup has been measured.
- CLI CPU smoke used the tiny GGUF, synthetic projector and two images. Interleaved and repeated image
  inputs each yielded nine prompt tokens and two completion tokens. A missing projector refused the image.
- Local HTTP `/v1/chat/completions` returned 200 with the same nine prompt and two completion tokens
  for ordinary and streaming requests containing two images and effort 0.42. The stream ended with `[DONE]`.
  These synthetic runs check request handling and token accounting only.
- For a full-dimension layout check, the CLI ran CPU prefill and one decode step with sparse, zero-filled
  tensor payloads behind the published IQ4_NL and native model headers. The native test set quantization
  denominators to one and included one RGB pixel. These runs check shape, loader and indexing compatibility.
- The published IQ4_NL target and Q8_0 projector ran on a single RTX 3060 12 GiB. Against llama.cpp
  b13876 (6ea86e841), two greedy runs matched all 27 arithmetic prompt IDs and all 33 completion IDs
  through the final message boundary. Both answered `42` for 19 plus 23 and `Blue red` for two interleaved
  images (160×120 blue, 120×120 red), with natural stops. Main reproduced the Jinja float and ChatML errors.
  The baseline replay verifies the tokenizer. Its wall time cannot measure generation speed.
- Nine HTTP cases covered a copy request with and without prompt lookup, streamed reasoning, decimal
  effort, Chinese and Spanish answers, a single image, ordered images, a streamed tool call and the
  tool result. The copy answers agreed, but completion lengths differed (101 and 109 tokens).
- In an isolated SwarmUI 0.9.8.4 with LLMAssistant 2.0.0-alpha.2 and the .NET 8 build, the chat
  WebSocket returned `HELLO` without reasoning when disabled, streamed reasoning and `221` for 17 × 13,
  and answered `red, blue` for the two halves of an uploaded image. With separate green and red uploads,
  the first response used hexadecimal color names (`#00FF00, #FF0000`) and missed a word-only assertion.
  With the 16 local tools offered, the model called `swarm_docs` once and returned `Basic Usage.md` after
  receiving the result. This two-round test took 2,027 seconds before CUDA attention acceleration.
- With the [Unsloth Q8_0 draft](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf),
  two speculative runs matched the same 16 greedy llama.cpp token IDs for a 32-token counting prompt.
  The draft was slower than ordinary generation for that prompt.
- `Inkling2QuantFileTests` checks packed down projections through GGUF loading, prefill and cached
  decode against their F32 expansion for all 26 registered codecs. The CUDA run included mixed
  Q4_K/Q4_1 layers. The largest absolute error across these synthetic files was 0.005612.
  Other full-size publisher quants, native weights and the maximum context remain untested.
  Set `HARTSY_INKLING2_WEIGHTS` to the full GGUF or native directory for the guarded CPU prefill and decode test.

## Nemotron Dory looped decoder

🔬 (2026-10-17, CPU, synthetic weights)

**Matches a scalar double-precision reference of the model on synthetic weights; not verified on the real checkpoint.** `LoopedReference` (tests, written from vLLM's `dory.py` and llama.cpp's `dory.cpp`, no engine ops) against `LoopedTransformer` on a 6-layer fixture (hidden 16, 2 heads over 1 KV head, head 8, window 3, two RoPE bases): one-shot prefill of 7 tokens in both cache modes, prefill-then-three-decodes in both modes with the reference fed the same chunks, within 5e-4 on every logit (`LoopedTransformerTests`).

Invariants: per-loop is chunk-invariant and last-loop is not; one chunk cannot tell the modes apart; batched decode equals single decode; mixed loop counts in one batch equal their solo decodes; the pipeline's greedy and prompt-lookup speculative outputs agree and match a direct greedy loop.

Not done: real weights, GPU, graph decode, a llama.cpp comparison.

## Qwen4-35B-A3B on CUDA: tiny fixtures, packed Q8_0, and the real Q4_K_M load

🔬 (2026-12-04, RTX 3060, `hartsy/qwen4-cuda`, stacked on #1619)

`Qwen4CudaParityTests` (4) and `Qwen4PackedQ8Tests` (1) pass on the 3060 (GPU lane, `Category=GpuIntegration`). Tiny F32 logits and residual streams match transformers within 1e-3.

The tiny model with every matrix packed as Q8_0 matches the F32 CPU engine: relRMS 0.0134 (bound 0.03); one top-1 flip at a 3.4e-4 F32 margin, inside a 1e-3 tie band added after the run and flagged for review.

**Real weights (ggml-org Q4_K_M, three shards, this PC's 3060, 2026-12-04, probe removed):** 31,002 matrices stay packed and 140 are F32; weights load in 13.5 s; an 8-token full-recompute forward (ids 1 to 8) takes 91.2 s and returns finite logits (last-position argmax 198); the sampled VRAM peak is 2,052 MiB with 1,393 MiB already in use by other processes (3 s sampling, so not a true peak).

Routed experts are released after each use. **Not run:** comparison of real-weight logits against a reference; tokens per second (the forward recomputes the whole sequence; no KV or delta state on the device); prefill against decode; the PLE projections and the router on the device; the all-GPU 4090 run (needs the user's yes in the GPU test session); a run under RAM pressure; Vulkan; vision.

## SenseNova-Loop-9B Loop + mHC trunk

🔬 The CPU Hugging Face (HF) port matched the upstream F32 reference on one real 95-token
prompt. The service takes GGUF. Q8_0 was near the reference's BF16 rounding floor on this
prompt. Q4_K_M had larger errors. See [decode](#sensenova-decode-and-coverage),
[synthetic checks](#sensenova-tiny-fixtures) and [CLI runs](#sensenova-cli-and-image-checks).

### SenseNova real checkpoint and reference

2026-12-03, `tools/sensenova_loop/real_checkpoint_reference.py`. Verified SHA-256 of all 11
BF16 shards of `sensenova/SenseNova-Loop-9B` at `3cc220e` against the Hub listing.
The checkpoint's `modeling_sensenova_loop.py` ran on CPU with transformers 5.18.0 and
torch 2.11.0. A meta-device build loaded and dropped one layer per execution (56 reads),
sliced embedding rows and chunked `lm_head`. Passes used stored BF16 and widened F32.

The input was a chat turn about tides with a two-sentence passage and question, thinking off.
HF `fix_mistral_regex` removed a warning without changing IDs. `SenseNovaLoopRealCheckpointTests`
fed reference IDs and compared all 95 positions. Reference tensors and JSON are outside git.
Numbers were recorded in the PR.

- **HF CPU**, Debug, 12 min. `SENSENOVA_LOOP_HF_DIR` points to the release.
  `Qwen35Model.FromHuggingFace` mapped and widened shards with the Loop plan.
  `HuggingFaceBf16_OnCpu_AgreesWithTheLayerwiseTorchReference` exercises this test-only route.
- **GGUF CUDA**, Debug, RTX 3060, default TF32, `Qwen35Model.Load` and `PreloadWeights`.
  `sensenova/SenseNova-Loop-9B-GGUF` at `b489b15c`, `SenseNova-Loop-9B-Q8_0.gguf`
  SHA-256 `0db6188d…` and Q4_K_M `5528b06c…`. Q8_0 exceeded the Windows process budget on
  the 12 GiB card and used system memory. This run provides numerical evidence only.

### SenseNova layerwise results

Hidden (final norm) and logits are relative RMS. Top-1 counts matches across 95 positions.
Top-10 is overlap out of ten at the final position.

| Run vs upstream | Hidden | Logits | Top-1 | Mean KL | Worst KL | Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream BF16 vs F32 | 0.0240 | 0.0128 | 93 | 6.0e-4 | 1.0e-2 | 10 |
| HF CPU vs F32 | 1.7e-6 | 9.5e-7 | 95 | 4.6e-12 | 8.7e-11 | 10 |
| Q8_0 vs F32 | 0.0216 | 0.0119 | 94 | 3.2e-4 | 6.2e-3 | 10 |
| Q8_0 vs BF16 | 0.0332 | 0.0178 | 94 | 1.1e-3 | 2.5e-2 | 10 |
| Q4_K_M vs F32 | 0.235 | 0.124 | 86 | 0.058 | 0.77 | 9 |
| Q4_K_M vs BF16 | 0.237 | 0.125 | 88 | 0.057 | 0.78 | 9 |

HF CPU versus BF16 mean KL was 6.0e-4. Q4_K_M matched final F32 top-1 (token 760).
`Qwen35Model.SlotTap` compared each slot, including residual streams inside mHC.
Relative RMS against F32 from slot 0 to 54 rose from 2.7e-7 to 1.7e-6 for HF, 0.0037 to
0.0214 for Q8_0 and 0.048 to 0.228 for Q4_K_M. No jump at loop entry (4), second visit (28)
or mHC exit. The smooth rise is consistent with quantization in the 4.85-bit file.
GGUF covered value-head un-tiling, aliasing, fused splits, trained routers, YaRN and M-RoPE.

### SenseNova decode and coverage

2026-12-03, RTX 3060, `f462081fe`. Prefill 71 tokens, then 24 teacher-forced one-token
device steps carrying per-slot KV and recurrent state. KL and top-1 use the F32 reference.
Logit relative RMS compares stepped rows with the same model's prefill.

| GGUF | Mean KL (step / prefill) | Worst step KL | Step top-1 | Logit relative RMS |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 0.054 / 0.058 | 0.84 | 22/24 | 0.0165 |
| Q8_0 | 6.5e-4 / 3.2e-4 | 6.0e-3 | 24/24 | 0.0189 |

The full-prompt assertions (last top-1 match, mean KL <0.5) are provisional. No second prompt,
long context, HF CPU stepping, generated-text comparison with upstream, image reference comparison
or real Vulkan logits. `HuggingFaceBf16_OnCuda_AgreesWithTheLayerwiseTorchReference` needs a
24 GB card and was not run. No llama.cpp fork speed or VRAM comparison. The server lacked the binary.

Using saved IDs bypassed the `qwen35` paragraph-break bug fixed in #1565
([tokenizer](#qwen35-family-gguf-tokenizer)). #1566 removed a 4 GB F32 embedding table copy
by dequantizing gathered GGUF rows on demand.

### SenseNova tiny fixtures

2026-11-24, CPU F32 synthetic weights with random routers (released routers initialize at zero).
Hidden-state errors below use relative RMS.

- **Upstream torch.** `SenseNovaLoopHuggingFaceParityTests`, committed `Fixtures/SenseNovaLoop`,
  `tools/sensenova_loop/backbone_reference.py`, checkpoint code `3cc220e` in `hartsy-ref:cpu`.
  Torch 2.7.1 and transformers 5.24.0 required a renamed output-class alias. Twelve layers,
  loop and mHC at 4–7, hidden 64, YaRN ×2 over 128, 19 tokens. Error 6.4e-6 (gate 2e-5).
  Upstream prefill plus eight steps differed from full forward by max 2.5e-5. Engine last
  position matched within 2e-4.
- **Independent F64 transcription.** `SenseNovaLoopReference` uses plain loops from checkpoint
  code and transformers 5.18 `modeling_qwen3_5.py` and `_compute_yarn_parameters`.
  `SenseNovaLoopTests` compared `Qwen35Model.FromHuggingFace(..., loop:)` on four layers,
  layers 1–2 twice under mHC, hidden 32, 4 query/2 KV heads, 2 key/4 value linear heads,
  YaRN ×2 over 16. Error 1.4e-6 for four streams and 1.5e-6 for two (gate 1e-5).
  Router and merge errors 6e-8 to 1e-7. Prefill plus steps matched full forward bitwise.
  Transposing `matmul(mix, residual)` as in `HcPostMix` raised error to 1.9e-2 for four
  streams but only 1.5e-4 for two (2×2 doubly stochastic symmetry). Omitting YaRN gave 2.7e-2.
- **GGUF converter.** `SenseNovaLoopGgufTests` independently wrote first-visit storage, fused
  qkv+z and beta+alpha, tiled value heads including conv channels and `ssm_out` columns,
  F32 `hc_*_fn` and YaRN keys from fork source and the Q4_K_M header. HF agreement passed
  the 1e-5 gate. Disabling un-tiling gave 1.1. Q8_0 row moves were byte-exact, with
  `ssm_out` widened to F16.
- **Positions.** `MRopePositions` matched `get_rope_index` exactly on two text tokens,
  vision start, 2×2 placeholders, vision end and three text tokens. `ForwardEmbedsHidden`
  on matching `inputs_embeds` and `position_ids` gave <2e-5.
  `SenseNovaLoopYarnTests` compared `RopeFrequencyBuilder` to `ROPE_INIT_FUNCTIONS["yarn"]`
  at 64 rotary channels, θ 1e7, factor 2, original 262144. Relative error ≤1e-6, scale 1.0693.

### SenseNova tiny quant and device checks

- **CUDA, 2026-11-24.** `SenseNovaLoopGpuTests` (`Category=GpuIntegration`). The original report
  labels the lane RTX 3060 but attributes both F32 measurements to a 4090 at `49af97e05`.
  Against CPU HF, exact GEMMs gave 3.2e-6 (bound 1e-5), default TF32 4.4e-3 (provisional 1e-2).
  Q8_0 GGUF versus the same Q8_0 rows through CUDA HF gave <1e-6. Quantized `ssm_out` widened
  to F16 ran finite. Quantizing only fused qkv/z gave 0.08–0.17 against F32 on this random
  model, so the evidence supports no tight Q8_0 versus F32 gate.
- **CPU, 2026-11-26.** `SenseNovaLoopCpuQuantTests` widened Q8_0 to F32 at load. Finite,
  relative RMS <0.5 against F32.
- **Vulkan, RTX 3060, 2026-11-26.** `SenseNovaLoopVulkanTests` measured F32 relative RMS
  2.6e-6 versus CPU HF (bound 1e-3), Q8_0 device GEMV 0.12 versus F32 (bound 0.5).

### SenseNova CLI and image checks

**All image answers predate #1758 (2026-12-10).** `Qwen3VlEncoder` read the learned grid
side as 34 from the 1152-wide table instead of 48. No rerun recorded. The separate position
and trunk tests exclude the tower's grid. These CLI examples cover coherence only.

- **RTX 3060 CUDA, 2026-11-24.** Debug CLI, Q4_K_M + F16 mmproj at `b489b15c`,
  `--no-thinking`, default sampler, one run each. “Explain in three sentences why the sky
  is blue.” correctly described Rayleigh scattering but missed the requested length.
  “What is in this image? Answer in two sentences.” identified the bus, EMT Madrid,
  “cero emisiones”, two men and building, read M1 as M150 and missed the length limit.
  `bus.png` was untracked (SHA-256 `96f297ce…`, 197,121 bytes). The separate
  [Ultralytics sample](https://ultralytics.com/images/bus.jpg) is 810×1080, SHA-256 `c02019c4…`.
- **RTX 3060 server, 2026-11-26.** `world-viewer-w-held.jpg` (SHA-256 `fc5b0b89…`),
  grid 1×18×30 (540 tokens). Both `text` runs exited 0, stopped and answered in two
  sentences without visible reasoning. Evidence paths relative to `/home/hartsy/evidence/`.

| Build and request | Time / prompt | App / card peak | Observation and evidence |
| --- | --- | --- | --- |
| `f93da9bcf` merged as `15e1c2e20`, PNG re-encode, `--no-thinking` | 54 s / 565 tokens | 8734 / 9029 MiB | Scene matched, pitch and strafe keys swapped. `sensenova-f93da9bcf/3060-png/` |
| `cee7dcf57` (#1325), `--thinking --max-tokens 512` | 46 s / 563 tokens | 8766 / 9061 MiB | Reasoning open true, no think tags, scene matched. `peer-job-an/` |

**Vulkan greedy text, 2026-12-03.** Release CLI `-b vulkan`, Q4_K_M, RTX 3060, sky prompt,
48 new tokens. Output matched CUDA byte for byte. Decode 1.3 versus 17.7 tokens/s.
The head-dimension-256 flash attention warning identified host fallback. Its cost was not profiled.
These CLI runs do not test service loading of GGUF tokenizer and template metadata.

## Qwen3.5-family GGUF tokenizer

🔬 (2026-12-03, CPU, SenseNova-Loop-9B Q4_K_M metadata)

**Matches the Hugging Face tokenizers on a 17-text mixed corpus and on one real chat prompt; found and fixed a wrong pre-tokenizer.** The GGUF's `tokenizer.ggml.pre` is `qwen35`, which the engine did not map (GPT-2 default split, no NFC).

One 95-token chat prompt (a passage plus a question, thinking off) through the GGUF's own embedded chat template and tokenizer gave 96 ids against the reference's 95 (a paragraph break as two newline tokens, 198 198, against one, 271); after mapping `qwen35` to the Qwen3.5 split with NFC, the ids are equal (`SenseNovaLoopRealTokenizerTests`; the reference ids come from the layerwise run in the SenseNova-Loop-9B row).

Corpus (`tools/sensenova_loop/tokenizer_corpus.py`, 17 texts, 326 ids: paragraph breaks, digits, code, CRLF, tabs, CJK, emoji, decomposed accents, Hindi and Thai, chat-template and tool-call markup): the engine equals the Qwen3.5 base `tokenizer.json` (`Qwen/Qwen3.5-0.8B`) on all 17 (`GgufTokenizerCorpusTests`); against the SenseNova-Loop-9B release's own `tokenizer.json` 16 of 17 (its split regex lacks the combining-mark class; the Hindi and Thai text differs; reported, not asserted).

Before the fix the Q4_K_M differed from the reference on that prompt, so the real-weight answers recorded for SenseNova-Loop-9B on 2026-11-24 and 2026-11-26 were generated with the GPT-2 split (their prompts had no paragraph break inside the text, so only digit and punctuation runs could differ; not re-run).

The Qwen3.5-0.8B Q4_K_M header (`unsloth/Qwen3.5-0.8B-GGUF`) also carries `pre = qwen35`, so the Qwen3.5-VL 0.8B text and image answers verified on 2026-07-27 used the same split; not re-run.

The Clef (`bartowski/Cloudflare_clef-GGUF` Q2_K) and Qwen3.5-35B-A3B (`unsloth/Qwen3.5-35B-A3B-GGUF` UD-IQ2_XXS) headers, read by 24 MB range requests, also carry `pre = qwen35`, so those catalog entries take the same split; their answers were not re-run.

The same 0.8B A/B with the image (the world-viewer JPEG, `mmproj-F16.gguf`, CPU, greedy, 60 tokens, two repetitions each) is also byte-identical before and after. Not checked: other GGUF families, and llama.cpp's own ids (the fork's `qwen35` regex was read, not run).

## Muse Spark Open text decoder

🔬 (2026-10-15, CPU, synthetic weights)

**Matches transformers on synthetic weights for every llama.cpp quant type; not verified on the real checkpoint.** (1) Tiny fixture (4 layers, 8 experts top-3, window 6) against `MuseSparkForConditionalGeneration`: prefill, decode across the window and batched decode within 2.1e-5 max |Δ| (`MuseSparkTransformersParityTests`).

(2) Small random model (hidden 256, 4 layers, 16 experts top-4, the real 202k tokenizer; `make_muse_spark_small_gguf.py`), converted and quantized with llama.cpp PR #30616 and an imatrix into 35 files (F32, F16, BF16 and 32 quants).

Each file is checked against transformers running on that file's own dequantized weights (gguf-py; ggml's C dequantizer for Q1_0/Q2_0; `dump_muse_spark_gguf_reference.py`): at most 7.4e-4 over 19 rows, on two variants of the model, one with expert selection pinned by a large bias (`MuseSparkGgufParityTests`, `MUSE_SPARK_SMALL_DIR`).

(3) Against llama.cpp (`llama-debug --save-logits -fa off -ctk f32 -ctv f32`; its default flash attention keeps K/V in F16, which alone puts the F32 file at KL 0.37): KL 1.5e-11 on F32 and 4.8e-6 on F16. On quantized files llama.cpp's CPU matmuls round activations to Q8_0/Q8_K.

On the pinned variant its last-token logits sit 0.7-4.5 from the exact answer (up to 10.1 on the other, where expert choices also flip), against the engine's 2e-5 to 2e-4, with KL 0.01-0.52 between the two.

Rounding the reference's activations the same way (`--llamacpp-activations`) moves it toward llama.cpp on two thirds of the quants (IQ2_M KL 0.24 to 0.033, MXFP4 0.047 to 0.007) but not the rest.

With rounding, a 1e-6 nudge to the embeddings moves this random model's output by up to 2e-2 KL, while the exact forward moves by 1e-9, so a tighter match to llama.cpp's quantized logits is not available here.

(4) All 24 GGUF codecs decode ggml-quantized blocks bit-exactly against ggml's C dequantizer (`GgmlCodecGroundTruthTests`, `dump_ggml_codec_blocks.py`).

(5) Both chat template revisions render byte-identical to transformers (15 cases, `MuseSparkTemplateRenderTests`), and the output parser reads back template-rendered turns (`MuseSparkOutputParserTests`). Not done: real weights, GPU, vision and audio, free-running generation.

## DeepSeek-V3 / Kimi-K2 routing + q-LoRA

🔬 (Phase 8a)

**Slice-verified**: group-limited `noaux_tc` routing (sigmoid + e_score bias + group top-2-sum + routed_scaling) matches an independent HF port (`MoeTests.MoeFeedForward_GroupLimitedRouting_MatchesDeepSeekV3Reference`, maxdiff ≤1e-4); q-LoRA query block matches a host ref (`MlaTests.Mla_QLora_QueryBlock_MatchesReference`).

Full e2e >12 GB.

## GPT-OSS attention sinks

🔬 (Phase 8c)

**Slice-verified**: per-head sink logit (CPU `FlashAttentionKernels` + `flash_attn_f32.cu`, PTX recompiled) matches an explicit `softmax([scores,sink])` reference + the two limits (`FlashAttentionTests.Flash_Sink_MatchesAugmentedSoftmax`). 20B+ e2e deferred.

## Llama-3.2-Vision (mllama) gated cross-attn

🔬 (Phase 8b)

**Slice-verified**: `MllamaCrossAttentionLayer` (Q=text, K/V=vision, bidirectional GQA, q/k RMSNorm, tanh gates, gated residual+FFN) matches a host reference + the tanh(0) no-op identity (`MllamaCrossAttentionTests`). Tiled vision encoder + decode integration + 11B-Q4 CPU e2e still build-defer.

## LFM3-1.7B

(2026-10-31, CPU, real weights) ✅ CPU

**Next-token logits and a 12-token greedy decode match transformers 5.22.1 F32 on the real checkpoint** (`LiquidAI/LFM3-1.7B` `model.safetensors`, sha256 `135922ca…fb4330`, BF16 weights, F32 activations). Prompt `The capital of France is Paris. The capital of Germany is`: the top 8 logits agree to 4 decimals and all 12 greedy tokens (` Berlin. The capital of Japan is Tokyo. The capital of`) are identical.

The tokenizer reproduces the reference ids, and a chat prompt through the engine answers `Paris` (`Lfm3RealWeightTests`, `Integration`+`Slow`, `LFM3_DIR`). Small-model path: `Lfm3ModelTests` against a double-precision host reference with a sliding window, partial RoPE and a carried conv window.

**Not run:** CUDA, Vulkan, quantized weights, packed documents, prompts past 8192 tokens.

## Flint 40B-A2.5B

🔬 (2026-11-01, CPU, tiny model and GGUF header)

**A tiny random Flint matches transformers' own `FlintForCausalLM` through the real GGUF path; the full model has not been run.** `FlintTransformersParityTests`: 8 layers (2 dense, 6 sparse with 8 experts, top-3, sigmoid routing, normalized weights, ungated shared expert), per-head QK norm, learned sinks, a 5-token sliding window crossed by the 12-token prompt, NoPE on full-attention layers; the Hugging Face weights are written as a `flint` GGUF with the release's tensor names and metadata, loaded by the engine, and every position's logits agree to 2e-4 (also prefill then decode).

Turning sinks off, or applying RoPE on full-attention layers, fails it. The official `RecursiveSI/flint-int4-gguf` header (`FlintGgufHeaderTests`): metadata equals `config.json`; six texts and two chat conversations encode to identical ids through transformers; every end-of-generation id is a stop.

Q and K of the real Q4_1 GGUF are in Hugging Face order (row cosine 0.996 against the BF16 checkpoint), so RoPE is split-half. **Not run:** any forward pass of the real weights (26 GB does not fit this machine), CUDA, Vulkan.

## Nanbeige4.3-33B

🔬 (2026-11-01, GGUF header only)

**Header, tokenizer and chat template verified; the model has not been run.** A plain Llama (`LlamaForCausalLM`, 52 layers, hidden 7168, GQA 56/8, rope theta 1.2e8, vocab 166912), so it takes the existing GGUF transformer path. `NanbeigeGgufHeaderTests` read only the first 100 MB of a bartowski quant: the metadata equals the checkpoint's `config.json`; five texts (English, code, Chinese, spacing and tabs, accents and emoji) encode to the ids of the checkpoint's own `tokenizer.json` through transformers 5.22.1; and the GGUF's chat template renders and encodes the same default-system prompt, ending in an open `<think>`, with identical ids.

Two engine bugs found by the comparison are fixed: the SentencePiece tokenizer prefixed text after a special token although the GGUF says `tokenizer.ggml.metaspace.prepend_scheme = first`, and the Jinja engine kept the newline at the end of a template's source.

**Not run:** any forward pass (33B does not fit this machine; the CPU backend widens GGUF weights to F32), CUDA, Vulkan.

## Nanbeige4.3-3B

(2026-12-16, CPU, real weights) ✅ CPU

**Last-row logits and forced 6-token log-probabilities match the checkpoint's own `NanbeigeForCausalLM`** (`modeling_nanbeige.py` at `Nanbeige/Nanbeige4.3-3B` @ `2840e39d`, read first, run with `trust_remote_code` in the `hartsy-ref:cpu` container: transformers 5.25.1, torch 2.7.1 CPU, F32, eager attention, no cache).

Six prompts (five plain, one chat), each prefixed with the begin token as transformers does. Safetensors (BF16 widened to F32): max |logit| difference 4.7e-4, max |log-probability| difference 1.1e-5, top-1 equals the reference on 36/36 forced steps, through the cached decode path.

GGUF Q8_0 (`fe50591c`, sha256 `ce7e36fe…`): max |log-probability| difference 7.3e-2 (quantization), top-1 36/36. Tokenizer: the engine reads `tokenizer.json` (byte-fallback BPE, Metaspace pre-tokenizer) and the chat template to the same ids as transformers' `AutoTokenizer` on all six.

Before this change the Q8_0 GGUF loaded as a plain 22-layer Llama with a heuristic-mapper warning and greedy-decoded `called called called …` for `The capital of France is`; now it decodes ` Paris.\n\nWe need answer user. Need`.

A first GGUF run was 2.1 off in log-probability because the interleaved rope pairing that llama.cpp's converter assumes for this architecture was not applied; `NanbeigeConfigTests` pins it.

Not run: llama.cpp (not on this PC), batched or graph decode (refused for looped stacks), contexts beyond a few dozen tokens, the Q4_K_M file on CPU.

## Spark-X2.6-4B

(2026-11-01, CPU, real weights) ✅ CPU

**Next-token logits and a 12-token greedy decode match an F32 PyTorch script on the real checkpoint** (`XHToken/Spark-X2.6-4B`, 5 shards verified against the Hub LFS sha256s, BF16 weights, F32 activations).

The reference is a script written from the checkpoint's `modeling_spark.py` that reads the weights as data; the repo's own code was not run, so a misreading shared by the script and `SparkModel` would not show. Prompt `The capital of France is Paris. The capital of Germany is`: the top 8 logits agree to 4 decimals and all 12 greedy tokens (` Berlin. The capital of Italy is Rome. The capital of`) are identical.

With `sliding_window` lowered to 4 (logits move by up to 8.0) the top 8 and all 12 tokens still agree. The tokenizer reproduces the reference ids, and a chat prompt through the engine answers `Paris` (`SparkRealWeightTests`, `Integration`+`Slow`, `SPARK_DIR`).

Tiny-model path: `SparkModelTests` against a double-precision host reference. **Not run:** CUDA, Vulkan, quantized weights, prompts past 8192 tokens.

## MiniMax-M3 architecture

🔬 (2026-11-01, CPU, tiny model)

**A tiny random MiniMax-M3 matches transformers' own `MiniMaxM3VLForCausalLM` through the GGUF path; the real model has not been run.** `MiniMaxM3TransformersParityTests`: 6 layers (2 dense, 4 sparse with 8 experts, top-3, sigmoid routing with a selection bias, routed scaling 2.0, a shared expert), the clamped alpha-SwiGLU, Gemma-form norms (+1 baked into the GGUF), per-head QK norm, partial RoPE (half the head), and block-sparse attention on every layer (blocks of 4 keys, 2 kept per query counting the local block, as transformers' `topk` over the boosted scores does, so the 24-token prompt prunes 6 blocks); every position's logits agree to 2e-5, also prefill then decode (the index keys persist across steps).

Removing the block bias fails it. The same tiny weights written in the release's directory layout (`language_model.` names, `w1/w2/w3` experts, `text_config`) and loaded by `MiniMaxM3HfLoader` agree to the same bound.

The two weight formats are checked on real data: the first 3 rows of layer 3's `q_proj` (MXFP8) and expert 0 `w1` (NVFP4, global scale as divisor) equal `dump_minimax_m3_quant_rows.py`'s plain-Python values to 1e-7, the real `config.json` reads to the expected layout, and the real tokenizer (4 texts) and chat template (a 193- and a 205-token conversation) give transformers' ids (`MiniMaxM3TextAssetsTests`, needs `MINIMAX_M3_DIR`).

**Not run:** a forward pass of the real weights (252 GB), the vision tower, CUDA, Vulkan.

## Mistral 5 Nano

✅ (2026-12-28, local CPU text, full trained release)

Three greedy prompts through Engine matched all four independent PyTorch token IDs. Maximum selected log-probability delta was 0.00024448.

The original index and verified single-file merge produced the same selected scores and visible output. [Prompt IDs, outputs and timing](../../Research/MISTRAL5_ARCHITECTURE.md#complete-nano-cpu-generation).

## GLM-5.4 text loop, one real CPU token and tiny models

🔬 (2026-12-28, PR #2073, PyTorch 2.6 F32)

[GlmLoopTextDecoderTests](../../../tests/HartsyInference.LLM.Tests/GlmLoop/GlmLoopTextDecoderTests.cs) matches all 44 logits within 0.00001 absolute error across prefill, chunked and single-token calls. Synthetic MXFP8 routed and shared down-projections match the F32 equivalents exactly.

A local trained digit model matched ten greedy choices (110 logits, maximum absolute error 0.00000322). [GlmLoopRealLayerTests](../../../tests/HartsyInference.LLM.Tests/GlmLoop/GlmLoopRealLayerTests.cs) uses original shard 1. All 20 chat IDs matched.

A local comparison of 122,880 hidden values after layer 0 gave maximum absolute error 1.20e-7. All 154,880 real BF16 head values on a diagnostic input matched within 2.99e-7. In a local run with selected release tensors at `c7d072623`, raw `Hello` (ID 9703) gave `ID 59 (one backslash)` in both decoders.

All 103 routed sets of eight matched across 106 layer visits. The maximum observed absolute error across 154,880 output logits was 8.583e-06. No full checkpoint, multi-token release, GPU, vision or MTP run. [Scope](../../Research/GLM54_ARCHITECTURE.md).

## Unlimited-SVG tower, decoder and 263-token reply

🔬 (2026-12-16, RTX 3060 CUDA against `hartsy-ref:cpu` F32 and the released decoder in `hartsy-ref:tf446` BF16)

**Matches the F32 reference on the same saved inputs: teacher-forced over our 263 CUDA tokens upstream's argmax equals ours at 263 of 263 positions** (top-1 logit difference, exact GEMM: median 0.003, worst 0.30).

Tower: upstream `deepencoder.py` unchanged, F32, 2048 px; normal CUDA median 5.2e-4, worst 1.7e-1; exact GEMM median 1.5e-5, worst 2.5e-3. Step 2 (3.7e-2) is a router near-tie (layer 8, expert 6/7 gap 1.9e-5), 5.7e-4 against the swapped-expert reference.

The decoder reference is a transcription of DeepSeek-V2 (the released code needs transformers 4.46.3); the released code in BF16 differs from it by 0.25 median (BF16 noise 0.16), argmax differing only at digit near-ties. Tower parts on CUDA and Vulkan: 11 of 11 at 1e-4.

**Not run:** speed against upstream, the 20-gram guard, the released decoder in F32, Vulkan end to end. Details: [Unlimited-SVG](../../Research/UNLIMITED_SVG_ARCHITECTURE.md).

## CLI consumer-path evidence

⚠️ mixed

See [LLM status](../MODEL_STATUS_LLM.md#cli-catalog-path-verification-2026-07-22) for the recorded pass and remaining quantized GLM-4, Gemma-3 vision, and DeepSeek-V2-Lite issues.
