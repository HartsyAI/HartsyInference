# Duo v1 on tiny configurations and the released VAE

[Parity scope](../PARITY_VERIFICATION.md) · [Duo product runs](Engine.md#duo-conversations) · [Model status](../MODEL_STATUS_VIDEO.md#duo-v1)

**Only L3 compares a released Duo neural component against upstream.** L0, L1, L1b, L3 and L3b use tiny geometry. Intent compares protocol and tokenization. Neither released DiT nor Intent has an upstream numerical comparison.

Oracles under `tests/python-reference/` use inclusionAI/Duo at `068e357ede2bdea233b408645301e522f560da73`. Unless specified, references ran CPU F32. The Windows host used Python 3.12 and torch 2.6.0.

## L0 layout and mask

`DuoLayoutParityTests` (#1108, 2026-11-24), `duo_l0_oracle.py`. Five hand-built `prepare_sequence` / `build_mask` cases matched groups, tags, time IDs, causal rectangles and positions (1e-12). Two `DuoSchedule.Grid` grids agreed within 2e-7 (one F32 ULP). Index arithmetic only.

## L1 DiT forward

`DuoDitParityTests` (#1153, 2026-11-25, CPU rerun `c96370000` December 4). `duo_l1_oracle.py` in `hartsy-ref:cpu` compared `DuoTransformer` to causal `ForwardDuo`.

- Seeded `0.2 * randn` with norms near 1. Hidden 8, one block and one refiner, 2×96 heads, FFN 16, text width 5. Two shared text and two reference rows at time 0, four noisy video rows at 0.7.
- All 576 video outputs passed max absolute error ≤1e-4 (magnitude up to 5.5, RMS 1.6, actual maximum unlogged). Covers mask, refiner, per-row AdaLN, fractional RoPE, SwiGLU, gate-first fc1, contiguous Q/K/V and video head.
- Excludes release geometry (hidden 5,376, 50 blocks, 56×128 heads), interleaved DCP shards, `DuoQkvLayout`, `MergeBackbone`, LoRA, BF16, schedule times and clean rows at 1.0. See L1b for audio, cache and samplers.

## L1b cached rollout with audio

`DuoRolloutParityTests` (Windows CPU, 2026-12-08). `duo_l1b_rollout_oracle.py` ran `MediaSession` prefill, window eviction, `sample_sequence` and commit. Diffusers 0.35.1 needed inert imports for unused `apply_lora_scale` and `_modeling_parallel`. L1 reproduced within 7e-7 of 5.5 with those shims.

- Hidden 8, **two** blocks, one refiner, 2×96 heads, text width 5,120. Reference 2×4 latents, shared spans 3 and 2, body 1–3, `new` RoPE, `duo_5_17` clock, 10 video and 58 audio rows/block.
- `DuoChunkSession.Prefill` and `GenerateBlock` replayed seeded draws over eight run-folder blocks. Window 51 frames, two prior clean blocks, five evictions. Euler shift 1, consistency re-noise shift 5. Dropping the window moved clean video 0.9–6% past eviction.
- Preset relRMS ≤1e-5 per prediction and clean latent. After the fix, `ChunkLayoutsMatchUpstream` matched all 16 denoise/commit layouts and cache membership matched every step and commit.

| Sampler | Outputs compared | relRMS, all blocks | Largest max abs | Block 3 onward (after evictions) |
|---|---|---|---|---|
| Euler, 3 steps | 8 blocks × (3 steps × 2 heads + 2 clean) = 64 | 1.1e-7 to 3.3e-7 | 3.5e-6 | 1.2e-7 to 3.3e-7, no growth |
| Consistency, 4 steps | 8 blocks × (4 steps × 2 heads + 2 clean) = 80 | 1.8e-7 to 3.3e-7 | 2.6e-6 | 1.8e-7 to 3.3e-7, no growth |

### Eviction and audio clock fixes

Previously block k denoised beside W−1 clean blocks but committed beside W−2. Layers after the first propagated the error. Blocks 0–2 matched at 1.1–3.0e-7 relRMS. From block 3 step 0 both heads and samplers missed at 5.6e-4–5.8e-3. The session now evicts **before denoise**, keeping the same history through commit.

- `DuoChunkSessionTests.LongRolloutSlidesTheWindowBeforeTheDenoise` and L1b fail under the old order. `DuoRecipeTests.AWindowShorterThanTheRunEvictsBeforeTheLastBlock` (3 blocks, window 34) matched keep-all on block 0 and diverged later. Conversation `PlaceBlock` shares the eviction code by inspection only.
- All releases and CPU/CUDA routes were exposed beyond the window (block 3 at 51 frames, block 8 at 144). The cause of J2 picture degradation remains unproven.
- Audio RoPE now sums in F32 like upstream. The F64 discrepancy grew at powers of two, reaching 2e-5 clock units near 850 within 30 chunks (up to 2e-5 rad). `DuoLayoutTests.AudioTimesAreFloat32SumsOfTheBlockClock` checks blocks 0–29.

### History memory

`DuoRunInput.WindowCacheRows` reserves one more block once a run fills the window. Forward scratch and row limit stay fixed. Shorter runs are unchanged. At exactly one window the final commit goes unread, so pictures stay unchanged.

| F32 history, 2.87 MB/row with 78 shared rows | Before | After |
|---|---|---|
| 320×384, window 51 | 4.34 GB | 6.23 GB (+1.89) |
| 576×768, window 144 | 45.98 GB | 52.34 GB (+6.36) |

No recorded admission changed. BL B (34 frames, window 34) went from 842 to ~1,500 rows (+1.9 GB). It and 136 frames at window 144 still fit. J2's 6.47 GB Realization plan (4.21 history) becomes ~8.36 of 9.34 GB, leaving 0.98 GB. Q6_K 45,19 and 448×640 conversations still fail admission.

### Coverage limits

Interruptions and turn ends retain one clock and cache. Only the next block's Intent rows change. Upstream `MediaSession.replay` had no runtime caller. Demo-only controls outside the check include `reset` (whole stream or cache), `wait_kv_window` (two blocks), `wait_reuse` (after three waits) and `refresh_shared` (condition change).

L1b excludes real Intent, released sizes and weights, AdaLN tables (tiny uses `adaln_proj`), BF16, CUDA, windows −1 and 144, history beyond the dense limit and codecs.

## L3 reference image encode

`DuoReferenceEncodeParityTests`, 2026-12-04. `duo_l3_reference_oracle.py tiny` ran upstream `media_features.read_image` and `StreamingVideoCodec.encode_reference` on Windows with Pillow 13.0.0.

- Seeded `AutoencoderKLLegacy`, 32/64 channels, 16× spatial and 4× temporal, reflect padding and per-frame GroupNorm. Tiles 64, overlaps 32/32/16/16, both axes. Two PNGs cropped vertically or horizontally at fractional bounds to 224×96 matched bytewise.
- F32 latent `[1,24,1,6,14]` relRMS 1.19e-6 (bound 1e-5), max absolute 5.6e-6. `sequence.video_rows` packing exact. After BF16 rounding, 4/2,016 values differed by one step.

### Released video VAE

`DuoReferenceEncodeRealWeightParityTests`, Windows RTX 3060, 2026-12-04. `inclusionAI/Duo-1.0-causal-base@345945e9`, `codec/video_vae/model.safetensors`, F32, 10,415,548,320 bytes, SHA-256 `5f0c2e16…e0d3`. Oracle `real` mode used release YAML and 256 tiles with ≥64 overlap. Generated 600×700 portrait fitted identically in all lanes.

| Size | Lane | relRMS | max abs | Encode |
|---|---|---|---|---|
| 384x288 | CPU | 9.68e-7 | 4.2e-5 | 777 s |
| 384x288 | CUDA, wired path (exact F32 scope) | 1.52e-6 | 7.7e-5 | 2.1 s |
| 768x576 (the release's size) | CUDA, wired path (exact F32 scope) | 1.16e-6 | 9.6e-5 | 4.8 s |

Default CUDA and `numerics.noTf32` matched bitwise under the exact scope (`TheCudaEncodeIsExactF32OnADefaultBackend`). Earlier stand-in `minimax_h3_image_vae_fp16.safetensors` shared 118 encoder tensor shapes, widened to F32. At 384×288, CPU relRMS 1.14e-6 (max 5.8e-5, 791 s), CUDA 1.08e-6 (5.5e-5, ~2 s). Before the scope TF32 reached 1.67e-3 (0.073).

Set `SRC` to the pinned checkout and `DUO_L3_VAE` to the release file. Use the GPU lock for CUDA. Repeat at 576×768 with a fresh reference file.

```bash
ORACLE=tests/python-reference/duo_l3_reference_oracle.py
SHA=068e357ede2bdea233b408645301e522f560da73
export DUO_L3_VAE DUO_L3_IMAGE="$PWD/portrait.png" DUO_L3_REFERENCE="$PWD/duo_288x384.safetensors"
python -I "$ORACLE" portrait --src "$SRC" --commit "$SHA" --out "$DUO_L3_IMAGE"
python -I "$ORACLE" real --src "$SRC" --commit "$SHA" --weights "$DUO_L3_VAE" --image "$DUO_L3_IMAGE" --height 288 --width 384 --out "$DUO_L3_REFERENCE"
dotnet test tests/HartsyInference.Diffusion.Tests --filter "FullyQualifiedName~DuoReferenceEncodeRealWeightParityTests"
```

The 4090 host lacked oracle inputs. Neither JPEG decoding nor portrait-to-DiT output was compared.

## L3b streamed codec decode

`DuoCodecStreamParityTests`, Windows CPU F32, 2026-12-08. `duo_l3b_codec_stream_oracle.py` compared upstream against `DuoVideoStreamDecoder.ForH3` and `DuoAudioStreamDecoder.ForH3` with conversation trimming.

- Video used native `StreamingVideoCodec`, L3 tiny ViT decoder, tiles 64 with ≥16 overlap. Three 5-latent chunks, 64×80, horizontal tiling. Final window repeats the last two latents. CUDA autocast inactive on CPU.
- Audio used `AudioVAE.decode_block` on seeded `DacAudioVAE`, BigVGAN width 128, 800 samples/step. Three separate blocks, zero context/lookahead, clock trim. BF16 parameters widened to F32, F32 filters, CUDA moves redirected to CPU. Gain drove 4/~136,000 samples to the clamp.
- Preset window and audio relRMS ≤1e-5, ≤0.1% RGB bytes different by at most one level. Publication matched upstream (first chunk silent for video, then previous block, final block at flush).

| Stream | What | relRMS | Max abs |
|---|---|---|---|
| Video | window 0 (7 latents, 22 frames) | 1.0e-7 | 2.7e-7 |
| Video | window 1 (12 latents, 39 frames) | 9.9e-8 | 2.8e-7 |
| Video | window 2 (end of stream, 39 frames) | 9.8e-8 | 3.0e-7 |
| Video | published RGB, blocks 0 / 1 / 2 | 4 / 0 / 1 of 261,120 bytes apart, one level each | |
| Audio | blocks 0 / 1 / 2 | 8.7e-6 / 8.8e-6 / 8.2e-6 | 1.4e-5 to 1.8e-5 |

Worst audio block left ~12% margin on one net10.0 CPU (JOB AG bound). H3 vocoder biases pass through uncast, risking incorrect BF16-file decode. The released Duo audio VAE's 1,087 tensors were F32. Excludes real weights and sizes, BF16 compute, CUDA, two-axis tiling, portrait or DiT inputs and upstream live `solarx` (immediate cached decoder absent from engine).

### Clamp after blending

`MiniMaxH3VideoVaeDecoder` formerly clamped spatial tiles before blending. Window 0 failed at 4.9e-4 relRMS, max 2.1e-2 on [0,1]. Block 0 differed on 363/261,120 bytes by up to 9 levels. `Decode` now clamps once on the assembled host buffer. No backend copy by construction. CUDA and Vulkan untested here.

- Old order failed window and stream tests plus `ATiledSingleFrameDecodeClampsAfterTheBlend` (fixed 8.8e-8) and `AMultiChunkDecodeClampsAfterTheFrameBlend` (9.9e-8, 12 latents, 64×64, one tile, three temporal chunks).
- Instrumented out-of-range overlaps after denormalization numbered 3,968 in the frame-only test, 17,563/35,071/34,951 across spatial windows, 5,234/5,188 in temporal windows 1/2.
- Upstream `klvae.py` blends raw tiles at 272/274 and frames at 676/801. `video.py:199` calls `processor.py:248` on assembled pixels. ComfyUI `4bfb6f835adb046b3759a8cf7d1049f1bd07eb66`, `comfy/ldm/minimax/vae.py`, blends at 796/798/948 before `_finalize_pixels` (660, calls 925/1008).

Only out-of-range overlaps change (stills above 256 px per side or multichunk video). Released-weight impact unmeasured. Historical H3 August 3 and 30–31 runs, FL2VA SSIM 0.82688 and 0.86641 vs 0.61862, Duo BL–B1e, Q and December conversations predate this change. Tile-order and AF/AG backend comparisons remain internally consistent. L3 encoding is unaffected.

## Intent protocol and adapter

**B5, #1614, `b2746d4d7`, Windows CPU, 2026-12-04.** `DuoIntentProtocolTraceTests` and `DuoIntentRealTokenizerTests`. `duo_intent_protocol_oracle.py` ran upstream `StreamingIntent`, `alignment.py` and `speech_crop` with a scripted (token ID, cache position) model.

- Two scenarios, 24 chunks, matched `DuoIntentStream` segment boundaries, video selection, rows, raw/committed IDs, decision sources, gates, counts, 51/78 shared rows and 1,800 half-even `.1f` timestamps. Cases covered forced waits, speaking, text after wait, empty/invalid/truncated replies, retokenization rebuild, four-wait end and a second request.
- Transformers 4.41.0, `intent_adapter/tokenizer.json` at `345945e`, SHA-256 `08a5d3b4…`. Matched Chinese/English prefix selections 16/74 and 26/82, two video turns (228/375 IDs and decodes), two NFC cases, English/Chinese alignment, chunking, crop and gate. `DuoIntentAdapterTests` with `DUO_INTENT_ADAPTER_DIR` validated 257 LoRA modules, rank 8, alpha 16, four trained rows.
- Engine-only tiny `Qwen3VlTextAdapterTests` matched F32 merge at relRMS 0.8–4.1e-7 (limit 1e-5). `DuoIntentStreamModelTests` matched final dense tokens bitwise across rewinds/fallbacks.
- **B8, #1618 `14168acf7`**, same day CPU. `Qwen3VlQuantizedLoadTests` / `DuoIntentModelOpenTests` matched hand merge into rounded Q4_K base at 2.0–2.8e-7 (limit 1e-5), including vocabulary cut, replacements and q/k/v/o/head LoRA.

No transformers ≥4.57 + PEFT comparison. Bilinear vs upstream bicubic prevents a frame-token identity claim. CPU widening leaves graph decode and low-VRAM adjuncts unverified. See [I1](Engine.md#duo-speech-and-intent-on-released-weights) for later packed CUDA and 32B runs.

## Qwen3-ASR and ForcedAligner

B6b, #1627, `203ef64c3`, Windows CPU F32, 2026-12-04. `Qwen3AsrReferenceTests`, `Qwen3AsrTextTests`, `Qwen3AsrRecognizerTests`. `tools/qwen3asr/qwen3_asr_reference.py` used QwenLM/Qwen3-ASR `7c6daf7` matching `qwen-asr==0.0.6`. Import shims supplied additive causal masking, eager attention, erf GELU, SiLU, default RoPE and identity decorators.

Random BF16-rounded recognizer (width 32, two layers, three 8-channel convolutions, 32 mel bins, decoder hidden 48) and 30-class aligner. Transformers 4.41.0 `WhisperFeatureExtractor(feature_size=128)` and `Qwen2TokenizerFast` with released aligner files. Duo pins 4.57.6. Helpers from source covered repetition, ASR parsing, space tokenization, timestamp repair and chunk splitting.

| Check | Result |
|---|---|
| Audio tower, full attention, at 37, 100, 250, 300, 437 and 1,737 mel frames (one short chunk, one whole chunk, whole chunks plus a tail, and 18 chunks, past the 16-chunk conv group) | relative max error 2.4e-7 to 4.8e-7 |
| Audio tower, windowed attention, same frame counts | relative max error 2.4e-7 to 4.1e-7 |
| Recogniser prompt logits | 5.7e-7 |
| Recogniser teacher-forced logits | 4.8e-7 |
| Recogniser greedy tokens (8) | equal |
| Aligner logits | 5.6e-7 |
| Aligner timestamp classes | equal |
| Log-mel at the clip's own length (11,333 samples, 70 frames) | max abs 7.3e-5 |
| Every helper case, and the recogniser and aligner prompt ids and decodes | equal |

Full attention is the eager/SDPA default in Duo. Windowed `_prepare_attention_mask` approximates varlen flash with a block diagonal over `cu_seqlens`. Outputs differed by up to 0.56 beyond one window. Checks cover padded Conv2D groups, channel-major flattening, chunk position reset, q/v biases, placeholder splice, untied head and greedy stopping. Softmax cancels the key bias.

Engine-only tests covered quiet-point offsets, Japanese text without timestamps, refusal of forced Japanese timing, cancellation, live clock/token limits and BF16 storage (encoder 2e-5, logits 1e-2, greedy IDs equal). Integration tokenizer IDs matched once. Excludes released 1.7B/0.6B models (hidden 2,048/1,024), upstream BF16, real speech, padded batches of >180 s chunks, CUDA and Vulkan. See [A1](Engine.md#duo-speech-and-intent-on-released-weights).

## Engine-only checks and released runs

[Synthetic checks and run records](../../Research/DUO_V1_WEIGHTS.md#runtime-traps) establish execution and internal consistency. No upstream comparison or picture quality assessment.

- CPU cached/dense and session driver (`79ac96501`, #1338). T/U/AF/AG, RTX 3060, 2026-11-26, synthetic CUDA vs CPU session 3.9e-6, audio 1e-5, video bytes equal.
- BI headers only, November 27, `9bf4c2ad2` (#1392 merged `aa133cb7f`), backbone + 317 realization LoRA modules, 1 passed in 343 ms. BL ran 1.0 causal with random inputs on RTX 4090 at `981965f36`.

### LoRA merge and residency

RTX 4090, 2026-12-04, `cd1651d31` unless specified. Random inputs at 320×384, 64 shared + 16 body text rows, file AdaLN tables. All four load-time merges (317 modules into 213 weights) exited 0.

| Release | 17 frames, wall / peak MiB | 34 frames, wall / peak MiB |
|---|---|---|
| `duo-v1-distill`, 4 steps | 314.6 s / 15,777 | 339.9 s / 15,893 |
| `duo-v1-2-causal`, 2 steps | 305.5 s / 14,945 | 322.1 s / 15,973 |

- **B1**, 1.0 causal, #1606 `0707382`, 2 steps. At 17/34 frames load-time merge took 424.8/440.3 s, RSS 53.85/54.11 GiB. Disk-merged took 271.4/223.9 s, 2.93 GiB. PNGs and audio identical. Denoise slower at 11–27 vs 4.6 s.
- **B1b**, `MemoryMax 40G`. Disk-merged 1.2 and distilled, 17/34 frames, all exit 0, RSS 2.98–3.37 GiB. PNGs and audio identical to load-time merge. Denoise ~106 s for 1.2, ~11 s distilled.
- **B1c**, 17 frames. 1.2 at 40G took 288.8/144.9/79.6 s (steps 14,595/13,385/11,184 ms), warm 54G 66.6 s (11,647 ms). Cold distilled at 40G after 1.2 took 881.5 s (~142 s/call), 235.1 GB read during denoise. Residency of 38 GB merged shards confounds the cap comparison.
- **B1d**, load-time 1.2 causal, 2 steps, 54G. 320×384 and 448×640 completed (5,210/5,507 ms denoise, 15,812/20,510 MiB peak). 640×832 failed decode with `OutOfVramException`. 640×1024 untested in that run.

See [quantization controls](Engine.md#duo-realization-quantization) and [live performance](Engine.md#l1-live-route) before extrapolating.
