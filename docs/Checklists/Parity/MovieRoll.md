# MovieRoll and HunyuanVideo 1.5

[Parity index and scope](../PARITY_VERIFICATION.md)

## HunyuanVideo-1.5 / MovieRoll DiT (tiny config only)

🔧 **Tiny-config CPU F32 forward vs the reference's own modules (2026-11-24, no real weights).** `HunyuanVideo15DitTests` against `Fixtures/hy15_dit_tiny.safetensors`, dumped by `tests/python-reference/movieroll_reference/dump_hy15_tiny.py` in the `hartsy-ref:cpu` image (torch 2.7.1, MovieRoll checkout 0b5f73e): modulation, MLP, RMSNorm, timestep, ByT5 mapper, final layer and interleaved RoPE are MovieRoll's own code; FlashAttention is replaced by torch SDPA, and the refiner and block forward are transcribed.

Final velocity max abs error ≤ 1e-5 (output mean abs 0.40) for text-to-video, a non-zero conditioning block, and no-ByT5 text.

Covered at tiny config: the streaming forwards (the window over cache, a four-window HieraKV rollout, KV recompute; `MovieRollWindowTests`, PRs #1141–#1143) and per-frame modulation (`ForwardPerFrame` tests in this row). Recompute reference: a transcription of MovieRoll's `_forward_kv_recompute`, not the upstream code.

Rolling sampler loop at tiny config (`MovieRollRollingParityTests`, PR #1236): `MovieRollSampler` against a transcription of MovieRoll's rolling loop in `dump_rolling_tiny.py`, three configs (base with CFG and recompute, base with two-frame chunks, distilled with recompute), element-wise tolerance 1e-4 with every noise draw replayed in call order.

Covered: CFG with per-frame anneal, the step-index table, context noise, recompute selection and the sink-recent rebuild. The transcription is a hand port, not upstream code; the upstream functions it follows are named in its docstring.

Real checkpoint key names are covered (2026-11-27, PR #1423): the engine's converter output for the top level and block 0 matches the config's names and shapes (89 tensors) and loads into a one-block DiT.

Not covered: the t2v first chunk of `1 + chunk` frames (the tiny-config comparison runs uniform chunks only), `TailChunkFrames` different from the chunk size, and the streaming VAE decode (the 17-frame chunk layout and the chunked decode have real-weight rows below).

**Text side (2026-11-24):** `HunyuanVideo15PromptTests` pin the video system prompt byte for byte and the glyph-text extraction and formatting (11 cases, including curly quotes, duplicates, empty quotes, multi-line and CJK) against the reference functions (`dump_hy15_text.py`, `Fixtures/hy15_text.json`).

Qwen token ids are checked against MovieRoll's `text2tokens` in a row below; the encoder forward (layer −3, no final norm) has not run on real weights.

**Schedule against upstream code (2026-11-27, engine main 89ff455ea, PR #1410):** `tests/python-reference/movieroll_reference/generate_movieroll_schedule_fixtures_upstream.py` records the distilled and base sigmas, timesteps and rolling step indices from MovieRoll's own scheduler code at 0b5f73e (sigmas within 1e-7, timesteps 9e-5, step indices identical; the transcription is removed).

The rolling sampler loop still checks against a transcription. **CUDA VAE decode (2026-11-27, RTX 3060, engine 319b66be8 (78e82b7a6 with the VAE bound test; log kept on the test PC, not in this repository), PR #1407):** the tiny-config decode through `MovieRollPipeline.Generate` reads 0 device values back; max frame error 1.266e-3 against CPU, asserted at 2.5e-3.

Not yet run on the server GPU. The Vulkan streaming and sampler tests are written and ran on the RTX 3060: 15 device facts in total (CUDA 10, Vulkan 5), all passing, from #1422.

## HunyuanVideo-1.5 / MovieRoll real-weight run (RTX 3060, 2026-11-27)

🔬 ran; not verified and not parity

**Engine `b592bb4a5`, CUDA, distilled T2V, 17 frames at 480x272 (VRAM mode Aggressive, seed 7):** 17 frames written, 1,407 s wall, device peak 11,732 MiB, lowest host free 1,024 MiB, memory-spill warning at 04:32:56 (cause not confirmed then; see the 2026-12-03 stage-times row: the whole-clip VAE decode).

Output viewed as a coherent bounce. No reference output was compared. Log kept on the test PC, not in this repository.

**F16 DiT load A/B (2026-11-27, RTX 3060, CUDA, same prompt, seed 7, 17 frames at 480x272; base origin/main `61d0287cd` F32 DiT, change `411da48d1` F16 DiT on CUDA):** base 1,410 s and 1,299 s wall, peak 11,647 and 10,734 MiB; F16 741 s and 741 s, peak 11,699 and 11,697 MiB; host free low 44 to 686 MiB.

Within-arm frames identical; between-arm SSIM mean 0.9927, minimum 0.9925. A run, not parity.

**Rolling-sampler run (2026-11-27, 16:15–16:27, RTX 3060, CUDA, distilled T2V, 17 frames at 480x272, seed 7, VRAM mode Aggressive):** engine `0f11f9f7c` (origin/main at the run; a per-forward timing log was added in the harness only, not committed). Exit 0, **704 s wall**, 17 frames written (MP4 skipped, no ffmpeg).

Peaks: device 11,699 MiB whole-card (sampled every 10 s; the warning says the process went past the ~8 GiB video memory Windows gives it, and the rest spilled to system memory), **lowest host free 174 MiB**. Per-forward times not recorded: the timing line needs the debug log level, which this run did not set.

Output viewed: frame 1 is a coherent red ball on a wooden table. A run, not parity.

## HunyuanVideo-1.5 / MovieRoll DiT, CPU F32 forward vs upstream (released weights, 480x272, first window)

✅ (one forward)

**2026-11-27, CPU F32, engine `acd08de29` (origin/main), upstream MovieRoll `0b5f73e`.** Inputs: seeded text features and noise (seed 7; `inputs.safetensors`), per-frame timesteps from upstream's scheduler.

The engine runs block-at-a-time: the shared weights once, then each block read into owned buffers before its forward and released after the next loads. Upstream runs its own transformer with FlashAttention replaced by torch SDPA (not the same kernel).

**Result:** relative RMS **1.20e-4** against the upstream velocity (bound 1e-3, pass); max abs diff 1.48e-3; upstream mean abs 1.0031. Engine forward 557.8 s over 54 blocks; lowest available RAM 23.9 GB (3 GB floor, not hit). A forward, not a sampler run: the rolling loop and text encoders are not compared.

**CUDA block-streamed forward vs the same upstream velocity (RTX 3060, 2026-11-27, exact GEMM lane, one forward, 480x272, first window):** **Default lane (PR #1485, engine `70a3fbbde`; `MovieRollCudaBlockForwardTests` with no env overrides; F32 block attention and the DiT forward on exact GEMMs via `numerics.movieRollExactGemm`, on by default): pass**, relative RMS **1.124e-4** (bound 1e-3), forward 283.9 s, sampled whole-card peak 2,077 MiB (the streaming scope keeps the blocks on host).

Earlier runs, each labelled by its lane: at engine `cf23d4a0d` with the backend's default TF32 GEMMs, **fail**, relative RMS **6.093e-3**, forward 334.8 s, peak 2,119 MiB (`MovieRollCudaBlockForwardTests`, `HighPrecisionGemm` off); at `cf23d4a0d` with exact GEMMs, pass, 1.124e-4, 316.0 s, 2,119 MiB; at `484188b53` (before the review fixes) with exact GEMMs, pass, 1.124e-4, 402.3 s, 2,119 MiB; an earlier exact-lane run (engine commit not recorded) gave 1.12e-4, 383.4 s, 2,093 MiB.

F16 block attention (the joint and window attention narrow to F16, `numerics.movieRollAttentionF16`; it was off by default when this was measured and is now the CUDA default, with `false` the exact opt-out, so a strict F32 parity run sets it to false): **fail**, relative RMS **5.84e-3** against the same 1e-3 bound, forward 314.6 s, sampled whole-card peak 1,800 MiB (an earlier run; engine commit not recorded).

The F16 figure is kept as a failure; the bound is unchanged. Per-block comparison: F16 attention first crosses 1e-3 at block 30 and reaches 6.2e-3 at block 53; F32 attention stays under 6.4e-5 over all 54 blocks. Runs on the same inputs, one at a time under the GPU lock.

The timing figures are single runs with other sessions possibly sharing the card. Engine commits, all in PR #1485 (merged as `232498f56`): `484188b53` (F32 block-attention flag), `cf23d4a0d` (review fixes), `db9587e17` (exact-GEMM default), `70a3fbbde` (parity test with no overrides).

Timing figures are single runs; other sessions may share the card.

## HunyuanVideo-1.5 causal VAE (tiny config only)

🔧 **Tiny-config CPU F32 forward vs MovieRoll's own causal_vae Encoder/Decoder (2026-11-24, no real weights).** `HunyuanVideo15VaeTests` against `Fixtures/hy15_vae_tiny.safetensors`, dumped by `tests/python-reference/movieroll_reference/dump_hy15_vae_tiny.py` in the `hartsy-ref:cpu` image.

Config: channels 4·8·16·32·32, latent 2, 16× spatial / 4× temporal, two resnets per level; 5-frame clip at 16×32 (non-square) and a single image.

Measured max abs error: encode moments 2.6e-6, encode mean 2.6e-6, decode 5.1e-6, single-frame decode 1.2e-5; mid attention 2.4e-7 (encoder) and 1.8e-7 (decoder), with the backend attention (re-measured 2026-11-25); every DCAE resampler stage ≤1.2e-7 (the upsample stages exact).

Asserted tolerances: 1e-4 end to end, 1e-5 per stage. The DCAE shuffles run on the backend (PixelShuffles, StridedCopies); the shortcut group means still run on the host, because the backend has no grouped reduction for this layout.

The frame-causal mid attention runs on the backend (one head-major SDPA per query frame over its visible keys). Int-index limit: a clip over 2^31 elements is refused (chunk it).

The streaming T-cache decode (chunked decode, #1527) and the released weights (scale 1.03682 confirmed against `vae/config.json`) have their own row below.

## HunyuanVideo-1.5 / MovieRoll causal VAE, released weights: decode against MovieRoll's streaming VAE (CPU F32 and RTX 3060)

✅ (one seeded latent, decode only)

**2026-12-03, engine PRs #1527 (the decode, merged as `c6e556ac2`) and #1533 (merged as `200a36d80`), upstream MovieRoll `0b5f73e`, torch 2.6.0 (host Python 3.12; the `hartsy-ref:cpu` image was not available for these runs).** A seeded latent [1, 32, 5, 17, 30] (480x272, 17 frames), divided by the published `vae/config.json` scale 1.03682 (`tencent/HunyuanVideo-1.5`, `shift_factor` null), decoded by `streaming_vae.AutoencoderKLConv3D` (`dump_hy15_vae_real.py`): upstream's whole-clip and T-cache streaming decodes (chunks of two) differ by 4.4e-6 max abs (238 s and 261 s on the CPU).

**Engine, `MovieRollVaeRealWeightsTests`:** CPU F32 chunked (two latent frames): relative RMS **1.687e-6**, max abs 7.69e-6, reference RMS 0.4959, bound 1e-5 (31 min 55 s).

CUDA, RTX 3060 (convs on TF32): whole clip **1.309e-4**, chunks of two **1.237e-4**, chunks of one **1.345e-4** (max abs about 6e-4), bound 5e-4; whole-card peak 7,990, 8,929 and 7,123 MiB and decode 42.5, 16.6 and 13.9 s, which set the pipeline's decode budget of 256 MiB (one latent frame at 480x272 and above; the second size crosses the 8 GiB the driver gives the process and spills).

The chunked decode is MovieRoll's T-cache scheme (conv tails, mid-attention keys and values of every earlier frame, the first frame of a temporal upsample alone). Not covered: a decoded sampler output (the latent is random), the encoder on released weights, bf16 or F16 VAE precision.

## HunyuanVideo-1.5 / MovieRoll DiT forwards and rollout, released weights, 17 frames at 480x272 (RTX 3060, CUDA)

✅ forwards with F32 weights · 🔬 F16 weights and rollout reported

**2026-12-03, engine PR #1533 (merged as `200a36d80`), upstream `0b5f73e` run by `dump_movieroll_real_rollout.py`** (upstream's `MovieRollDMDPipeline.execute(SAMPLING)` unchanged; FlashAttention-3, which is Hopper-only, replaced by torch SDPA; seeded text features of the real shapes instead of the text encoders; F32, TF32 off, KV cache F32; the 54 blocks built on the meta device and read from the file around their own forward; every `torch.randn` draw and every transformer forward's window and velocity recorded: five forwards, five draws, 2,537 s on the 3060, disk-bound).

**Teacher-forced forwards** (`MovieRollSamplerRealWeightsTests`; each recorded window and its timesteps run on the engine, velocity compared by relative RMS): **F32 weights streamed from the file, exact GEMMs, F32 attention: 6.4e-5, 3.3e-5, 2.2e-4, 1.2e-4, 7.6e-5** (windows of 5, 10, 15, 20 and 25 latent frames; bound 1e-3; 1,367 s).

**The product's F16 weights (the recipe's load): 3.0e-2, 8.9e-3, 1.4e-2, 1.35e-2, 5.7e-3** (bound 5e-2; 533 s).

Upstream's own bf16 as shipped (bf16 weights, TF32, bf16 autocast) against its F32 on the first two forwards: **0.362 and 0.163** (`--floor-from`), so the F16 lane is about ten times closer to the F32 answer than the precision upstream ships.

**Loop algebra:** upstream's final latents equal `window + (0 - sigma) * velocity` of its last forward exactly (0.0), and each recorded window equals the previous plus `dt * velocity` per chunk to 1e-7; the engine's windows differ from upstream's by 1.36e-3, 8.35e-3, 4.45e-2 and 9.61e-2 on forwards 2 to 5 with F16 weights (the velocity difference grows about six times per step: the later steps have larger `dt` and the network is sensitive to its input), and the **final latents differ by 0.125 relative RMS with F32 weights and 0.556 with F16 weights**, on the same noise (replayed in call order) and text features.

A rollout comparison at the forward bound is therefore not claimed; the engine run with the reference's own windows at each forward is the parity evidence.

Also run, not claimed: upstream's shipped-precision rollout (`--shipped-offload`) is not comparable to the F32 run: the pipeline draws its noise in the model's dtype, so the bf16 draws are other numbers (its first window already differs by 1.41); the precision floor of the rollout is not measured.

Not covered: multi-chunk clips (the KV cache is empty at 17 frames), the KV recompute (18 cached chunks), the bf16 KV cache upstream stores by default, 4090.

## HunyuanVideo-1.5 / MovieRoll text side against MovieRoll's own code: Qwen token ids, noise stream, chunk layout

✅ **2026-12-03, engine PR #1533 (merged as `200a36d80`), upstream `0b5f73e`.** **Token ids** (`HunyuanVideo15PromptTests.QwenTokenIdsAndCropMatchTheReference`): `dump_hy15_token_ids.py` runs MovieRoll's `TextEncoder.text2tokens` (video template, built without loading the model) with the released `Qwen/Qwen2.5-VL-7B-Instruct` tokenizer files (`tokenizer.json` sha256 `c0382117ea329cdf...`); eight prompts (plain, quoted glyph text, curly quotes, newlines, CJK, accents, an emoji and a tab, numbers and punctuation, 598 tokens, empty) give identical ids and crop points on the engine except the empty prompt, which MovieRoll fills with one space (114 tokens against 113); fixed.

**Noise stream** (`TorchCompatibleNoiseStreamTests`): `TorchCompatibleNoise.Stream` equals six successive `torch.randn` draws (counts that are and are not multiples of 16) from one seeded CPU generator, torch 2.6.0, to 2e-6; the recipe drew each chunk from a fresh generator (seed, seed+1, ...), which differs from upstream's single generator from the second draw on; fixed.

**Chunk layout:** upstream sizes the chunks that drain the queue as `chunk_sizes[-1]`, five latent frames for a 17-frame clip (one chunk, the first of five) and four otherwise; the engine used four; fixed (found by running upstream: its second window was ten latent frames).

The Qwen and Glyph-ByT5 encoder outputs are the next row.

## HunyuanVideo-1.5 / MovieRoll text encoders against MovieRoll's own text code: Qwen2.5-VL-7B and Glyph-ByT5 outputs

CPU and RTX 3060, same weight files on both sides.

✅ CPU F32 · 🔬 CUDA default lane fails the pre-registered worst-token bound on the repeated-text prompt; F16 activations pass

**2026-12-05, engine `d34a9f94c` (origin/main `1f6324d23` plus this test and `HunyuanVideo15Prompt.GlyphTokenIds`), upstream `0b5f73e`, `MovieRollTextEncoderRealWeightsTests`.** **Reference** (`dump_hy15_text_encoders.py`, the `hartsy-ref:cpu` image: torch 2.7.1 CPU, transformers 5.25.1; upstream pins 4.57.1): MovieRoll's own `TextEncoder.text2tokens` and `encode` (video template, `hidden_state_skip_layer=2`, no final norm, mask on, `text_len` 1000, prefix cropped at 108) on transformers' `Qwen2_5_VLTextModel` in F32, each decoder layer read around its forward; `hidden_states[-3]` checked equal to the 26th layer's output; 6 prompts padded to 1,108 tokens, 574 s.

ByT5: upstream's `_process_single_byt5_prompt` and `get_byt5_text_tokens` (read with `ast`; the pipeline module imports diffusers) on a T5 encoder with the byt5-small config, F32 as upstream runs it, byte tokenizer without the Glyph-SDXL-v2 colour and font tokens (unstyled glyph text never contains them).

**Weights on both sides:** the files the engine loads, `qwen_2.5_vl_7b_fp8_scaled.safetensors` (each fp8 weight times its `scale_weight`; embeddings, norms and biases bf16 as stored) and `byt5_small_glyphxl_fp16.safetensors` (1,510 rows); config and tokenizer files from `Qwen/Qwen2.5-VL-7B-Instruct` (`tokenizer.json` sha256 `c0382117…`, as the token-id row) and `google/byt5-small`.

**Prompts:** the default clip prompt, a long scene description (189 rows after the crop), one quoted text, two quoted texts with curly quotes, the empty prompt (an encoder case: the distilled chain has no CFG), and a quoted text of 308 characters (ByT5 truncation).

**Ids, masks, padding:** the Qwen ids and crop equal upstream's for all six (valid rows 13, 189, 19, 19, 6, 111; upstream pads to 1,000 rows under a mask, the engine encodes the valid rows only); the ByT5 ids equal upstream's for the three glyph prompts (21, 29 and 256 tokens, the last cut to 255 plus EOS as upstream); for the three without quotes upstream feeds 256 zero rows under a zero mask and the engine none.

**Bounds fixed before the run:** CPU Qwen relative RMS 1e-3 and worst token 2e-3, ByT5 1e-4 and 2e-4; CUDA Qwen 5e-2 and 1e-1 (the product's fp8 GEMM rounds its F32 input to BF16 on SM 8.6), ByT5 1e-2 and 2e-2.

**CPU F32: pass.** Qwen relative RMS 1.0e-6, 1.1e-6, 1.2e-6, 1.1e-6, 1.8e-6 and 2.6e-5 (worst token up to 2.4e-4 on the repeated-text prompt, max abs 9.5e-3 against features up to 479); ByT5 2.5e-7, 2.7e-7, 3.6e-7 (worst token 8.6e-7); 25 to 39 s per Qwen prompt.

**CUDA, RTX 3060, default numerics: fails one bound.** Qwen relative RMS 2.5e-3, 2.5e-3, 2.3e-3, 2.5e-3, 4.8e-3 (worst token 4.1e-3 to 6.5e-3) and on the repeated-text prompt 2.46e-2 with worst token **0.147** (bound 1e-1; max abs 12.6); ByT5 4.0e-5, 5.0e-5, 1.0e-4 (worst token 2.2e-4).

The same run with `numerics.fp8F16=true` (F16 instead of BF16 activations in the fp8 GEMM): Qwen 4.7e-4 to 1.1e-3 and 5.4e-3 (worst token 2.6e-2) on the repeated-text prompt; with `numerics.fp8F32=true`: 5.8e-4 to 1.3e-3 and 5.3e-3 (worst token 2.8e-2).

The CPU result shows the encoder is the same computation as upstream's; the CUDA outlier is the default BF16 activation rounding, which that prompt amplifies (the CPU run is about 20 times worse on it than on the others too).

**As registered: the default CUDA route fails the pre-registered worst-token bound (0.147 against 0.1) on the repeated-text prompt; F16 activations pass it.** The CUDA fact now holds the other five prompts and ByT5 to the pre-registered bounds, the repeated-text prompt with `numerics.fp8F16` (re-run 2026-12-05: worst token 2.65e-2) to the pre-registered bound, and the default route on that prompt only to a regression ceiling of 0.2 worst token, set after the measurement and not a parity claim.

Open decision, not made here: whether the fp8 text-encoder GEMM should default to F16 activations (shared by every fp8 text encoder; BF16 is the default because SwiGLU intermediates can exceed the F16 range).

**Does not show:** the fp8-scaled Qwen repack against the bf16 checkpoint upstream loads (`Qwen/Qwen2.5-VL-7B-Instruct`, about 16 GB, not on the test PC), the fp16 ByT5 repack against Glyph-SDXL-v2's `byt5_model.pt`, upstream's shipped precision (fp16 Qwen, `--text-encoder-precision fp16`; not run), the effect of the CUDA text error on a clip, Vulkan.

## HunyuanVideo-1.5 / MovieRoll real-weight run and stage times (RTX 3060, 2026-12-03)

🔬 ran; the speed rows are runs

**Engine `f37267f1e` plus timing logs, then PRs #1527 (`c6e556ac2`) and #1533 (`200a36d80`); CUDA, distilled T2V, 17 frames at 480x272, seed 7, default VRAM policy, models on a spinning disk (86 to 153 MB/s sequential), 47.9 GiB RAM shared with other sessions.** **Before the PRs:** 693 s: load 453 s (the DiT's 33 GB, Qwen's 9.4 GB and the VAE's 5 GB read: 47 GB), text 49 s, sampling 136 s (windows 5, 9, 13, 17, 21 latent frames), VAE decode **55 s with the driver's "past the video memory it is given" warning** (the whole-clip decode holds the 5 GB F32 weights and 1.1 GB activations several times: the card read 11.4 to 11.8 GB at 100%); the earlier 1,407 s and 704 s runs of 2026-11-27 were this path with other loads.

**After (#1527 and #1533, as merged):** 575 s wall: load 406 s, text 44 s, sampling 97 s (windows 5 to 25: more compute than before), decode **15.6 s with no spill warning**; device peak 10.8 GB, lowest host free 0.14 GB (host memory is the limit: 18 GB held plus the page cache).

**33 frames** (two chunks, so the KV cache is used): load 406 s, text 44 s, sampling 124 s, decode 29 s, no spill warning, device peak 11.4 GB; the ball bounces twice and the scene is steady across the chunk boundary (viewed).

The 1 GiB decode budget (chunks of four at this size) measured 26 s and still spilled; 256 MiB is chunks of one. The load is disk-bound: the cost is reading 47 GB per process, which no engine change removes; on a 62 GB host with the files on an SSD it is not.

Output viewed: a red ball bouncing on a wooden table, coherent over the 17 frames. Not run: the default 864x480 at 81 frames (the decode refused it before; chunked it needs the 4090 or a long 3060 run), the 12 GB card with other sessions' work off, Vulkan (meant to be refused at plan time as unable to hold the 33 GB DiT; on the 4090 on 2026-12-05 that check let the F32 file through and generation ran out of device memory: the MovieRoll Vulkan row below).

The SwarmUI generations of 2026-11-27 (engine `6115b70ed`, extension #57; two runs, 1,747 s and 2,374 s, device peak 11,822 and 11,383 MiB, SSIM 0.9912 between same-seed runs) predate the chunked decode and the chunk-layout fixes; the current build has no SwarmUI run.

## HunyuanVideo-1.5 / MovieRoll real-weight runs on an RTX 4090 (CLI and SwarmUI, 2026-12-03)

🔬 ran; the late-frame dark patch it recorded is explained and fixed (text rows attended the KV cache, row below); the 17-frame speed figures are from before F16 block attention became the CUDA default (rows below)

**Engine main `f4839d24a`, then PR #1546; released distilled T2V (F32 file, cast to F16 on load); 24 GB RTX 4090 with an idle SwarmUI's 0.9 GB on the card, default placement.** 17 frames at 480x272 by the CLI ("a cat walking through a sunlit garden", seed 1): exit 0, 189 s wall (text 21.3 s, sampling 12.9 s, decode 5.0 s), 54 of 54 blocks resident, device peak 20,846 MiB; the same clip through SwarmUI (extension #62): generation 87.6 s, listed as MovieRoll (text to video) with no sidecar.

The default clip (81 frames at 864x480, "a red ball bouncing on a wooden table", seed 7): failed on main (out of memory in the first KV encode, all 54 blocks planned resident); after #1546 it ran: sampling 384.1 s, decode 37.6 s, 499 s wall, 23 of 54 blocks resident, peak 24,005 MiB.

Upstream timing at 17 frames of 480x272 (bf16 rollout, FlashAttention-3 replaced by torch SDPA): 5.47 s against the engine's 12.8 s of sampling with F32 attention, before F16 attention became the default (rows below). **Does not show:** parity or an on-par claim; the late-frame artifact was diagnosed afterwards (rows below).

Run details: [MovieRoll 4090 run details](#movieroll-rtx-4090-run-details-2026-12-03).

## HunyuanVideo-1.5 / MovieRoll multi-chunk replay against upstream, and the cache-path bug it found (RTX 4090 and CPU, 2026-12-03)

✅ fixed and replayed; the clip-level comparison is one seed (next row)

**Teacher-forced replay of upstream's whole recorded call sequence (every encode and denoise call, one KV cache; `tests/.../MovieRollSequenceReplay.cs`, `dump_movieroll_real_rollout.py`), 81 frames at 480x272, seed 7, upstream F32 reference (torch SDPA for FlashAttention-3), engine F16 weights on the exact GEMM lane.** Before the fix, relative RMS per denoise: empty-cache windows 2.754e-2, 8.7e-3, 3.5e-2, 1.0e-2, 5.1e-3 (F16 weight rounding: 1e-4 to 3e-4 with F32 weights); windows over a cache 1.455e-1, 9.15e-2, 7.72e-2, 1.794e-1, with the per-latent error climbing from 2.5e-2 to 1.6e-1 inside a window; with F32 weights the cached windows did not move (1.463e-1, 9.17e-2, 7.70e-2, 1.799e-1), so it was not weight rounding.

**Cause:** `HunyuanImageBlock.ForwardWindow` let the text rows attend the KV cache; upstream's inference attention (`chunk_inference_attention`) gives image rows `[cache, window, text]` and text rows only `[window, text]`.

**Reproduced on the CPU in F32 with MovieRoll's own transformer class and rolling pipeline at a tiny shape** (4 blocks, 32 wide, random weights, 81 frames of a 2x3 latent grid, `dump_movieroll_tiny_rollout.py`): empty-cache windows 5.3e-6 to 7.3e-6, cached windows 2.8e-3, 3.9e-3, 4.6e-3, 5.0e-3 (cache of 5, 9, 13, 17 frames); with the fix every window 5.2e-6 to 5.5e-6.

**After the fix (PR #1563, head `fa1f0b4c5`, F32 block attention):** 4090 windows over a cache 1.817e-3, 1.821e-3, 9.54e-4, 1.254e-3, per-latent 6e-4 to 5e-3 with no climb at a window's end; empty-cache windows unchanged (2.754e-2, 8.7e-3, 3.2e-2, 8.5e-3, 5.5e-3).

With F16 block attention (the later default): empty-cache 2.964e-2, 1.315e-2, 3.285e-2, 1.203e-2, 7.263e-3; cached 2.163e-3, 2.610e-3, 1.446e-3, 1.987e-3 (worst 1.43 times the F32-attention worst). All far under the 5e-2 replay bound.

A 17-frame (one-chunk) clip does not take the changed path: its 17 frames are byte-identical (SHA-256) before and after on the 3060.

**Does not show:** that the product's frames equal upstream's (the sampler amplifies small velocity differences), only the per-forward velocity over a cache teacher-forced by upstream's own inputs; upstream's own bf16 differs from its F32 by 0.16 to 0.36 per forward.

49 frames cannot exercise the sink trim (two encoded chunks); 81 frames can. The KV recompute (18 chunks) is not reached by any of these (its tiny-config replay is the row after the dark-patch row).

## MovieRoll 864x480, 81 frames, seeds 7, 23 and 11: the dark patch (RTX 4090, 2026-12-03)

✅ seed 7 diagnosed and fixed; seeds 23 and 11 on the fixed head show no dark patch (pairs for all three seeds in the F16 lane: row "the fix before and after")

**Before the fix** the engine's clip had a dark cracked-looking patch on the right of the ball from about frame 73 (latent 18) at 864x480 (seed 7 large, seed 23 smaller, seed 11 none; not at 640x384 or 480x272 in five runs, not in 49-frame clips), the same in the F32 and F16 KV and F32 and F16 attention lanes.

**Ruled out:** the VAE decode (decoding latents 0 to 18 alone reproduces frame 73; a fresh decode of latents 13 to 21 reproduces frames 69 to 81 in place and size; decoder arithmetic matches upstream at 21 frames, 1.338e-4 against a 5e-4 bound; 864x480 9.52e-5, 640x384 1.1e-4), RoPE (the engine's table equals upstream's `get_nd_rotary_pos_embed` at 21x30x54, 21x24x40 and 21x17x30, worst difference 2.5e-6), attention numerics and the KV type.

**Cause:** the text-rows bug of the row above; its effect grows with the cache (tokens per frame times cached frames against about 100 text tokens), which is why it showed at 864x480 and late in the clip.

**After the fix (PR #1563 head `fa1f0b4c5`, default lane F32 attention, F32 KV, 0 of 54 blocks resident, 4090):** no dark holes on the ball at frames 61 to 81 (viewed on a contact sheet of ball crops: old engine, fixed engine, upstream); sampling 346.7 s, decode 38.0 s, 465 s wall.

**What remains is not a clean ball:** pale cream scuffs on the ball surface, small at frame 41 and larger streaks at frames 73 to 81; upstream's own seed-7 rollout (a different scene from the same prompt, different noise) shows the same kind of pale scuffs, smaller, at frames 61, 77 and 81; the engine's looking somewhat larger on one sample each is not a departure claim.

The `dark_scan.py` pixel counts are not used as evidence: they count the shaded edges of the scuffs.

**With F16 block attention (the default from PR #1568):** same framing and ball position, no dark patch, sampling 69.5 s, decode 36.9 s, 192 s wall, peak 24,002 MiB with 15 'OOM on async first attempt' retries (13 on the F32-attention run); the F32 run's 346.7 s against 69.5 s is 5 times, larger than the 480x272 ratio: a 21-frame window at 864x480 is 34,020 tokens, so its scores are 34,020 x 34,020 x 16 heads = 1.85e10 elements, past the 2^32 the materialized F32 row addresses, and the F32 lane takes the slow tiled route there (arithmetic, not a measured route count on that run).

A repeat of the F16 run: sampling 68.5 s (first run 69.5 s), decode 37.2 s, peak 24,003 MiB, 18 'OOM on async first attempt' retries (15 in the first F16 run, 13 in the F32 run); the `dark_scan` counts equal the first run's within 1 pixel (the run is deterministic).

**Seeds 23 and 11 on the fixed head (`fa1f0b4c5`, default lane at that head: F32 attention):** seed 23 sampling 356.7 s, decode 37.4 s, wall 502 s, no dark cracked patch by eye, small pale cream streaks (the earlier build with F16 attention and F16 KV also had a pale spot at seed 23); seed 11 sampling 383.3 s, decode 38.4 s, wall 503 s, no dark patch, thin pale crease lines (the earlier build showed the same creases at seed 11, so they are not from the fix).

There are no old F32-attention runs of seeds 23 and 11 to pair with these, so the before and after comparison in the F32-attention lane exists for seed 7 only; viewed by eye, `dark_scan` counts not used.

A before and after pair for all three seeds in the F16 attention and F16 KV lane was run on 2026-12-05: see the row "the fix before and after" below.

## MovieRoll KV recompute replayed against upstream's own code, tiny config only (CPU F32, 2026-12-03, PR #1573, merged as `185e16985`)

🔬 partial: the only comparison with upstream's code is at tiny config, one recompute; the released-weight run is the next row (engine only, not compared with upstream)

**Checkpoint:** a tiny MovieRoll transformer (4 blocks, 32 wide, seeded random weights, F32; 2 full-history and 2 sink-recent blocks) over a 2x3 latent grid, saved by `dump_movieroll_tiny_rollout.py` as `tiny_dit.safetensors`.

**Reference:** upstream MovieRoll at `0b5f73e`, its own transformer class and `MovieRollDMDPipeline.execute(RollingMode.SAMPLING)` on the CPU in F32, with two substitutions: FlashAttention-3 replaced by torch SDPA, and the text encoders not run (seeded features of the model's shapes, saved and fed to the engine too); settings window 5, chunk 4, 2 full-history blocks, recompute threshold 18, recent 3; every transformer call recorded, the recompute call included (chunk sizes and the frame index it returns).

**Engine:** `CpuBackend`, F32; `MovieRollTinyUpstreamReplayTests` (env `MOVIEROLL_TINY_DIR`, skipped when unset) replays the recorded calls teacher-forced in order on one KV cache: each encode on the recorded clean chunk, the recompute with `StreamRecompute` on the recorded context-noised clean chunks, each denoise compared with the recorded velocity.

**Clip:** 449 frames = 113 latent frames = 28 chunks (5 + 27 x 4), which crosses the 18-chunk threshold once.

**Result:** upstream recomputes at the 19th decoded chunk, keeps chunks 0, 9, 16, 17 and 18 (sizes 5, 4, 4, 4, 4) and returns frame 21; the engine returns frame 21 (asserted equal); every one of the 16 denoise windows after the recompute, over the rebuilt cache with the later encodes and the sink trim, has a relative RMS of 5.1e-6 to 5.5e-6 against the recorded velocity, the same float floor as the windows before the recompute.

The test asserts relative RMS at most 1e-4 (`MOVIEROLL_TINY_BOUND`, default 1e-4: F32 on both sides), so the margin is the measured one above, not the bound. Dropping the recompute call from the replay makes the test fail (checked in the PR).

**Does not show:** released weights and a rollout at real size (the next row ran one, engine only); the engine's own sampler choosing when to recompute (the replay is teacher-forced by upstream's calls; the trigger is checked by the unit tests `TheDefaultThresholdFirstRecomputesAtTheTwentiethChunk` and `MovieRollRollingParityTests` against a transcription, and a long run now logs `KV recompute at chunk N`); a second recompute (the tiny clip has one); the bf16 KV cache upstream stores by default.

**Real size:** the box run on released weights is the next row (2026-12-05); it is not a comparison with upstream.

The first recompute needs at least 20 chunks, because the cache holds 18 chunks after the 18th emit, the recompute is the 19th emit and the last chunk is never emitted: 20 chunks is 81 latent frames, 321 frames, and no real-weight run had reached it before 2026-12-05 (the longest was 81 frames).

This row rests on PR #1573's recorded result; the replay test needs the dumper's output folder and was not re-run for the log change.

## MovieRoll KV recompute on released weights, 449 frames at 480x272 (RTX 4090, 2026-12-05)

🔬 ran at real clip length on released weights: the recompute fired, the first 305 frames were untouched and the seams after it were no larger than before it, inside the bound fixed beforehand (criteria P1 to P3 pass); not parity (nothing here is compared with upstream); P4, the judgement of the clip by eye, not given: sampled frames only, seen by the GPU session, no artifacts seen, and the user has not reviewed this clip

**GPU box (Linux), 24 GB RTX 4090, engine main `83bd2f3b8` (the FINAL head of the close-out), CUDA backend, MovieRoll released weights with the DiT as the F32 file (33.29 GB), 480x272, seed 7, KV cache pinned to F32; engine only.** **Run:** 449 frames (113 latent frames, 28 chunks): exit 0 after 354 s, 449 PNGs, 4090 peak 23,417 MiB, Sampling 91.0 s, VAE decode 41.3 s.

The log has `KV recompute at chunk 18: cache 18 chunks, 37230 tokens -> 5 chunks, 10710 tokens` (the engine's own trigger; at 510 tokens per latent frame at 480x272 that is 73 latent frames rebuilt as 21, arithmetic from the logged counts and not a logged figure; five chunks are kept, as in the tiny-config replay above).

**Control:** a 305-frame run (77 latent frames, 19 chunks), which stays under the threshold: no recompute line, as expected; 263 s, Sampling 60.1 s. **Prefix untouched:** the control's 77 latent frames equal the long clip's first 77 (relative RMS 0, max abs 0) and frames 1 to 305 are byte-identical PNGs (305 of 305).

**Continuity across the recompute, mean absolute difference between consecutive frames at the chunk seams, in levels:** before frame 306 the largest is 8.479 (18 seams), from frame 306 on 3.441 (9 seams); ratio of the maxima 0.41 against a bound fixed before the run of at most 2.0; the pair 305-306 itself is 1.304.

Pre-registered criteria P1 to P3 pass as reported by the GPU session (their text is in its pre-registration, not reproduced here).

**P4, a judgement of the clip by eye, is not given.** The GPU session inspected sampled frames only (a sheet of frames 290 to 334, around the recompute at frame 306, and frame 306 itself) and saw no artifacts there; it did not look at every frame, and the user has not reviewed this clip (the user's 2026-12-05 "look great" is for the three product-default clips, next rows).

Nothing here claims the whole clip looks right. **Does not show:** parity with upstream on real weights (the box has no reference environment; the tiny-config replay against upstream's own code, 449 frames, relative RMS 5.1e-6 to 5.5e-6 for the 16 windows after the recompute, row above, remains the only upstream comparison of the recompute); a recompute at 864x480; the bf16 KV cache upstream stores by default (pinned F32 here); the clip's prompt, which the box report does not restate.

## MovieRoll the fix before and after, 864x480 x 81 frames, seeds 7, 23 and 11 (RTX 4090, 2026-12-05)

🔬 ran; read by eye, first reading by the GPU session, the user decides: seed 7 (the control) fix confirmed, seed 23 fix visible, seed 11 no dark patch on either head

**GPU box (Linux), 24 GB RTX 4090, CUDA backend, MovieRoll released weights with the DiT as the F32 file, F16 block attention and F16 KV cache on both heads; engine only, no upstream comparison; the prompt is not restated in the box report.** **Heads:** PRE = `3c578bfce`, the parent of PR #1563's squash `a2f07378b` (the text rows still attend the KV cache); FINAL = main `83bd2f3b8`.

**`dark_scan` patch pixels at frames 73, 77 and 81, PRE then FINAL:** seed 7: 4,790 then 3,082, 3,970 then 3,090, 5,133 then 2,889; seed 23: 2,486 then 1,924, 2,754 then 2,500, 2,560 then 2,019; seed 11: 5,184 then 4,671, 5,279 then 4,496, 4,284 then 3,962.

As in the 2026-12-03 dark-patch row (seeds 7, 23 and 11, above) the counts are not the evidence (they count the shaded edges of the scuffs too): at seed 23 they fall only 9 to 23 percent at frames 73 to 81, and the eye call carries the verdict.

**Verdicts by eye on crop sheets:** seed 7: PRE shows the dark cracked patch on the right of the ball at frames 73 to 81, FINAL only pale cream scuffs, fix confirmed; seed 23: PRE has dark-rimmed holes at the top and on the left limb of the ball at frames 65 to 81, FINAL only pale marks; seed 11: neither head shows a dark patch (thin pale creases), so there is no fix to see at that seed.

**Wall, sampling and decode per run:** PRE seed 7 284 s, 61.0 s, 37.4 s; PRE seed 23 268 s, 61.6 s, 37.3 s; PRE seed 11 269 s, 60.9 s, 37.7 s; FINAL seed 7 271 s, 63.3 s, 36.6 s; FINAL seed 23 294 s, 61.2 s, 34.8 s; FINAL seed 11 275 s, 63.2 s, 36.4 s.

The 4090 peaked at 24,015 MiB in every run, with 1 to 30 'OOM on async first attempt' retries per run (the allocator retries and every run completed).

**Does not show:** the user's verdict on this pair or its crop sheets (the user's 2026-12-05 "look great" was said of the three product-default clips, next row); the same pair in the F32-attention, F32-KV lane; parity with upstream; seeds beyond these three.

## MovieRoll product default clips, 864x480 x 81 frames, seeds 7, 23 and 11, F32 KV auto lane (RTX 4090, 2026-12-05)

🔬 ran, three clips complete; engine only; the user watched all three on 2026-12-05 and reported "look great" (P4 for these three clips: the user's visual verdict, by eye)

**GPU box (Linux), 24 GB RTX 4090, engine main `83bd2f3b8` (FINAL), CUDA backend, MovieRoll released weights with the DiT as the F32 file, default lane: F16 block attention, KV cache F32 chosen by the auto lane (13,516 MiB), not the F16 KV of the row above.** **Per seed (7, 23, 11):** wall 4:34.81, 4:20.22 and 4:05.63; Sampling 70.6, 68.3 and 68.8 s (the 2026-12-03 rows of this file record 68.5 to 69.5 s, so seed 7 is 1.1 s above that range); VAE decode 35.1, 35.5 and 35.8 s; 4090 peak 24,037, 24,035 and 24,031 MiB; 6, 15 and 17 'OOM on async first attempt' retries, all runs completing.

**Against the F16-KV lane of the row above at the same head and seeds:** 17 of 81 frames are byte-identical (the first chunk only); the mean per-frame mean absolute difference is 0.0466 (seed 7), 0.0335 (seed 23) and 0.0291 (seed 11) levels, max abs 59, 97 and 24; the difference is the KV cache dtype (F32 against F16), not a fix or a regression.

**MP4 sha256, first 12 hex digits:** seed 7 `b82d8e92dadc`, seed 23 `3fe3460afd8a`, seed 11 `2e37b5ad51aa`. **The user's verdict:** watched on 2026-12-05, "look great" (three red bouncing balls); by eye, no frame notes recorded, not a comparison with upstream.

**Does not show:** parity with upstream (upstream stores a bf16 KV cache); a measured judgement of the clips' quality; any seed beyond these three.

## MovieRoll F16 block attention (`numerics.movieRollAttentionF16`) is the CUDA default; error and speed (RTX 4090 and 3060, 2026-12-03)

✅ measured; the exact F32 attention is the opt-out (`false`) and the strict parity lane

**Error, first window of the single-forward parity test on the exact-GEMM lane against upstream's F32 velocity:** F32 attention 1.124e-4 (6.4e-5 in a second run), F16 attention 1.320e-2, F16 with K and V centred or smoothed 1.449e-2: smoothing does not help, the error is F16 rounding of Q and K, not the accumulation (an earlier 5.8e-3 for F16 attention came from another input).

F16 attention fails the strict 1e-3 forward bound by design; every replayed window with it is far under the 5e-2 replay bound (row above); upstream's own bf16 differs from its F32 by 0.16 to 0.36 per forward.

**Speed, 4090, 480x272:** 17 frames, upstream's rollout 5.47 s (bf16 DiT resident, TF32, torch SDPA); the engine with F32 attention 13.2 s and with F16 attention 7.5 s of sampling, of which 1.85 s is the one-time upload of the resident DiT (801 H2D calls) that sits inside the engine's sampling window and not in upstream's rollout time: 5.65 s against 5.47 s without it.

81 frames, upstream 10.03 s; the engine with F32 attention 35.2 s and F16 attention 15.3 s (13.45 s against 10.03 s, 1.34 times, without the upload; measured before the text-rows fix; the current head is below).

F32 attention is about 59% of a clip's sampling: with the cuDNN fused row it falls from 15.5 s to 1.66 s of op time in the 17-frame profile.

The exact F32 attention (`numerics.movieRollAttentionF16=false`) is much slower at large sizes: at 864x480 the same head took 346.7 s of sampling with it against 69.5 s with F16 attention (one run each; why the ratio is larger than at 480x272 is not shown yet).

Speed basis and the 81-frame profile: [MovieRoll F16 attention speed details](#movieroll-f16-attention-speed-details). **Does not show:** parity with upstream's rollout (the sampler amplifies), or a 12 GB card's speed (the 3060 streams blocks; its numbers are in the rows above).

## MovieRoll VAE decode memory and the pre-sampling guard (RTX 3060 and 4090, 2026-12-03)

✅ measured; guard uses 16 times the largest activation

**Engine allocator accounting on the 3060, real decoder (3,323 MiB of weights), a decode of 3 latent frames:** pool-used peak 4,098 MiB at 480x272 chunk 1 (16.1 times the largest per-frame activation of 255 MiB), 3,721 MiB at chunk 2 (14.6), 6,816 MiB at 640x384 chunk 1 (14.2 times 480 MiB); it did not grow with the chunk on that decode.

The guard (PR #1557) therefore uses 16: 864x480 chunk 1 on a 24 GB card needs 3,324 + 16 x 810 = 16,284 MiB and passes; 1280x720 needs 32,124 MiB and is refused, so this pipeline does not decode 720p on 24 GB; on a 12 GB card 480x272 (7,404 MiB) passes and 864x480 is refused.

Chunk 2 does not fit a 24 GB card at 864x480 (4090: out of memory); the pipeline picks chunk 1 from 480x272 up.

The guard compares the device total: on a 12 GiB Windows card 640x384 (11,004 of 12,288 MiB) passes it yet decoded in 1,262 s against 12.6 s at 480x272, because a Windows process gets about 8 GiB (the engine logged its paging warning); there is no process-budget API to read.

On the 4090 (Linux, no silent spill) the 864x480 decode of 81 frames takes 37 to 38 s. A correction of an earlier estimate: a decode needs about 16 times the largest activation, not the 1.7 GB first assumed.

## MovieRoll in SwarmUI on the final engine (RTX 4090, 2026-12-03)

✅ ran; one 33-frame clip

**Separate SwarmUI instance (port 7803, its own data directory, nothing on the live instance), SwarmUI `66ac87fc` (the 2026-11-22 tree), extension `23a97e31` (main with #62 and #64), engine main `035b717f5` (includes #1563, #1568, #1557, #1590).** Check 1, listing: the DiT lists as "MovieRoll (text to video)", architecture movieroll, resolution 864x480, with no sidecar (after a clean metadata cache; a first start without the extension built had been stamped hunyuan-image-2_1 by SwarmUI itself, an instance problem).

Check 2, generation: "a red ball bouncing on a wooden table", 480x272, 33 frames (two chunks, so the KV cache is used), seed 7, 5 steps: exit 0, wall 561 s (cold: the 33 GB F32 DiT read from the HDD RAID and SwarmUI's startup), peak 20,870 MiB, no error, out-of-memory or spill.

Check 3, output: an H.264 MP4, 480x272, 24 fps, 33 frames, sha256 `eacf0090e492fcc5a74b797faa507ec24e5e0b671489fe97010e87b822d45a61`; frames 1 and 17 viewed (a red ball on a wooden table with a wall and shelves behind, the ball moves) and frame 33.

SwarmUI replaced the model symlink once at startup with a stamped regular copy of the DiT (a modelspec header stamp, tensors identical; the byte comparison of the data region was still running when this was written) when the instance's models root held a symlink: a SwarmUI behaviour that uses disk.

**Does not show:** the default 864x480, 81-frame clip through SwarmUI, or a warm-cache time.

## MovieRoll plan independence between generations (#1608; RTX 4090, 2026-12-04)

✅ ran; two 17-frame clips identical, then one 864x480 clip of 17 frames (not the 81-frame default clip)

**Engine main `cd1651d31` (includes #1608, merged as `1193147a0`), released distilled T2V, 24 GB RTX 4090 on a Linux box, seed 7; engine only, no upstream comparison.** Two generations in one REPL process at 480x272, 17 frames: 17 of 17 PNGs byte-identical, the mp4 sha256 identical (`59d0de88…`), plan KV cache F32 in both, free memory before the plan 22,272 MB against 22,258 MB.

Then 864x480, 17 frames, seed 7: 180 s wall, GPU peak 22,953 MiB, peak host cgroup memory 53,168 MiB under a 54 GiB cap. **Does not show:** the 81-frame default clip after #1608, a second 864x480 generation in the same process, or the prompt (not recorded here).

## MovieRoll on Vulkan with released weights (RTX 4090, 2026-12-05; the F32 failure is run M2b, the F16 copy against CUDA is M2d)

🔬 ran; parity not claimed: the F16 copy runs on Vulkan but fails the pre-registered bound against CUDA · the released F32 file is refused before loading (CPU stand-in tests, and seen on the real 4090 under Vulkan on 2026-12-05 at main `e7b273b14`)

**GPU box (Linux), 24 GB RTX 4090, engine main `83bd2f3b8` for runs M2b and B1 to B4, main `e7b273b14` for the reruns below, `-b vulkan`.** **Released F32 file (1,353 tensors, all F32, 33.29 GB):** it passed the old fit check (`ready after 23.7 s`; memory estimate window 1,840 MiB, KV cache 2,151 MiB, headroom 6,144 MiB), then failed in generation with `VulkanException: Vulkan error -2 (ErrorOutOfDeviceMemory): vkAllocateMemory(size=100663312, typeIdx=1)` once the card's memory had grown to the whole 24 GB, with no message saying the model cannot run on Vulkan.

Vulkan has no weight streaming and casts nothing but BF16 at load, so the whole F32 DiT is uploaded as F32.

The old check compared the file's length with the card's size, and on the box the DiT path is a symbolic link whose own length is 83 bytes (target 33,291,800,480 B), so the check passed; the device total was read correctly (`Device memory before the denoise plan: free 22687 MB of 24564 MB`).

The log's "model supports BlockStreaming" is the recipe's declared capability, printed for every backend: Vulkan has no streaming weight cache, so `BlockStreamingScope.Open` preloads every block; by the code, the 31 GiB F32 preload is what filled the card (the failing allocation was not matched to a weight or a pool block).

That log line now says when the backend cannot stream. **Fix (`MovieRollDitFit`):** before anything is converted or uploaded, the DiT's held bytes are summed from the header's tensor inventory at the dtype the backend keeps (F32 stays F32 off CUDA) and compared with the card's size less the 2 GiB per-device reserve, at planning, and also with its free memory, at load; a refusal states the need, the free and total memory, and the fix (an F16 copy by `CheckpointRepacker <dit>.safetensors <dit-f16>.safetensors --model movieroll --dtype fp16`, or the CUDA backend).

Tested on the CPU with a stand-in non-streaming device (`MovieRollDitFitTests`, 11 tests; the symbolic-link one skips where links need admin rights): the F32 DiT on a too-small card is refused with that message and the device sees no upload; the F16 copy on a 24 GB card is not refused; a streaming backend and the CPU backend are never refused and read no header.

The engine does not narrow F32 to F16 on Vulkan on its own: the F16 cast at load is CUDA only (`DitHalfCastSources`), and the F16 copy's Vulkan output fails the bound below. **F16 copy (16.65 GB, all F16, written by CheckpointRepacker; run B4):** 33 frames in 70 s (sampling 36.7 s, decode 20.3 s), the 4090 at 23.0 GiB.

Against the CUDA F16-copy run (B2) its latents differ by relative RMS 0.105 and its frames by a mean 2.55 levels, where the CUDA F16-attention yardstick is 0.059 and 1.42 levels: the bound fixed before the run failed. On CUDA the F16 copy also ran faster than the F32 file in wall time (B2 1:43 against B1 2:02).

**The control and yardstick runs behind that comparison (same box, same 33-frame clip at 480x272, seed 7, `83bd2f3b8`, the released F32 file or its F16 copy as named):** B1 = CUDA, F32 file, F32 attention; B2 = CUDA, F16 copy, F32 attention (the reference of the comparisons); B3 = CUDA, F16 copy, F16 attention (the yardstick); B4 = Vulkan, F16 copy, F32 attention (under test).

B1 against B2: latents relative RMS 0.00475 (max abs 0.101), frames mean 0.120 levels (max 6): not identical, because the F32 file and the F16 copy take different GEMM paths (the F32 file is resident dequantised per GEMM, the F16 copy resident as F16, as the box reports it).

B3 against B2 (yardstick): 0.0591 (max abs 0.884), frames 1.416 (max 58). B4 against B2: 0.1048 (max abs 1.715), frames 2.551 (max 90).

**B4 fails the bound fixed before the run (no larger than the yardstick) on both measures: no Vulkan parity claim.** Wall times B1 2:02, B2 1:43, B3 0:40, B4 1:10; sampling B1 15.9 s, B2 70.1 s, B3 17.5 s, B4 36.7 s (B2's sampling is the slowest of the CUDA runs: F16 copy with F32 attention; the hand-off gives no cause for the gap to B1).

**Reruns on main `e7b273b14` (2026-12-05, same box; the head is taken from the close-out hand-off, which names `e7b273b14` for the Vulkan reruns, and is not read from the run logs):** (1) the tiny-config Vulkan tests, `MovieRollStreamingVulkanTests` (four), `MovieRollSamplerVulkanTests` (the full sampler) and `MovieRollVulkanTests` (pipeline decode): 6 of 6 pass on the 4090 under Vulkan, device-to-host syncs 0, largest max error 5.1e-6 (tiny config, random weights: says nothing about the released weights).

(2) The released F32 file on Vulkan no longer reaches the device: refused in preflight after 0.9 s with `video.memory.weights_do_not_fit`, naming the 31.0 GB F32 need and the F16 copy as the fix; this is the refusal of the fix above seen on a real Vulkan device (the earlier run M2b died with `ErrorOutOfDeviceMemory` on a 100 MB allocation, because the fit check sized the DiT by a symbolic link's own 83 bytes against 33,291,800,480).

(3) The F16 copy (`CheckpointRepacker`, 1,353 tensors all F16, 16,645,975,269 B) on Vulkan runs: 33 frames at 480x272, seed 7, 177 s in total (text 25 s, sampling 86 s, decode 21 s), 4090 peak 23,350 MiB, max resident set 36.6 GB.

That run has the same clip size, frame count and seed as B4 (70 s, sampling 36.7 s, decode 20.3 s) but a different time; the attention lane is not stated for it, whether it is a separate rerun or another view of the B4 session is not stated, and the box report gives no cause for the difference, and its output was not re-compared with CUDA.

**Not verified:** why Vulkan differs from CUDA by more than the yardstick, the Vulkan rerun's output against CUDA, and larger clips on Vulkan (only weights are judged up front; at 23.0 GiB of 24 for 33 frames at 480x272, activations and the KV cache can still run the card out of memory).

## MovieRoll F16 attention speed details

The long form of the F16 block attention row above (4090, 480x272, 81 frames, seed 7, 2026-12-03).

- **On the current head (`8f91587fe`, after the text-rows fix; three unprofiled runs back to back, 480x272, 81 frames, seed 7):**  sampling 15.3, 15.3 and 15.3 s, decode 10.9, 10.8 and 10.9 s, wall 105 to 115 s, peak 21,789 to 22,051 MiB, no OOM retries, 46 of 54 blocks resident (the F32 KV cache leaves room for 46).
- **Basis of the comparison with upstream's 10.03 s:**  15.3 s less the one-time upload of about 1.8 s is 13.5 s, 1.34 times; about 1.3 s of that is the 8 streamed blocks, so about 1.2 times at equal residency; about 3.5 s of the engine's time sits between the sum of its op times and the wall (host, launch and sync time), which was looked at in code and not pursued (no fusion or graph-capture candidate is worth 1 s: every window has a distinct shape). At 864x480 upstream cannot run resident on a 24 GB card (about 28 GB) and the engine takes 68.5 to 69.5 s.
- **81-frame profile (4090, head `8f91587fe`, F16 attention, 480x272, seed 7, `profileSync` on, Debug log):**  Sampling 17.1 s (the sync inflates it), decode 11.1 s, wall 111 s, 46 of 54 blocks resident and 8 streamed. The op rows sum to 11.83 s: 5.27 s of the sampling window is in no op row (host, launch and sync time). Top ops (calls, ms): SDPA-TM 914 / 3,908; Linear 8,550 / 3,718; H2D_BIG 727 / 1,805 (the one-time upload and the 8 streamed blocks); Concat 2,771 / 495; Gelu 1,184 / 438; NormModulate 4,771 / 393; GatedResidualRowIndexed 1,396 / 291; RmsNorm 2,376 / 251; Rotary 1,396 / 210; CopyStrided 5,920 / 158; SliceRows 3,677 / 63; H2D_SMALL 3,776 / 52.
- **Attention routes:**  all 914 token-major calls ran on the cuDNN flash row (seven shape classes up to 16,384 query and 32,768 key tokens), 18 tiny calls (at most 16 queries) on the materialized row, none on the tiled F32 row, and no cuDNN backoff, cooldown or plan-failure line: the remaining gap is not an attention fallback, not RoPE and not the cache join.

## MovieRoll RTX 4090 run details (2026-12-03)

The long form of the row "HunyuanVideo-1.5 / MovieRoll real-weight runs on an RTX 4090" above, kept whole; each bullet is one run.

- **Engine main `f4839d24a`, released distilled T2V (F32 file, cast to F16 on load), 24 GB RTX 4090 with a live SwarmUI's idle 0.9 GB on the card, default placement, run by the GPU-box session; prompt "a cat walking through a sunlit garden", seed 1, the recipe's 5 steps and CFG 1.**
- **17 frames at 480x272 by the CLI (`--gpu` the 4090):**  exit 0 in 189 s; text encoding 21.3 s, sampling 12.9 s (5 steps), VAE decode 5.0 s; the DiT fully resident (plan 54 of 54, 15.6 GB), nothing streamed; device peak 20,846 MiB; lowest host memory available 28.1 GB; 35.3 GB read from disk (the F32 file's load and the F16 conversion, about 2 minutes of the 189 s); 17 PNGs and an MP4, frames 1 and 17 viewed (a cat walking along a sunlit garden path).
- **The same prompt and seed through a separate SwarmUI instance (model `MovieRoll/distilled-t2v`, port 7802, extension #62 at `b672a77`, the same engine build):**  the file listed as "MovieRoll (text to video)" without a `model.swarm.json`; DiT load and convert 47.2 s (warm page cache: the CLI's 136 s was cold, so this is not a gain of Swarm), text 20.8 s, sampling 13.0 s, decode 5.3 s, generation 87.6 s, wall 89 s; plan 54 of 54 resident, 15,558 MB; device peak 20,909 MiB; lowest host memory available 28.9 GB; an h264 MP4 at 480x272 and 24 fps, first and last frames viewed (the cat walking). Two earlier requests to that instance stalled before loading (cause not isolated); the third, on a fresh verbose instance, started at once.
- **The model's default clip, 81 frames at 864x480 by the CLI on a clean card, on main: failed (prompt "a red ball bouncing on a wooden table", seed 7, 81 frames at 864x480, the 4090 clean with SwarmUI and ComfyUI paused):**  exit 1 after 265 s, no frames. The DiT loaded and converted in 135.9 s and text took 20.9 s; the planner then printed "prefix 54 of 54" (whole DiT 15,558 MB, spendable 16,360 MB, headroom 6,144 MB, streamed 0), and in the first KV encode (the feed-forward of a five-frame chunk) the driver refused a 253 MB allocation with 159 MB of 24,082 MB free; device peak 23,732 MiB, host memory fine. The cache (F32, 13.5 GiB at its largest for this clip) and the activations were not in the 6,144 MB. PR #1546 (below) sizes the headroom from the clip and stores the cache in F16 when the F32 cache would push DiT blocks off the card.
- **After PR #1546 (squash `d5fa5afc0`; run on its head `345b95f81`), the same clip, prompt, seed and clean card: ran.**  Exit 0, 81 PNGs and an MP4, no out-of-memory. Log: "Memory estimate: window 21 latent frames 5847 MiB of activations, KV cache 6758 MiB in F16 (auto; 17 frames in the whole-history blocks), one-layer join 1088 MiB; headroom 14718 MiB" and "[VRAM] MovieRoll/denoise plan: free after shared 22516 MB, shared 632 MB, headroom 14718 MB, window if streamed 1152 MB, spendable 7798 MB, block 0 288 MB, prefix 23 of 54". Sampling 384.1 s, VAE decode 37.6 s, sampling and decode 421.7 s, CLI wall 499 s; device peak 24,005 of 24,564 MiB; 37.2 GB read from disk (33.1 GB in the first minute: the DiT read and conversion), 103 MB written, 7.5 MB swapped in and 5.0 MB out; lowest host memory available 30.3 GB.
- **Open observation: the late frames.**  The GPU session looked at three frames. Frame 1: a red ball in the air above a wooden table, with curtains and a window behind, matching the prompt. Frame 41: the ball lower, with a dark blemish, slightly misshapen. Frame 81: the ball at table level with motion blur and a dark, cracked-looking patch on its right side. Three frames cannot show the bounce, and the artifacts are not diagnosed: an F16 KV cache, the F16 weights and the model's own behaviour are not separated. The clip is not judged good. **Resolved afterwards:** the dark patch was the engine's text rows attending the KV cache (PR #1563); see the 864x480 dark patch row above.
- **Re-run of the 17-frame clip on PR #1546 (pre-merge head `9f845232b`), by the CLI:**  exit 0, wall 118 s (warm file cache, so not comparable with the 189 s), sampling 13.3 s, decode 5.2 s, sampling and decode 18.5 s; the log printed "Memory estimate: window 25 latent frames 2191 MiB of activations, KV cache 0 MiB in F32 (auto; 0 frames in the whole-history blocks), one-layer join 199 MiB; headroom 6144 MiB" and "[VRAM] MovieRoll/denoise plan: free after shared 21968 MB, shared 632 MB, headroom 6144 MB, window if streamed 1152 MB, spendable 15824 MB, block 0 288 MB, prefix 54 of 54", the same plan as on main.
- **Re-run of the 17-frame clip on PR #1546 head `345b95f81`, by the CLI:**  exit 0, wall 90 s (warm file cache), Sampling 12.8 s, VAE decode 5.1 s, the same plan lines as on `9f845232b` (F32, prefix 54 of 54, headroom 6144 MiB). With that change the cache type is chosen by the card (`vram.movieRollKv`, default auto): 17 and 33 frames at 480x272 keep F32 on every card, but a clip over the 6 GiB flat margin that the card cannot hold beside the DiT (this clip on a 24 GB card, 81 frames at 480x272 on a 12 GB card) gets an F16 cache, so parity or reference numbers for such a clip need `vram.movieRollKv=f32` to reproduce.
- **Upstream timing on the 4090, 17 frames at 480x272 (G3-17):**  upstream `0b5f73e` run by `dump_movieroll_real_rollout.py --speed` (bf16 DiT resident, TF32 on, bf16 autocast, bf16 KV cache; FlashAttention-3 replaced by torch SDPA with the queries in chunks (`fa_shim`); seeded text features, the text encoders not run; rollout only, no VAE; seed 7), beside the idle live SwarmUI: rollout `wall_s` 5.47 s, torch peak 17,004 MiB; the job's wall 154 s including the 33 GB F32 read; device peak 19,572 MiB with the SwarmUI's idle 0.9 GB. The engine on the same size (G1: seed 1, F16 weights, exact F32 GEMMs, the default): Sampling 12.8 s, so
- **the engine's sampling takes about 2.3 times upstream's rollout**  (12.8 s against 5.47 s), with a device peak of about 19.9 GB against about 17.0 GB (nvidia-smi against torch's allocator, not the same measure).
- **Not on par; no parity or on-par claim is made.**  The bases differ: the engine's exact-GEMM F32 attention against upstream's bf16 TF32 attention; the text encoders are in the engine's wall and not upstream's; the seeds and prompts differ (the timing does not depend on them). Two more engine runs (the non-exact GEMM lane and an operator profile) are pending. (Superseded for the default lane by the F16 block attention rows above: F32 attention is the opt-out.)
- **G3-81 (864x480, 81 frames) was not run:**  by arithmetic upstream's design needs about 28 GB resident for that clip (bf16 DiT 16.6 GB, bf16 KV cache 7.1 GB, activations and joined keys about 3.6 GB), an estimate, not a measurement. The first G3-17 attempt ran out of memory in the reference's own FlashAttention stand-in (3-D SDPA took the math kernel and built the score matrix: a 3.64 GiB allocation with 1.04 GiB free), fixed in #1546.
