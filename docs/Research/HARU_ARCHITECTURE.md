# Haru-4B architecture

Source snapshot 2026-11-16/17. Haru-4B is a full-duplex speech-to-speech model: one Qwen3.5 trunk reads the user's audio
and its own text and audio every 133 ms and emits the next text token and the next audio latent. This note holds the
constants, layouts and traps the port needs. Build status is in [audio status](../Checklists/MODEL_STATUS_AUDIO.md).

## Pins

| What | Pin |
|---|---|
| Weights | `higurashi-ai/Haru-4B` @ `8d6e83bcd3701a76fc27a764965665da1df7da78` (2026-11-13), ungated, Apache-2.0 |
| `model.safetensors` | 10,540,113,510 B, sha256 `ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa` |
| `tokenizer.json` | 19,989,325 B, sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| Reference code | `github.com/higurashi-ai/Haru` @ `7fe6b7665f8bf035998f401f8cb779fbe53f2751`, Apache-2.0 |
| Blog | `blog.higurashi.ai/melte/haru4b/`: no paper, no benchmarks; a technical report is announced |
| Base LLM | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Apache-2.0 |
| Codec origin | VibeVoice acoustic tokenizer, MIT (`microsoft/VibeVoice-1.5B` @ `c00898d2`); the encoder stem and decoder head are byte-identical to it, the other tensors were not compared |

The VibeVoice model card forbids voice impersonation without recorded consent and real-time voice conversion; Haru's
README asks for rights to any reference voice. Keep both in the catalog licence note.

## Parts and parameters (5,270,000,897, all BF16, 1,022 tensors)

| Part | Params | Keys |
|---|---|---|
| Language model | 4,205,751,296 | `lm.embed_tokens.weight` [248320, 2560] (tied, 635,699,200), `lm.norm.weight`, `lm.layers.{0..31}.*` |
| Codec (encoder + decoder) | 687,392,001 | `codec.encoder.*`, `codec.decoder.*` |
| MeanFlow head | 363,407,360 | `head.*` |
| Audio projectors | 6,725,120 each | `model_audio_proj.*`, `user_audio_proj.*` |
| Latent scalars | 1 each | `latent_bias` = -0.04931640625, `latent_scale` = 0.1962890625 (BF16) |

**Language model:** `qwen3_5_text`, 32 layers, hidden 2560, FFN 9216, RMSNorm eps 1e-6. Layers 3, 7, ..., 31 are full
attention (16 query heads, 4 KV heads, head_dim 256, fused `[query|gate]` q_proj [8192, 2560], QK-norm, partial RoPE
0.25, theta 1e7, interleaved M-RoPE sections [11, 11, 10]); the other 24 are Gated DeltaNet (conv kernel 4, 16 key heads
x 128, 32 value heads x 128, `in_proj_qkv` [8192, 2560], `in_proj_z` [4096, 2560], `in_proj_a`/`in_proj_b` [32, 2560],
`A_log`, `dt_bias`, gated norm [128], `out_proj` [2560, 4096]). `attn_output_gate` is true; the engine's `Qwen35Model`
always splits the fused projection, so a checkpoint with it false would load and compute wrongly: refuse it.

**Codec:** 24 kHz, 3200 samples per 64-d latent (7.5 Hz); base 32 channels doubling per stage; ratios [8, 5, 5, 4, 2, 2]
(the encoder runs them reversed); encoder depths [3, 3, 3, 3, 3, 3, 8], decoder [8, 3, 3, 3, 3, 3, 3]; eps 1e-5;
`latent_std` 0.5; no last norm. A block is RMSNorm, depthwise causal conv k7, `gamma`, RMSNorm, `fc1` (4x), GELU, `fc2`,
`ffn_gamma`.

**MeanFlow head:** no biases anywhere. `c = silu(cond_proj(h) + t_embed(0) + dt_embed(7.0) + h_embed(1.0) +
omega_embed(1 - 1/w))`; each embed is cos/sin of 128 frequencies `exp(-ln(1e4) i / 128)`, then `fc1` (256 to 2560), SiLU,
`fc2`. `x = latent_proj(z)`; 4 layers of `shift, scale, gate = ada(c)` (7680 = 3 x 2560),
`x += gate * SwiGLU(RMSNorm(x) * w * (1 + scale) + shift)` with FFN 7680; final layer `shift, scale = ada(c)`,
`proj(RMSNorm(x) * (1 + scale) + shift)` (RMSNorm without weight). One step: `z = noise + 1.0 * u`. Guidance `w` is a network
input (default 1.5, range 1-2): one forward pass, not two-pass CFG. The raw time scalars are used, not scaled by 1000.

## Frame loop

One position is one frame. Input embedding = `embed_tokens(text_t) + model_proj(norm_latent_t) + user_proj(norm_latent_t)`
with `AudioProjector = fc2(RMSNorm(fc1(x)))` (eps 1e-6, biased) and latents normalized as `(raw + latent_bias) *
latent_scale`; a mask zeroes a stream where it does not exist. The hidden state at frame t gives frame t+1: text logits
through the tied embedding, the audio latent through the head, un-normalized by `x / scale - bias`, decoded by the codec.
`start()` runs the prompt and emits frame 0; each `step(user frame k)` runs one position and returns frame k+1.

The user latent is a sample: `mean + r * (0.5 / 0.8) * n`, one scalar `r ~ N(0, 1)` per row and `n ~ N(0, 1)` per element.
PAD (248076, `<|audio_pad|>`) and EOP (248071, `<|audio_end|>`) logits are recomputed in F32 from F32 embedding rows: the silent-or-speak decision is closer
than BF16 resolves. Text sampling: temperature 0.7, top-k 25, DRY (multiplier 0.8, base 1.75, allowed length 1, lookback
1024, max match 32, cap 32, PAD/EOP/EOS exempt), `eop_bias` added to the EOP logit, `speak_first` bans PAD/EOP/EOS for one
frame, 27,000 frames at most.

Prompt: `<|im_start|>system\n{card}<|im_end|>\n` (no audio), then the voice reference (3 s to 3 min, silence-trimmed at
-45 dBFS, last 180 s kept) on the model stream with text PAD ... PAD EOP, then for `speak_first` PAD, EOP. Positions
before generated audio carry the reference's quietest frame on the model stream and the encoded-silence latent on the
user stream. Prefill runs in chunks of 512. There is no explicit barge-in logic: the model sees the user every frame.

## Engine reuse

| Part | Engine owner | Gap |
|---|---|---|
| Trunk | `Qwen35Model.FromHuggingFace(w, cfg, cap, prefix "lm", lmHeadKey null)`; head falls back to `token_embd.weight` | none; the delta-rule scan needs equal key and value head widths (128 and 128 in the release); the embed table must stay F32/BF16/F16 |
| Config | `Qwen35HfConfig.FromTextConfig(root["lm"])`, wrapped by `Models/Haru/HaruConfig` | `attn_output_gate` is not parsed by the engine; `HaruConfig` refuses false |
| Codec | `VibeVoiceAcousticTokenizerModel` (encoder, decoder, streaming cache) | key names only (below) |
| Tokenizer | `HfTokenizerJson.LoadByteLevelBpe`, checked by `Models/Haru/HaruTokenizer` | none |
| Head | `Audio/Layers/AdaLnSwiGluStack` + `ScalarEmbed` (shared with `VibeVoiceDiffusionHead`), `Models/Haru/HaruMeanFlowHead` | none |
| DRY sampler | `LLM/Sampling/DryPenaltyStep` (new, shared), `SamplerChain.FromSteps` | none |

Codec key map (Haru to engine), implemented in `Audio/Models/Haru/HaruCodecWeights.cs` (a key outside it throws) with the
config in `HaruCodec.ConfigFrom`. Verified on the tiny checkpoint below with no change to the shared classes:

| Haru | Engine |
|---|---|
| `encoder.stem.*` | `encoder.downsample_layers.0.0.conv.conv.*` |
| `encoder.down.{i}.*` | `encoder.downsample_layers.{i+1}.0.conv.conv.*` |
| `decoder.stem.*` | `decoder.upsample_layers.0.0.conv.conv.*` |
| `decoder.up.{i}.*` | `decoder.upsample_layers.{i+1}.0.convtr.convtr.*` |
| `{encoder,decoder}.stages.{i}.{j}.conv.*` | `...stages.{i}.{j}.mixer.conv.conv.conv.*` |
| `...fc1` / `...fc2` | `...ffn.linear1` / `...ffn.linear2` |
| `{encoder,decoder}.head.*` | `{encoder,decoder}.head.conv.conv.*` |
| `norm`, `ffn_norm`, `gamma`, `ffn_gamma` | unchanged |

## Engine integration

- Catalog: `TtsCatalog` ids `haru` and `haru-4b` (`Audio/Tts/Models/HaruModel.cs`), a `ModelCatalog` entry and a `ModelIdentityCatalog` row, release files pinned by sha256 (config `ff29b2da...`, tokenizer `06b95093...`, weights `ad2c3534...`).
- The runner is an `ITtsRunner` (cache, eviction, leases and footprint unchanged) that also implements `IDuplexSpeechRunner`; `Synthesize` refuses with a pointer to the duplex API.
- Contract: `ISpeechService.OpenDuplexAsync` and `RespondAsync` as default interface members; `IDuplexSpeechSession` (`Start`, `Step`) over a lease that takes the call lock and the device gate per frame and pins the model. One conversation per loaded model.
- Precisions: `HaruWeights` converts only the language model's attention, delta-rule and feed-forward matrices (Q8_0, Q6_K, or Q4_K/Q5_K for the feed-forward with Q6_K for the rest); the tied embedding table, head, projectors and codec stay as stored. Cache: `CacheRoot/tts/_gguf-cache/higurashi-ai_Haru-4B-<precision>-v1.gguf`.
- Consumers: `hartsy duplex <recording> -m haru:q8 --reference voice.wav --card "..." --stereo`, `POST /v1/native/duplex/respond` (base64 clips in JSON, long-running queue).
- Live: `GET /v1/native/duplex/ws` (WebSocket). The first message is text, a JSON `NativeDuplexOpenRequest` (`model`, `request`, `inputSampleRate`, `leadFrames`, `format`);
  the server replies `{"type":"ready",...}`, then the client sends binary microphone audio (16-bit PCM or float32 little-endian, mono, any message length) and the server sends one
  binary message per model frame plus text events (`text`, `stats`, `error`); `{"type":"close"}` or closing the socket ends it. `DuplexVoiceSession` (Engine, new) ticks once per
  frame length on a dedicated thread, takes what the user said (a quarter frame of grace for a chunk in flight, then silence), runs one step and queues the reply; a late frame stays
  inside the lead, and past it the pacer rebases and drops the piled-up user audio instead of bursting. The lead (`leadFrames`, default 2, 0 to 8) is the number of frames a
  listener holds before it plays: each is one frame of delay. No echo cancellation (headphones); the route sits behind the same API key as the others (send it as a header: a browser
  WebSocket cannot); the conversation holds its device for its whole life.

## Evidence

Tiny checkpoint: `tools/haru/haru_reference.py` builds a random Haru (hidden 64, 4 layers, vocab 2048, latent 16, codec base
1, equal key and value head widths as in the release) from the unmodified upstream modules and writes fixtures under `tests/HartsyInference.Audio.Tests/Fixtures/Haru/`
(upstream `7fe6b766`, transformers 5.22.2, torch 2.6.0, CPU F32, one thread).

- 2026-11-17, codec, unmodified engine classes built by `HaruCodec.Create`, CPU F32 (`HaruCodecReferenceTests`): whole clip ending mid-frame
  (5 x 3200 + 1234 samples) encode 9.1e-7 relative, whole decode 2.1e-6, three streamed encode frames 8.3e-7, three
  streamed decode frames 3.1e-6. Streaming and whole-clip agree in the engine on a separate synthetic codec
  (`VibeVoiceCodecStreamingTests`, bit-exact on CPU). This settles the codec questions: down/up index base is 0 with a
  separate stem, mid-frame padding matches, no shared-code change is needed.
- 2026-11-17, released weights on the RTX 3060 (CUDA, `hartsy duplex`, the HartsyPhone eval question recorded as a 14 s clip, a voice clip, a card, a
  25 s reply tail so the model has room to answer; the reply Whisper-transcribed with `whisper:base`, which also transcribes the user channel as the
  question, so the check itself is sound):
  - **Q8_0**: coherent English ("A, vanilla cake. B, birthday cake. C, strawberry cake. D, chocolate cake. And, D, no, thank you."), 271 frames, the Whisper
    text matches the model's own text stream, peak VRAM 8.1 GB (`nvidia-smi` samples of the whole card, so the figures of different runs and variants are not comparable: Q4 read 9.2 GB in an earlier run on a busier card). 114 ms median per frame with a 167 ms maximum on an idle card (3-second tail run), 184 ms
    median when another process held the card at 43% utilisation: **not yet real time against the 133 ms budget**.
  - **Q4_K, Q5_K, Q6_K**: the replies are not intelligible (mixed-language fragments and repetition for Q4, a lone "Hm" for Q6, question marks for Q5),
    although they run faster (median 66 to 77 ms per frame). Q4_K had already differed from upstream at frame 3 of the replayed 16-frame
    conversation (14 of 16 tokens); Q8_0 matches all 16 (`HaruQuantizedParityTests` on CUDA, with `HARU_REAL_DIR`, `HARU_PRECISION` and `HARU_BACKEND=cuda`). The earlier Q4 run that gave Chinese for an English question used a 3-second tail and the
    same weights: the 25 s tail did not change what Q4_K says.
  - A 3-second tail is too short for any variant to answer the 14 s question: use `--tail-seconds 20` or more.

- 2026-11-17, per-stage profile of `haru:q8` on the 3060 (the session logs `Per frame, median/max` at the end of a conversation; the HartsyPhone clip, 106 frames):
  with the default VRAM guard the codec decode was **143 ms median** of the 133 ms frame (trunk 23, encoder 18, logits 8, head 3): the Windows
  preload guard (`vram.preloadHeadroomMb`, 2 GB) left 150 to 350 MB of the last weights on the host and a convolution whose weight uploads per op costs more than
  the whole trunk. Putting the codec first in the preload order only moved the cost to the trunk (134 ms). Lifting the guard
  (`vram.overcommitReliefMb=0`) made everything resident (median 67 to 73 ms) but a 5-minute run stalled once for 137 s (200 of 2,287 frames over budget): the
  guard is right, the footprint has to shrink. The codec's weights are stored BF16 and were widened to F32 (2.75 GB); keeping them as stored on CUDA
  (the convolution casts on the device to the same values) frees 1.4 GB: all weights resident under the default guard, **Q8 output byte-identical** to the F32
  run, and a 5-minute run (2,287 frames) with no stall: median 98 ms, p99 226 ms, max 282 ms, 151 of 2,287 frames (6.6%) over 133 ms, on a card another
  process was also using (stage medians were 1.5 to 2 times those of an idle card, where the whole frame is 67 to 73 ms median).
- 2026-11-17, mixed precisions (`q8-ff6`, `q8-ff5`, `q8-ff4`: Q8_0 attention and delta-rule, K-quant feed-forward), same clip, 25 s tail: all three replies unintelligible
  ("Hm", mixed-language fragments, repetition). Only Q8_0 for every matrix (and native) keeps the conversation; the variants were removed.

- 2026-11-17, K-quant diagnostics on the released weights (opt-in `HaruQuantErrorDiagnostic`: `HARU_REAL_DIR`, `HARU_DIAG=1`, `2` or `3`, and `HARU_CACHE_DIR` for 3):
  - **Per-tensor re-quantization error** (layers 0 to 3, 15, 30 and 31, all ten matrix classes): relative RMS 0.0055 at Q8_0, 0.0225 at Q6_K, 0.079 at Q4_K, the same on every tensor
    (max absolute error 0.02 to 0.1 at Q8_0, 0.1 to 0.7 at Q6_K). No outlier tensor; Q6_K at four times Q8_0's error is what 6-bit weights with 16-element scales give.
  - **CUDA linear against a matmul over the dequantized weight** (`HARU_DIAG=2`, one and 16 rows, four tensors): 0.2 to 0.4% relative error for Q8_0, Q6_K, Q5_K and Q4_K alike
    (the activation quantization of the integer kernels), so the K-quant kernels agree with the format and no kernel fault shows.
  - **Prefill sensitivity** (`HARU_DIAG=3`, the 41-position prompt, the Q8_0 model as reference, some tensors swapped to Q6_K): hidden-state relative error of the last row
    2.7% for attention and delta-rule projections, 2.0% down, 1.6% gate, 1.3% up (they add in quadrature); by layers 0 to 7 0.8%, 8 to 15 0.6%, 16 to 23 1.5%, 24 to 31 3.4%;
    every matrix 4.3%, with the F32 PAD logit 36.06 to 36.68 and the EOP logit 33.53 to 34.00. The error is spread over the model, with the last quarter of the layers
    contributing most; there is no single sensitive tensor to leave out, and every mixed file tried (see above) was unintelligible, so the catalog has no policy other than Q8_0.

- 2026-11-17, the live route on the real model (`/v1/native/duplex/ws`, `haru:q8`, RTX 3060, a scripted client sending the 8 kHz recording in 20 ms chunks in real time,
  `leadFrames` 2, the reply played back through a simulated speaker that holds two frames):
  - A 45 s conversation (the 14 s question, then silence): coherent English answer ("A, lemon tart. ... C, strawberry tart ..."), the Whisper transcript of the received audio
    agrees with the model's text events; 337 frames, 0 late, 0 rebases, 0 dropped input samples; compute per frame median 65 ms, p99 99 ms, max 157 ms on a quiet card.
  - A 5-minute conversation (the question repeated with gaps; 2,250 frames, card at 2 to 10% utilisation before the start): server side **0 late frames, 0 rebases, 0 dropped
    user samples or reply frames**, compute median 67 ms, p99 96 ms, max 213 ms (inside the 400 ms a two-frame lead allows); the client's own playout simulation counted 2 of
    2,250 frames late, the worst by 141 ms (the client and the server shared the machine). The text turned repetitive late in the run ("strawberry, strawberry cake"): the
    model, not the pacing.
  - A 10-minute conversation after the review fixes of #972 (the question repeated with gaps, the recording sent at its own 8 kHz and resampled to 24 kHz; 4,499 frames;
    card at 9% utilisation before the start, the server's own work 14 to 44%): server side **0 late frames, 0 rebases, 1 silence frame, 0 dropped user samples (now counting
    what the pacer trims) and 0 dropped reply frames**, compute median 59 ms, p99 83 ms, max 223 ms against the 400 ms a two-frame lead allows; the client's playout simulation counted 7 of
    4,499 frames late, the worst by 100 ms (client and server on one machine). The model answered coherently in the telephone band; its text becomes a list of cake options with
    repeats late in the run.
  - The earlier "0 dropped" figures above came from counters that could not move (reply drops were never counted and trimmed audio was not); only the late and rebase counts
    of those runs stand. #972 fixed the counters and the review's two bugs (a bad input rate leaking the model, a server-ended conversation aborting the socket).
  - Not measured: lead 0 on the same run, a remote client (over a real network), a 4090.

- 2026-11-17, released codec, real weights, CPU F32 (`HaruCodecRealWeightsTests`, opt-in through `HARU_CODEC_REAL_DIR`): the
  `codec.*` byte range of `model.safetensors` @ `8d6e83bc` (1,374,784,002 B, which is 687,392,001 BF16 parameters; fetched by
  HTTP range, the whole-file sha256 not checked) against the upstream PyTorch codec loaded `strict=True` from the same
  bytes, on 6.05 s of an 8 kHz phone recording resampled linearly to 24 kHz (a clip of the HartsyPhone eval set,
  `ae91bf895267.wav`, 145,234 samples, ends mid-frame): whole encode 1.1e-5 relative, whole decode of the upstream latents
  2.3e-6, three streamed encode frames 2.7e-6, three streamed decode frames 4.2e-6. 1 m 47 s on the CPU backend.
- 2026-11-17, MeanFlow head, CPU F32 (`HaruMeanFlowHeadTests`): latents from the tiny checkpoint's hidden states and noise,
  un-normalized as the session does, 8.9e-7 relative to upstream. The same head with BF16 weights as stored stays within 1.2e-2
  of the F32 head. `VibeVoiceDiffusionHead` now runs on the same stack and scalar embedder; its output bits on a tiny random
  head are unchanged (`VibeVoiceDiffusionHeadGoldenTests`: bit-identical on the reference host, pinned before the move; the test
  keeps the values with a 1e-6 tolerance so it holds on other CPUs). Other step counts and guidance weights match upstream to the same
  bound (`haru_head_steps_expected.safetensors`, `tools/haru/head_steps_reference.py`).
- 2026-11-17, language model, CPU F32 (`HaruLmReferenceTests`): the stream-summed input (text embedding plus both projected
  latent streams, masks, `(raw + bias) * scale`), the trunk over the 22-position prompt in one call and then six single
  positions: hidden states 3.8e-6 relative to upstream, text logits of the six steps 8.6e-7, the F32 PAD/EOP logits 7.0e-7.
  The same fixture reran the codec (5e-7) and the head (6.1e-7).
- 2026-11-17, released `tokenizer.json` (sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`,
  `HaruTokenizerTests`, opt-in through `HARU_TOKENIZER_JSON`): the engine's loader reads it, `<|audio_pad|>` is 248076 and
  `<|audio_end|>` is 248071 as the config says, and a mixed English and Japanese system prompt encodes to the same 18 ids as
  the `tokenizers` library. The released config parses and passes `HaruConfig`'s checks.
- 2026-11-17, DRY penalty (`DryPenaltyStepTests`): the penalties equal the upstream sampler's on eight fixed histories (random,
  periodic with exempt gaps, longer than the window, allowed length 2, capped, one token, empty, only exempt tokens).
- 2026-11-17, the conversation loop, CPU F32, greedy (`HaruSessionReferenceTests`): prompt build, 512-position prefill, six user
  frames stepped, text and audio out, three runs (card and reference; empty prompt; speak-first with an EOP bias of 2). Every random
  draw of the upstream run is recorded and replayed in order (the posterior of the reference and of each user frame, the head noise),
  all draws are consumed, and **tokens and text are identical** in all three runs (7 frames each). Audio, un-clamped and speech-sized
  (peak 0.49-0.58), matches to 3.2e-5, 1.0e-4 and 2.7e-4 relative to peak. That is float noise fed back through the language model: the
  codec alone agrees to 5e-7. Reference preparation (silence trim, margin, last N seconds) is equal to upstream's, sample for sample.
  The tiny codec's output heads are scaled by 1e-3 (encoder) and 1e-4 (decoder) in the fixture so its audio is not clamped.
- 2026-11-17, **released weights**, CPU, the checkpoint verified against its pin (10,540,113,510 B, sha256 `ad2c3534...47c0fa`),
  upstream run in PyTorch with the same BF16 weights widened to F32 per call (`tools/haru/real_reference.py`), engine run on its CPU
  backend (`HaruRealWeightsTests`, opt-in through `HARU_REAL_DIR`; 1 m 24 s and 8 m 59 s):
  - fixed inputs, a 14-position prompt then 4 single positions: hidden states 5.1e-5 relative, text logits 4.8e-5, F32 PAD/EOP logits
    2.7e-5, MeanFlow head latents 9.5e-7;
  - a conversation: character card, a voice clip and a user recording from the HartsyPhone eval set (8 kHz phone speech resampled
    to 24 kHz), greedy, 16 frames, every random draw of the upstream run replayed (all 48 consumed): **tokens and text identical**
    (PAD, PAD, EOP, "Hello", ",", then silence), audio 1.9e-3 relative to peak. The model starts to speak by itself on the recording.
- Not run: a long generation (16 frames is 2.1 s; no Whisper check yet); any GPU run; the moved VibeVoice head on
  a GPU or in a real VibeVoice generation; wideband speech; GPU.

Regression net rebuilt for shared code (all CPU): `VibeVoiceCodecStreamingTests` (whole vs streamed, pinned decode),
`Qwen35HuggingFaceParityTests` (tiny Qwen3.5 trunk vs transformers, 2e-4; restored from `e9474bb06^`),
`SamplerChainGoldenTests` (pinned token digests of three configurations). Real-weight baselines (VibeVoice-1.5B speech
through Whisper, Qwen3.5 GGUF greedy digest) need weights that are not on the dev box and are still to be taken.
To rerun the real-weight codec check: fetch the `codec.*` range into a standalone safetensors file (`tools/haru/fetch_codec.py`), run the upstream codec
on a clip (`tools/haru/codec_reference.py`) to write `codec_real_expected.safetensors`, then `HARU_CODEC_REAL_DIR=<dir> HARTSY_REQUIRE_REAL_WEIGHTS=1 dotnet test
tests/HartsyInference.Audio.Tests -m:1 --filter FullyQualifiedName~HaruCodecRealWeights`.

## Haru-122B

`haru-122b` (`haru-122b:192e` for the 192-expert release) runs the same frame loop, head and codec on a `qwen35moe` trunk read from the GGUF release
`OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF` @ `36b30b108f1a864a13826b95a72dbe7d61132763`: 48 layers, hidden 3072, 32 query / 2 key-value heads of 256, 160 experts
(192 in the other release) of width 1024, top 8, one shared expert, 16 key / 64 value linear-attention heads, an untied BF16 head. The speech parts are the release's
`*-audio.safetensors` and `codec.safetensors`. Files and sha256 are in `Haru122bModel.Files`; the catalog entry carries the same hashes, and a test compares the two.

- **Router.** Experts are chosen on `logits + exp_probs_b.bias` and weighted by a softmax over the chosen experts' own logits (llama.cpp's `SOFTMAX_WEIGHT`); the bias moves the choice, never a weight. The expert count is read from the file's tensor shapes.
- **NVFP4 (GGUF type 40).** 64 values in 36 bytes: four UE4M3 block scales, then 32 nibble bytes. The host decoder (`Codec_NVFP4`) is pinned on all 256 scale bytes and every nibble by sha-pinned CPU tests; the CUDA kernel (`dequant_nvfp4_gguf_to_f16.cu`, source and PTX hashes pinned by a test) is meant to match it bit for bit. On the RTX 4090 (2026-12-16, head `ea50d87cb`) `Nvfp4GgufRealExpertCuda` (4 tests, real experts of the real file) passed: the device result equals the host codec on every expert checked (the first run's 27 experts were exact to 5.6e-8). `Nvfp4GgufCudaTests` (every scale byte and nibble) has not run on a device.
  Each projection also has an F32 `.scale` (per expert for a stack) that multiplies its output; it rides on the tensor as `Fp8ScaleFactor`, so the GEMM applies it after the multiply and the packed bytes are never touched. A `.scale` the loader cannot place is refused, not dropped.
- **Where the experts live.** Packed and mapped from the file (nothing widened or copied at load); `ExpertOffloadSetup.AttachDeviceOnly` gives a CUDA cache whatever the dense weights leave free, less 2.5 GiB. A miss uploads the packed expert and dequantizes it on the device (the backend's cast cache is switched off while the model is loaded, so an expert has no second, unbudgeted copy); `SupportsMoeExpertsGrouped` is false for NVFP4 because grouped GEMMs do not read a per-view scale.
- **What a backend needs.** CUDA only, with about 16 GiB in total (the dense trunk about 11.5 GiB, the head, projectors and codec 2.3 GiB, 2.5 GiB of working memory, room for one expert) before any expert cache. CPU, Vulkan and a device that is too small refuse at load, before any download, with the dense size, the working memory, the expert bytes (38 GiB for 160e) and the F32 size the experts would take (about 290 GB): there is no widened fallback. A device that cannot make the dense weights resident is refused too, not left to stream them every step.
- **Evidence.** Tiny checkpoint of the same structure against the upstream PyTorch modules, CPU, F32 (2026-12-16): the safetensors route is within 5.6e-6 and the GGUF route within 5e-5 *of upstream* (not of each other); the packed experts times their scale equal the folded F32 route exactly. Real weights ran on the RTX 4090 (see Speed). Still open: the tiny-model offload run on a device (`HaruGgufCudaTests`: uploads, hits, misses, evictions and bytes per step) and `Nvfp4GgufCudaTests`. The linear-attention weights whose value heads are reordered are copied at load (about 5.9 GiB in the real file, in the host memory plan), the experts are not.
- **Tokenizer.** The GGUF's own vocabulary (`tokenizer.ggml.*`, byte-level BPE, pre `qwen35`): the release's `tokenizer.json` has 26 added tokens (248044 to 248069) and lacks `<|audio_start|>` to `<|audio_pad|>` (248070 to 248076), while the GGUF has them as control tokens at the ids the config names. `tokenizer.json` is not a required file; `HaruPipeline.LoadGguf` takes one only for a GGUF without a vocabulary. On six texts (Japanese, English, the system prompt, the chat markers, mixed text, the special literals) both give the same ids.
- **Known difference: `*_exps.input_scale`.** Every expert stack has an F32 `input_scale` (one per expert) beside its weight `scale`. The engine decodes the packed weights and multiplies the weight `scale`; it ignores `input_scale` and does not quantise activations. In the runtime the GGUF was made for (llama.cpp master, read 2026-12-16, not run): the loader reads both scales and attaches them to the expert matmul, but the CPU path applies only the weight scale, the CUDA NVFP4 path applies the weight scale as the GEMM alpha and quantises activations with a scale it computes per token, and the one backend that reads the input scale (Vulkan) does so for F8_E4M3 weights only. So for NVFP4 that runtime carries the input scales and does not use them either; this was read from source, not measured.
- **Checked against the real release's small files** (`Haru122bReleaseFilesTests`, `Haru122bReleaseMemoryPlanTests`, opt-in with `HARU122B_HEADERS`, no weights): the real `config.json`, both GGUF headers (369 + 846 tensors, 43 metadata keys), the audio and codec safetensors headers, each as a sparse file of the real size. The trunk, head, codec and language model load from them (every tensor name, type and shape the pipeline asks for is there), the config's 256 experts give way to the file's 160, and the plan's numbers equal the headers (experts 37.97 GiB exactly; the rest 11.47 GiB).
- **Speed: runs and is correct, not real time (RTX 4090, 24 GiB, 55 GB host RAM, 2026-12-16, head `ea50d87cb`).** Three conversations of 300 frames (40 s) at temperature 0.7 with a character card and a reference voice: English seed 1, English seed 2, Japanese seed 1. The replies hold 7.5, 11.3 and 17.8 s of speech; the Japanese one answers the question (breakfast), the English ones talk in persona and pick up words of the question. A frame takes a median of 321, 326 and 394 ms against the 133 ms budget (p99 1.1-1.5 s); 298, 281 and 300 of 300 frames miss it; the first frame takes 116.5, 91.6 and 55.5 s. The cache holds 2,995, 2,365 and 2,765 experts (15.2, 12.0 and 14.0 GiB) and serves 58.2, 62.1 and 50.8 % of the routed experts; the rest are uploaded for the call (64,094 / 46,927 / 61,087 uploads, 324 / 238 / 309 GB, 0.8-1.1 GB per frame; the calling thread waited 394 / 154 / 146 s in all). Run A also read 73,440 MiB from disk: the process peaked at 54.9 GB working set (46.6 GiB of it the mapped file) in 55 GB of RAM, so the 38 GiB of experts do not stay resident next to the process. Peak device memory 22,498 of 24,082 MiB. Per-frame time is not yet split into page-in, copy, upload and compute; that measurement comes first in the speed work. The first 4090 run of the 122B produced silence; the cause was the test setup (greedy decoding, a one-line card, no reference voice), not the loader or the model.

## Costs and traps

- The tied head is BF16 `[248,320, 2,560]`. On the CPU backend `LinearTransB` widens a non-F32 weight to F32 on every call, about
  2.5 GB of allocation per projection, so a CPU run must project only the rows it needs: `HaruLm.Logits` takes the last `rows`
  rows of a hidden-state tensor, and the frame loop asks for one. PAD and EOP never go through the table; `StreamLogits` reads
  their two rows directly.
- `VibeVoiceAcousticTokenizerModel.Decode` tells channels-last `[B, T, D]` from channels-first `[B, D, T]` by `Shape[1] == VaeDim`. A
  whole-clip decode of exactly `VaeDim` frames (64 frames, 8.53 s, on the release; 16 on the tiny fixture) is read the wrong way
  with no error. The frame loop decodes one frame at a time (`Shape[1] == 1`), which is safe; a whole decode of that length must
  pass channels-first. Not fixed here: the class is shared by every VibeVoice model.
- `HaruLm` clamps its capacity to the model's `max_position_embeddings` and exposes the result as `Capacity`; the session reports
  a conversation that reaches it as done rather than failing inside the trunk cache.
- Where the session follows upstream on purpose: the DRY penalty is applied to the raw logits before the temperature divides them
  (`_emit` before `sample_token`), with PAD, EOP and EOS exempt; an EOS the model samples after the first frame is ordinary text, as
  upstream does not end the session on it. Where it differs: bytes of a half-finished character are given up when a gap starts or
  after four tokens, instead of being carried across the gap (`HaruStreamDetokenizer`); `Step` refuses to run after the last frame.

## Doc debt found

Commit `e9474bb06` ("clean house") removed every VibeVoice, Qwen3.5, Drama 3 and Clef test, `tools/fish_audio/*` and
`docs/Research/VOICE_AGENT_SESSION.md`. The Drama 3 evidence rows in `PARITY_VERIFICATION.md` and `MODEL_STATUS_AUDIO.md`
still cite tests and scripts that no longer exist, and `MODEL_STATUS_LLM.md` (Clef rows) cites `tools/clef` scripts. The
dead voice-session links and the `RealtimeScheduling` entry in `docs/Agents/AGENTS.md` were removed with this note.

## Open questions

- Whether the full 110 codec tensors equal VibeVoice-1.5B's (two compared).
- Why the model does not tolerate about 4% hidden-state error from Q6_K in generation, while Q8_0 (0.5% weight error) does, is not explained; no tensor or kernel to
  exclude was found (see Evidence, K-quant diagnostics). A longer-horizon sensitivity test (generation, not a prefill) would tell whether a mixed file exists.
- Tail latency on the 3060: a frame is over the 133 ms budget about 7% of the time under contention (see Evidence, per-stage profile); a live session needs an output buffer of two to three frames or a quieter card.
- Whether a mixed file (Q8_0 attention, Q6_K/Q5_K/Q4_K feed-forward) keeps the conversation: it does not (tried 2026-11-17, all three replies unintelligible), so the K-quants fail is in the feed-forward matrices too, not only the attention.
- Native BF16 on a GPU (its evidence so far is 16-frame token parity on the CPU, no GPU run) and on a larger card such as a 4090: not measured. The Q8_0 frame time on the 3060 is in Evidence.
- Behaviour on narrowband phone audio, behind RNNoise, and without headphones: untested upstream.
