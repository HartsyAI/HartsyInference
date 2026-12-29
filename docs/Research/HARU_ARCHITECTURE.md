# Haru speech-to-speech

Haru-4B and Haru-122B share a frame loop. Consult [audio status](../Checklists/MODEL_STATUS_AUDIO.md) for release and client support.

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

## Evidence

2026-11-17, Haru-4B CPU F32, released weights. A 16-frame greedy conversation replayed
48 upstream random draws with identical tokens and text. Audio error relative to peak was
1.9e-3. This covers 2.1 seconds. The codec-only comparison used a range of the checkpoint
without verifying its whole-file hash.

- 2026-11-17, released `tokenizer.json` (sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`,
  `HaruTokenizerTests`, opt-in through `HARU_TOKENIZER_JSON`): the engine's loader reads it, `<|audio_pad|>` is 248076 and
  `<|audio_end|>` is 248071 as the config says, and a mixed English and Japanese system prompt encodes to the same 18 ids as
  the `tokenizers` library. The released config parses and passes `HaruConfig`'s checks.

On an RTX 3060, the Q8_0 route missed the 133 ms frame budget about 7% of the time
under contention. Buffer two to three frames. Q6_K degraded generation despite roughly
4% hidden-state error. Keeping Q8_0 attention with Q6_K, Q5_K or Q4_K feed-forwards
still gave unintelligible replies. Compare long generations before selecting precision.

## Haru-122B

`haru-122b` (`haru-122b:192e` for the 192-expert release) runs the same frame loop, head and codec on a `qwen35moe` trunk read from the GGUF release
`OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF` @ `36b30b108f1a864a13826b95a72dbe7d61132763`: 48 layers, hidden 3072, 32 query / 2 key-value heads of 256, 160 experts
(192 in the other release) of width 1024, top 8, one shared expert, 16 key / 64 value linear-attention heads, an untied BF16 head. The speech parts are the release's
`*-audio.safetensors` and `codec.safetensors`. Files and sha256 are in `Haru122bModel.Files`; the catalog entry carries the same hashes, and a test compares the two.

- **Router.** Experts are chosen on `logits + exp_probs_b.bias` and weighted by a softmax over the chosen experts' own logits (llama.cpp's `SOFTMAX_WEIGHT`); the bias moves the choice, never a weight. The expert count is read from the file's tensor shapes.
- **NVFP4 (GGUF type 40).** 64 values in 36 bytes: four UE4M3 block scales, then 32 nibble bytes. The host decoder (`Codec_NVFP4`) is pinned on all 256 scale bytes and every nibble by sha-pinned CPU tests; the CUDA kernel (`dequant_nvfp4_gguf_to_f16.cu`, source and PTX hashes pinned by a test) is meant to match it bit for bit. On the RTX 4090 (2026-12-16, head `ea50d87cb`) `Nvfp4GgufRealExpertCuda` (4 tests, real experts of the real file) passed: the device result equals the host codec on every expert checked (the first run's 27 experts were exact to 5.6e-8). `Nvfp4GgufCudaTests` (every scale byte and nibble) has not run on a device.
  Each projection also has an F32 `.scale` (per expert for a stack) that multiplies its output; it rides on the tensor as `Fp8ScaleFactor`, so the GEMM applies it after the multiply and the packed bytes are never touched. A `.scale` the loader cannot place is refused, not dropped.
- **Tokenizer.** The GGUF's own vocabulary (`tokenizer.ggml.*`, byte-level BPE, pre `qwen35`): the release's `tokenizer.json` has 26 added tokens (248044 to 248069) and lacks `<|audio_start|>` to `<|audio_pad|>` (248070 to 248076), while the GGUF has them as control tokens at the ids the config names. `tokenizer.json` is not a required file; `HaruPipeline.LoadGguf` takes one only for a GGUF without a vocabulary. On six texts (Japanese, English, the system prompt, the chat markers, mixed text, the special literals) both give the same ids.
- **Known difference: `*_exps.input_scale`.** Every expert stack has an F32 `input_scale` (one per expert) beside its weight `scale`. The engine decodes the packed weights and multiplies the weight `scale`; it ignores `input_scale` and does not quantise activations. In the runtime the GGUF was made for (llama.cpp master, read 2026-12-16, not run): the loader reads both scales and attaches them to the expert matmul, but the CPU path applies only the weight scale, the CUDA NVFP4 path applies the weight scale as the GEMM alpha and quantises activations with a scale it computes per token, and the one backend that reads the input scale (Vulkan) does so for F8_E4M3 weights only. So for NVFP4 that runtime carries the input scales and does not use them either; this was read from source, not measured.
- **Checked against the real release's small files** (`Haru122bReleaseFilesTests`, `Haru122bReleaseMemoryPlanTests`, opt-in with `HARU122B_HEADERS`, no weights): the real `config.json`, both GGUF headers (369 + 846 tensors, 43 metadata keys), the audio and codec safetensors headers, each as a sparse file of the real size. The trunk, head, codec and language model load from them (every tensor name, type and shape the pipeline asks for is there), the config's 256 experts give way to the file's 160, and the plan's numbers equal the headers (experts 37.97 GiB exactly; the rest 11.47 GiB).

On an RTX 4090 (24 GiB, host 55 GB, `ea50d87cb`, 2026-12-16), three 300-frame
conversations used temperature 0.7, a character card and reference voice. Median frame
times were 321/326 ms (English seeds 1/2) and 394 ms (Japanese seed 1). All exceed
133 ms. Cache hit rates were 58.2/62.1/50.8%. Separate disk page-in, expert upload
and compute before attributing that cost.

## Open

Compare all 110 codec tensors to VibeVoice-1.5B (two sampled). Check sustained native BF16
on GPU, phone audio, RNNoise and microphone feedback independently.
