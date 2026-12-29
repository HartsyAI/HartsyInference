# Speech, music, codecs and signal encoders

[Parity index and scope](../PARITY_VERIFICATION.md)

## TTS and voice isolation

### Inworld Voice Isolator (tiny random weights)

🔬 Upstream `inworld-ai/voice-isolator` c73b3fab PyTorch 2.7.1 CPU F32 vs the C# network, 2026-11-24, width 16 / 3 blocks / 2 bands at 1.6 kHz, random N(0, 0.2) weights.

Offline single pass 6.0e-8, offline 3-window render with crossfade 6.0e-8, causal stream plain 7.5e-8, windowed two-lane stream 6.0e-8, whole-clip causal forward against the upstream plain stream 7.5e-8 (max abs, tolerance 1e-4).

Random weights test the arithmetic and the stream state handling, not the trained behaviour. A stream-versus-whole-clip test earlier found a `ForRanges` argument bug that left every spectral bin past the first 4096 of a clip uncorrected.

Test `VoiceIsolatorTinyReferenceTests` (`VOICE_ISOLATOR_TINY_REF`); dump `tests/python-reference/voice_isolator/dump_tiny_reference.py` on the reference image. Real weights: see the next row.

### Inworld Voice Isolator (real weights)

🔬 Upstream `inworld-ai/voice-isolator` `9b0285b3…`, golden fixtures `tests/fixtures/{offline,realtime_stream}_{3s,11s}` (upstream c73b3fab), CPU F32, tolerance 1e-4, run 2026-11-26 through `VoiceIsolatorGoldenParityTests` on origin/main `69e66e1b2`, 4/4 pass.

Max abs / relRMS: offline 3 s (144000 samples) 1.937e-7 / 1.842e-7; offline 11 s (528000) 2.161e-7 / 1.736e-7; realtime stream 3 s 5.709e-7 / 4.598e-7; realtime stream 11 s 5.709e-7 / 3.076e-7.

Checkpoint sha256: `denoiser.safetensors` `647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53`, `denoiser_realtime.safetensors` `76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f`.

Limits: the test drives `VoiceIsolatorRenderer` and `VoiceIsolatorStream` with fixture settings, not the engine `VoiceIsolatorRunner` or CLI path (window 600, crossfade 200, 0.5 s pushes); `fx separate sample_14.wav` not re-run on this build; the same four golden cases on the 3060 (CUDA and Vulkan, `VoiceIsolatorGoldenParityTests` device cases, 2026-11-26) all pass at the 1e-4 tolerance, timings in [VOICE_ISOLATOR_ARCHITECTURE.md](../../Research/VOICE_ISOLATOR_ARCHITECTURE.md); the same class also passed 12/12 on the RTX 4090 on 2026-12-04, engine main `cd1651d31`, including Vulkan (no per-case errors recorded; see [engine checks](Engine.md)); the STFT is host-only on every backend; no F16 or BF16.

Log: `.claude/run-outputs/golden_main/golden.log` in the verifying worktree. Listening check (the user, by ear, 2026-11-26): the offline voice and background from the CUDA device-route run were confirmed, and so were the realtime voice and background from the earlier CPU-routed run.

Realtime device-route outputs have not been heard. See the status row for the file hashes.

### Kyutai TTS

🔬 (tts-1.6b-en_fr)

backbone 1.3e-4 · depformer 32/32 tokens · conditioner ~1e-8 · forward_text 2.6e-6 · scheduler exact · KV-cache StepForward 1.3e-4

All numerical cores + loop logic verified. Greedy end-to-end codes diverge after cb-0 by **numerical argmax cascade** (not a bug). Mimi DSM decode evidence is recorded in [audio status](../MODEL_STATUS_AUDIO.md#kyutai-tts).

End to end, 2026-10-15, Whisper medium, gate 01-05, engine through Swarm against moshi 0.2.13 (expresso voice `ex03-ex01_happy_001_channel1_334s`, cfg 2.0, audio temperature 0.6, `n_q` 32), 12 seeds: engine 0.061, upstream 0.118 (n=60 each); [results](../../../benchmarks/results/2026-10-15_tts_audit_followup.md).

### GPT-SoVITS v2

✅ HuBERT 1.07e-5 · s1 GPT (golden-fixed) · s2 SoVITS (3 goldens) · EN end-to-end → 32 kHz · EN text frontend exact (119/119 fixture lines, 3000/3000 seeded stress lines, cut segments and prompt phones)

English path end-to-end on real `lj1995` weights.  Frontend: `GptSoVitsEnglishFrontendParityTests` against `tools/parity/gptsovits_frontend_dump.py`.

Recorded before the MRTE cross-attention moved to the shared attention layer (PR 1010): not rerun since, and on CUDA that attention now multiplies in TF32, with no real generation yet.

### IndexTTS-2.5 GPT decode + reference conditioning

✅ Real weights vs upstream index-tts d9e41aa, CPU F32, 24 kHz test clip, 2026-10-14. Teacher-forced GPT with upstream's conditioning: every block, `ln_f` and logit row ≤ 1.8e-6 relative, no argmax flip over 26 + 45 steps.

Conditioning from upstream's own 16 kHz audio: CAM++ style 5.5e-6, w2v-bert `spk_cond_emb` 2.7e-5 / `emo_cond_emb` 6.2e-6 (221 rows), emovec 7.9e-5. From `PrepareReference` on the clip: style 3.5e-5, `spk_emb_proj` 1.3e-5, emovec 1.4e-3 (soxr stand-in). Greedy and 3-beam codes equal upstream's for both lines.

Fixed: CAM++ partial context window divisor (style 9e-2), w2v-bert odd frame dropped instead of padded and masked (220 vs 221 rows), emotion vector built from the 22.05 kHz chain instead of the direct 16 kHz load (6.4e-2), soxr roll-off.

Tests `IndexTts25GptDecodeParityTests`, `IndexTts25BeamParityTests` (`INDEXTTS25_GPT_DECODE_DUMP_DIR`, `INDEXTTS2_BEAM_REF_WAV`); dump `tools/parity/indextts25_gpt_decode_dump.py`.

Recorded before the perceiver's and the conformer's attention moved to the shared attention layer (PRs 1010 and 1013): this parity with upstream was not rerun since, and on CUDA that attention now multiplies in TF32.

A real generation with the change on the RTX 4090 (CUDA and the CPU backend, 2026-11-21) gives audio identical to the base's, with the new attention calls shown executing.

The `soxr_hq` stand-in figures here predate the 2026-11-26 filter change ([resampler measurements](../../Research/KIM_VOCAL2_SEPARATOR.md)); not re-run on the model.

### IndexTTS-2.0 stage parity

✅ Real weights vs upstream index-tts d9e41aa (`infer_v2.py`), CPU F32, 24 kHz test clip, 2026-10-14.

Each stage fed upstream's input: w2v-bert features 5.1e-6 (221 frames, odd-padded), `spk_cond_emb` 2.7e-5, `emo_cond_emb` 6.4e-6, CAM++ style 5.6e-6, speaker latents 2.0e-5, base / default emovec 1.3e-6 / 3.2e-6, second pass 4.5e-7, DiT estimator (steps 1/13/25) ≤ 1.3e-6, 25-step CFG solve 3.7e-7, BigVGAN 1.5e-5.

Greedy codes equal upstream's at repetition penalty 1 (89/89) and 10 (100/100), with no argmax flip teacher-forced (24 steps, logits ≤ 6.9e-7). From `PrepareReference` on the clip: resample 2.4e-3 (22.05 kHz) / 1.6e-5 (16 kHz) / 1.9e-3 (emotion 16 kHz), style 3.5e-5, speaker latents 2.3e-5, default emovec 1.4e-3.

Fixed: S2Mel WaveNet convs zero-padded where upstream's `SConv1d` reflects (DiT step 1 1.5e-2, CFG solve 5.3e-3); w2v-bert odd-frame pad value 0 instead of `padding_value` 1 (masked, no output effect). Test `IndexTts2V20PythonParityTests` (`INDEXTTS2_PARITY_DIR`); dump `tools/parity/indextts20_parity_dump.py`.

Recorded before the perceiver's and the conformer's attention moved to the shared attention layer (PRs 1010 and 1013): this parity with upstream was not rerun since, and on CUDA that attention now multiplies in TF32.

No real generation of the changed code yet: one base request ran on the RTX 4090 (2026-11-21) and none with the change. The `soxr_hq` stand-in figures here predate the 2026-11-26 filter change ([resampler measurements](../../Research/KIM_VOCAL2_SEPARATOR.md)); not re-run on the model.

### Chatterbox

✅ (ResembleAI)

S3Gen enc 2.6e-6 · dec 4.4e-5 · vocoder 1.6e-5 · perceiver 1.5e-6 · T3/VE/tokenizer

Full S3Gen rewrite (== CosyVoice2); end-to-end on CUDA. Supersedes the old "not real-weight validated" note.

### Chatterbox zero-shot conditioning

✅ Real weights vs upstream chatterbox 5de7a54, CPU F32, 4.4 s 24 kHz Kokoro clip, 2026-10-14. On upstream's own librosa 16 kHz samples: voice-encoder cos 1.000000, T3 cond tokens 111/111. `embed_ref` from the 24 kHz clip: prompt tokens 110/110, prompt mel 6.2e-5, x-vector cos 1.000000.

From the clip through the soxr stand-in: voice-encoder cos 1.000000, T3 cond tokens 109/111. S3Gen flow from upstream's dumped noise (8 tokens): mel 1.1e-5. Teacher-forced T3 logits with the engine-derived conditioning: ≤ 7.2e-4 over 21 + 30 + 39 steps ("Yes." ×2, "Okay, see you.").

Fixed: S3 tokenizer mel used a 512-point FFT (88/111 and 78/110 tokens), flow mel a 2048-point FFT and no `+1e-9` under the sqrt (0.57), voice encoder a 512-point FFT, 80-frame partial step instead of rate 1.3's 77 and no 20 dB silence trim (cos 0.983); together the T3 logits were off by 15-17.

The flow solver stepped a uniform time grid instead of the cosine one (mel 2.5 off, louder). The full-length 16 kHz copy is librosa soxr_hq upstream and the long-sinc stand-in here; upstream's own torchaudio copy flips 18/111 of those tokens.

Test `ChatterboxZeroShotParityTests` (`CHATTERBOX_ZS_REF_DIR`); dump `tools/parity/chatterbox_zeroshot_dump.py`. The `soxr_hq` stand-in figures here predate the 2026-11-26 filter change ([resampler measurements](../../Research/KIM_VOCAL2_SEPARATOR.md)); not re-run on the model.

### Qwen3-TTS

✅

bit-exact · CustomVoice 1.7B end to end, 2026-10-15, Whisper medium, gate 01-05, speaker Ryan, language Auto, 4 seeds: engine 0.072 against qwen-tts 0.1.1 0.095 (n=20 each)

RoPE split-half + byte-level tokenizer fixes. ; [results](../../../benchmarks/results/2026-10-15_tts_audit_followup.md).

### Piper

✅ (VITS)

corr 0.9998 vs onnxruntime

7 VITS bugs fixed (affect all VITS).  Phonemization (espeak) is the only gap.

### Kokoro

✅ (StyleTTS2)

~1e-4 (CUDA path) · end-to-end prosody vs official `KModel` (CPU, `af_heart`, 3 sentences): durations identical, F0 maxAbs ≤ 0.001 Hz, energy exact · G2P word agreement with misaki: en-us 98.7% (527 sentences), en-gb 98.6% (300); es 99.9%, fr-fr 99.6%, it 100%, pt-br 100%, hi 99.5% vs `EspeakG2P` (`KokoroEspeakParityTests`, 475 sentences)

Added `audio_leaky_relu`/`audio_adain1d` CUDA kernels. Vocoder DSP is pure C#.  Prosody: `KokoroProsodyParityTests` + `tools/kokoro/prosody_reference.py` (alpha.249 fixed the F0/N input and voice-pack row; the earlier ~1e-4 was per-module and missed both).

### CosyVoice 2

✅

e2e whisper word-perfect (real `llm.pt`+`flow.pt`+`hift.pt`); S3/CAM++ == Chatterbox S3Gen (shared frozen)

Full zero-shot clone on real CosyVoice2-0.5B weights; Swarm-deployed 2026-07-17. LM/flow/vocoder default key maps confirmed; frozen S3+CAM++ from chatterbox `s3gen.safetensors` (CosyVoice ONNX fuses BN / mangles names).

### CosyVoice 2 zero-shot prompt

✅ Real weights vs upstream CosyVoice 074ca6d `frontend_zero_shot`, CPU F32, 4.4 s 24 kHz Kokoro clip, 2026-10-14: prompt speech tokens 110/110, prompt mel (after the `min(frames / 2, tokens)` cut, 220 frames) 7.0e-5, CAM++ embedding cos 1.000000. The flow shares Chatterbox's cosine-grid check.

Fixed with Chatterbox's: S3 tokenizer and flow mels at rounded FFT sizes, no prompt cut, Kaiser resampler instead of torchaudio's, uniform solver grid. Test `CosyVoice2ZeroShotParityTests` (`COSYVOICE2_ZS_REF_DIR`); dump `tools/parity/cosyvoice2_zeroshot_dump.py`.

### CosyVoice 2 long reference

✅ Real weights vs upstream CosyVoice 074ca6d `inference_zero_shot` (CPU F32, offline wetext), two 30 s 44.1 kHz conversational clips and prefix cuts of them, Whisper medium oracle, 2026-10-15. The prompt matches on the 30 s clip: speech tokens 750/750, prompt mel 3.2e-4, CAM++ embedding cos 0.999999.

Engine and upstream fail alike: clean to 15 s (17 s read speech also clean), words dropped from the end of the text at 19 to 21 s, babble or one sentence from 24 to 26 s. The same words are dropped on the same takes (13 of 13 on one). Sample rate (16, 24, 44.1 kHz), a 77-word text and a verbatim transcript change nothing.

Limits: one clip pair, mostly one seed.

A model limit, not an engine defect: `CosyVoiceReferenceGuard` refuses a reference over 20 s and warns over 15 s. Upstream's cross-lingual mode (no LM prompt) is clean on the same clips. Record `benchmarks/results/2026-10-15_cosyvoice2_long_reference_test.md`; the prompt row's test and dump cover the conditioning.

### CAM++ segment pooling (Chatterbox, CosyVoice 2)

✅ Real weights (`s3gen.safetensors`), CPU F32, 11 s JFK clip, 2026-10-14, chatterbox 5de7a54 / CosyVoice 074ca6d / onnxruntime 1.26. Chatterbox (PyTorch `CAMPPlus`, torch divisor): 1.2e-6 from upstream's fbank, 4.3e-6 from the clip. CosyVoice 2 (`campplus.onnx`, `ORT_ENABLE_ALL`, divisor 100): 1.4e-6 / 4.2e-6.

The two runtimes differ by 7.0e-2; `ORT_DISABLE_ALL` matches PyTorch.

Fixed: Chatterbox used the ONNX divisor. Test `CamPlusSegmentPoolParityTests` (`CAMPPLUS_SEGMENT_POOL_DUMP`); dump `tools/parity/campplus_segment_pool_dump.py`.

### F5-TTS

✅ (v1 Base)

DiT velocity corr 1.0 (maxAbs 2e-5) · full CFM sample-loop generated mel corr 1.0 (maxAbs 7e-5) · Vocos corr 0.9999

Flow-matching DiT + Sway-Euler + cond-anchored CFG, all bit-exact vs the upstream `DiT`/`CFM.sample`.

### ZipVoice

✅ (k2-fsa)

Zipformer backbone cosine 1.0 (2026-07-19). Front end and flow against upstream k2-fsa/ZipVoice 2f7326f (piper_phonemize 1.5.0, CPU dumps), 2026-10-15, sweep reference clip: prompt samples 97,078 / 97,078 and RMS identical, 379 mel frames, mel relative L2 1.0e-6; target length 400/400 (float32), chunker 112/112, normalizer 133/133 lines and 4,000/4,000 random strings, clause structure 3,000/3,000 (lexicon), pydub silence 18/18 SHA-1; token word agreement 93.7% on the cached espeak data (95.5% on piper's).

End to end, Whisper medium, engine through Swarm: gate rows 02-05 0.000 on every take (upstream 0.000, 12 seeds), row 01 `Yeah` 8/8 (upstream 11/12), durations within a median 3.5%.

Fixed: British `en` espeak voice (now `en-us`), clause and mark structure, grapheme-cluster symbols, no text normalizer, windowed-RMS reference trim, double-precision length, no chunking.

Limits: the espeak port reads about 5% of words differently from piper's build (acronyms, `km`/`pm`, `ok`, symbols); the diagnostic rows differ on exactly those words; Chinese not ported; network-level tensors were not re-dumped (the backbone check is the 2026-07-19 one).

Tests `ZipVoiceFrontendParityTests`, `ZipVoiceAudioParityTests`; dump `tools/parity/zipvoice_frontend_dump.py`; [results](../../../benchmarks/results/2026-10-15_zipvoice_upstream_ab.md).

### MiniMax Music 3

✅ **Prompt**: assembled string + 58 token ids exact. **AR stage** (teacher-forced, 8 frames): frame hiddens **corr 1.00000000, meanAbs 6.8e-7** — and the first emitted frame correlates 1.000000 with the reference's SECOND capture vs 0.3676 with its first, which is the frame-0 skip proving itself.

**Condition encoder** meanAbs 5.2e-5 (corr 0.99999996) at the real 200-frame window size. **DiT** full 36-layer stack meanAbs <1e-3 on CPU; on CUDA meanAbs 1.1e-3 corr 0.9999987. **Vocoder** maxAbs <1e-4, left/right distinct.

**Flow stage** (reference frame hiddens + forced noise, 2 windows): per-window latents corr 0.9999990, stitched audio corr 0.9999963.

**Read that number narrowly** — the dump's frame hiddens are `torch.randn`, not real autoregressive output, so it proves the flow stage reproduces the reference *given identical conditioning*; it says nothing about whether the audio is musical.

**End-to-end output is confirmed by ear** (25 s, structured caption): real music with intelligible sung lyrics. Still not covered by any number above: the autoregressive loop free-running.

Every AR number here is teacher-forced, which bypasses sampling entirely, and the flow numbers use synthetic conditioning — so nothing in this row is evidence that an end-to-end generation sounds right.

That gap let a second lost-GPU-residency bug (the depth decoder's `merged` reshape, fixed 2026-08-14) reach real generations and produce noise while every test stayed green.

Reference: diffusers PR #14456 @ `dafe3733`, dumped by `tests/python-reference/dump_minimax_music3_reference.py` (`components`/`flow`/`flowprobe`/`ar`).

The flow stage first measured corr 0.870: `Tensor.Reshape` reads `DataPointer`, which syncs a device tensor to the host and returns a HOST pointer, so roping q/k through a reshaped view left the device copy un-rotated and CUDA ran attention with no rotary while CPU was correct.

Allocating q/k/v at the rank-4 shape the rotary op wants cut the DiT's error 36x.

### HeartMuLa

✅ (oss-3B)

**LM**: backbone+c0 head argmax exact (corr 0.9996) · depth decoder cb1–7 corr 0.9998 (6/7 argmax; the 1 flip = bf16 tie).

**HeartCodec** (rewritten this session): flow-match **estimator corr 1.000000 (maxAbs 1e-5)** + **ScalarModel waveform decoder corr 1.000000 (maxAbs 2e-5)** vs `heartlib` (both 0-missing keys); full decode → finite 48 kHz audio. Runs correctly on **CUDA** too (estimator corr 1.0 vs CPU; full decode 89 s vs 150 s CPU).

LM (CSM-shaped, torchtune llama3_2) reconciled via `HeartMulaCheckpointConverter`. **HeartCodec rewritten to the real arch** (`HeartCodecRvq` + `HeartCodecEstimator` = 24×1536+6×3072 adaLN-single DiT + `HeartCodecScalarModel` SQ-Codec, 818 keys); 2 bugs fixed (see below).

RVQ embed-lookup + cond Linear + nearest-upsample + deterministic Euler+CFG loop are trivial → full decode verified by composition. Codec uses manual host loops → CPU/CUDA both run; full GPU-residency (manual loops → backend ops) is a perf-only follow-up.

Probes: `/tmp/codecprobe` (estimator/ScalarModel/CUDA parity), `/tmp/hmprobe` (LM); oracle `/tmp/heartlib`.

### ResembleEnhance

🔬 components / ✅ e2e

Synthetic module checks; real-weight load/e2e recorded 2026-07-24

Full numerical parity pending; [audio status](../MODEL_STATUS_AUDIO.md) records output checks and performance limits.

### Spark-TTS-0.5B

✅ LM logits corr 1.0 (top-1 100%) · greedy tokens 32/32 global + 179/179 semantic · BiCodec z_q/d_vector/prenet/wav all corr 1.0

Fully in-engine controllable mode (`SparkTtsPipeline.SynthesizeControllable`). BiCodecDecoder rewritten (factorized VQ, FSQ d-vector flatten, AdaLN PreNet); reuses `DacDecoder` (added dim-0 weightnorm + explicit-kernel opt-ins).

Re-checked 2026-10-14 (CPU F32, upstream 2f1ea90, transformers 4.57.6): first-step top-20 logits within 1.2e-4 and 50/50 greedy ids on the controllable numbers prompt (`SparkTtsLmParityTests`); prompt ids 33/33 after the tokenizer moved to the Qwen2 split regex (before: 24/33, ` $`, ` (`, ` '`, ` --` split wrong; `SparkTtsPromptParityTests`).



### MeloTTS

✅ (English-v3)

g2p ids exact · BERT features rmse 0.0 · text-enc + DP corr 1.0 · audio corr 0.9993 (len exact)

Real-weight e2e in pure C#. `MeloTts` facade (LoadFromFiles/LoadAsync/SynthesizeText). Built VitsFftBlock + VitsTransformerFlow.

### Fish Audio Drama 3

🔬 Tiny random checkpoint vs fish-speech `fish_omni` 5415669 (`FishOmniBackbone` + `FishOmniAudioDecoder`, CPU F32): prompt hidden states 7.6e-6 · main-token logits 1.6e-6 · teacher-forced tower logits 7.2e-7 · hidden state after a fed frame 1.8e-6 · fused and per-expert layouts identical · chunked prefill bit-identical · GPTQ → Q4_0 bit-exact

Found while building it: `Qwen35Model` never advanced its KV cache after prefill (with the fix reverted, the post-frame hidden state is off by 0.18), and `ResetState` read the previous run's device recurrent state back.

Oracle `tools/fish_audio/drama3_reference.py`; tests `FishAudioDrama3ParityTests`, `FishAudioDrama3PipelineTests`, `GptqInt4CodecTests`. Not covered: the real checkpoints, any GPU backend, the FP8 → Q8_0 error on real weights.

### FishSpeech 1.5

✅ DualAR LM verified: slow (24-layer) logits corr 1.0 · fast depth-LM (4-layer) corr 0.9999. Firefly-gan-vq codec DECODE corr **1.000000** · maxAbs **5.0e-6** vs fish-speech v1.5.1 (real `firefly-gan-vq-fsq-8x1024-21hz-generator.pth`), every decode sub-stage bit-exact (FSQ dequant → ConvNeXt upsample → SiLU HiFi-GAN).

LM done. CODEC REWRITTEN to the real arch: `FireflyOps` (FishConvNet causal-constant-pad conv + FishTransConvNet right-trim transpose conv + weight-norm fuse handling `parametrizations.weight.original0/1`), `FireflyConvNeXtBlock` (depthwise conv → channels-last LayerNorm → GELU(erf) MLP → LayerScale → residual), rewrote `FireflyQuantizer` (grouped FSQ: 8 groups × `project_out` 4→64, concat → 2× ConvNeXt upsample) and `FireflySiluGenerator` (conv_pre → 5× [silu, FishTransConvNet up, ParallelBlock=mean of 3 ResBlock1] → conv_post → tanh; `resblocks.{i}.blocks.{k}` nesting, convs2 shares branch dilation).

Two bugs found: (1) the entire wrong-arch layout (expected nonexistent `fc_post`/flat keys); (2) the FSQ index→code uses `preserve_symmetry=True` (`code = digit·2/(L-1) − 1`), NOT the `half_width=L//2` convention in `Codecs.Fsq`.

Oracle `dump_firefly_reference.py` + per-stage `dump_firefly_stages.py` (vendored `fsmod/`); tests `FireflyCodecParityTests` + ~~FireflyStageDebugTests~~.

### Dia-1.6B

✅ **Swarm e2e word-correct 2026-07-15 (10/10, all 3 turns, EOS-stops 11.4s).** Full transformer corr 1.0: encoder (12L) + decoder (18L, cross-attn / 9-ch / fused head); DAC-44k decode corr 1.0 (`DacParityTests`).

**Layer-diff A/B vs the nari `dia` package confirmed the forward/sampling/EOS/RoPE/masking are all faithful** — the long-standing "loops *Hello there* / garbage across seeds" was **NOT a port bug: it was the WRONG CHECKPOINT.** The old `nari-labs/Dia-1.6B` release degenerates; the current **`nari-labs/Dia-1.6B-0626`** (drop-in — identical 343 keys/shapes, different weight values, decoder-embed corr 0.297 between the two) produces the full dialogue and self-terminates via EOS.

Fix = extension repo `Dia-1.6B`→`Dia-1.6B-0626` (ships `pytorch_model.bin`); no engine change.

DenseGeneral transpose adapter + split-half RoPE + attn scale 1.0 + mlp/logits rename + KV-cache `AdvanceLength` fix (all pre-existing + correct). **LESSON: check the checkpoint version/source before a deep layer-diff — the reference and engine must load the *same* weights.**

### Orpheus 3B

✅ LM backbone (Llama-3.2-3B → `Qwen2Model`/`GenericTransformer`) teacher-forced logits **argmax 12/12 exact** · corr **0.9986** vs `LlamaForCausalLM` (unsloth/orpheus-3b-0.1-ft, ungated mirror) on **CUDA** (3060, bf16 GPU-resident); SNAC codec decode already ✅. End-to-end verified (only stochastic sampling is non-bit-matchable).

bf16 reference (CPU bf16 matmul, ~6 GB) → ~1e0 abs logit noise over 28 layers is expected; the greedy-argmax exact match is the functional gate.

Config (3072/28/24/8 GQA/8192/vocab 156940/RoPE θ500000 + **llama3 NTK scaling factor 32**) confirmed against the real `config.json`; `RopeScaling` IS wired through `Qwen2Model`→`GenericTransformer` (the "not applied" notes were stale). C# loads HF safetensors shards directly; `CudaBackend(0, ptxDir)` + `vram.lowVram`.

Oracle `tests/python-reference/orpheus_reference/`; test ~~OrpheusParityTests~~ (gated on CUDA + `ORPHEUS_DIR` + `ORPHEUS_REF`). Proves the GenericTransformer Llama path on a 3B model on the 3060 → unblocks CSM/Bark.

### Bark

✅ (suno)

All 3 GPT stages teacher-forced logits **argmax exact** vs `transformers` BarkModel (suno/bark): semantic 6/6 (corr 0.99992), coarse 6/6 (corr 1.0), fine cb=2 6/6 (corr 0.99993); EnCodec-24k codec decode already ✅.

End-to-end verified (only stochastic sampling non-bit-matchable): 2026-10-15, Whisper medium, gate 01-05, 12 seeds, engine 0.240 against `transformers` BarkModel with the hub `generation_config.json` 0.228 (n=60 each, bootstrap 95% interval of the difference -0.105 to +0.131); both lose the paragraph to the ~14 s window; suno's package was read, not run ([results](../../../benchmarks/results/2026-10-15_tts_audit_followup.md)).

3 bugs fixed: (1) **bias-free LayerNorm** — HF `BarkLayerNorm` uses `bias=False` (only `.weight` keys), but `GptBlock`/`GptBackbone` required `.bias` → KeyNotFound; now zero-bias fallback (`GptBlock.LoadBiasOrZero`). (2) fine stage key `input_embeds_layer`→`input_embeds_layers` (plural).

(3) fine embed-sum off-by-one — HF sums codebooks `[0, codebook_idx]` **inclusive** (the predicted slot holds a 0 placeholder); `Refine`/`DebugLogits` now sum `pred+1`. Also noted: fine `lm_heads.{i}` are weight-tied to `input_embeds_layers.{i+1}`. Oracle `tests/python-reference/bark_reference/`; test ~~BarkParityTests~~.

### VibeVoice / NeuTTS / StyleTTS2

mixed

See [audio status](../MODEL_STATUS_AUDIO.md) and model-specific rows

Older blanket unverified/phoneme-blocked claims were superseded by recorded e2e work; do not generalize verification across modes.

### EnCodec 24 kHz

✅ (Bark codec)

DECODE corr **1.000000** · maxAbs **1.4e-5** vs `transformers` EncodecModel (facebook/encodec_24khz), every SEANet decoder stage bit-exact (per-stage dump).

Root cause was NOT the causal path: the 24/48 kHz checkpoints set `use_conv_shortcut=True` so every SEANet residual block has a **learned 1×1 conv on the skip path** (`...shortcut.conv.conv.*`), but `SeaNetBlock` hardcoded an identity skip → divergence began exactly at the first ResnetBlock (stage_04 corr 0.55) while the initial-conv/LSTM/transpose stages were bit-exact.

Fix: `SeaNetBlock` now auto-detects the shortcut by checkpoint key presence and applies `Conv1d(dim→dim,k=1)` to the residual; absent keys (32/16 kHz) keep the validated identity skip. Oracle `dump_encodec24_reference.py` + per-stage `dump_encodec24_stages.py`; tests `EnCodec24ParityTests` + ~~EnCodec24StageDebugTests~~.

### DAC 44.1 kHz codec

✅ (Spark/Dia/IndexTTS/Higgs)

decode corr **1.000000** · maxAbs **6.4e-7** vs a torch oracle on the real `descript-audio-codec` 44 kHz weights (CPU f32)

Standalone confirmation of the factorized-RVQ decode + snake decoder + final tanh (previously only validated indirectly via Spark BiCodec). Test `DacParityTests` (gated `DAC_WEIGHTS_PATH` + `DAC_REF_IO`), oracle `tests/python-reference/dac_reference/`.

### SNAC 24 kHz codec

✅ (Orpheus vocoder)

decode corr **1.000000** · maxAbs **9.8e-6** vs a torch oracle on the real `hubertsiuzdak/snac_24khz` weights (CPU f32)

Rewrote the codec to the official `layers.py`: `depthwise=true` initial split (`model.0` depthwise + `model.1` pointwise), `NoiseBlock` at `block.2` (residual units at `block.3+`), residual `groups`, final `Tanh`; encoder final-conv layout (no final Snake) confirmed against the real keys. `Snac.LoadWeights` maps the torch>=2.1 `parametrizations.weight.original0/1` format via `CodecKeyUtils`.

NoiseBlock is stochastic in the reference; parity uses `NoiseScale=0` (oracle stubs `torch.randn`). Test `SnacParityTests` (gated on `SNAC_WEIGHTS_PATH` + `SNAC_REF_IO`), oracle `tests/python-reference/snac_reference/dump_snac_reference.py`. 32/44 kHz LocalMHA still pending.

### Zonos-v0.1 (transformer)

✅ **Speaker encoder** (ResNet293_SimAM_ASP + LDA): mel corr **1.000000** (maxAbs 3.3e-4), 128-d embedding corr **1.000000** (CPU) / **0.999999** (CUDA) vs `SpeakerEmbeddingLDA`. **Prefix conditioner** (cond + CFG-uncond): corr **1.000000** vs `PrefixConditioner.forward`.

**Backbone prefill logits**: corr **1.000000** + argmax exact for all 9 codebooks (CPU + CUDA). **Greedy generation**: decode logits **bit-exact (maxAbs ~3e-5, 0/9 argmax flips) for 33 AR steps** vs Python; full greedy → 301 frames, Whisper **identical to Python** ("Oh is this a test…"), GPU F32.

**Stochastic generation** (temp 1, min_p 0.1, rep 3.0 = reference defaults): full-length, Whisper verbatim.

**End-to-end through the Swarm gallery 2026-07-17** (`Audio Models/Zonos/transformer`, `GenerateText2Image` with a real reference clip → saved output): Whisper **"Hello, this is a test of the Zonos Text-to-Speech System."** (verbatim).

**Full `EmbedFromWav`** (24k clip → resample → mel → ResNet293 → LDA): cos **1.000000** vs golden. **Phoneme tokenizer**: exact vs the 189-symbol reference table; espeak stress now matches (`$u+` words keep primary stress). **Min-p sampler** (~~ZonosSamplerTests~~): kept-set exact vs Python, empirical histogram maxErr 0.0012.

Bugs fixed: **channels-first/last prefix-layout mismatch** (THE e2e blocker) — `ZonosConditioning.BuildPrefix` returned `[1, D, P]` but `ZonosPipeline.Generate`/`Prefill` consume channels-last `[1, P, hidden]`; `ZonosTts` fed a transposed prefix → instant EOS (8–18 frames).

Masked by generate tests using golden `[1,P,D]` tensors + a compare-helper that transposed; added per-token guard `EnginePrefix_PerToken_LocalizesDivergence`.

3 backbone parity bugs by parameterizing the reused `DiaAttention`/`DiaMlp` — **interleaved RoPE** (`DiaWeights.RopeInterleavedInPlace`), **`up·silu(gate)` MLP half-order** (`DiaMlp siluOnFirstHalf:false`), **`1/√head_dim` attention scale** (`DiaAttention attnScale`); delay-revert off-by-one; **F64→F32 `Tensor.CastTo`** (LDA weights are doubles); **single backbone** (dual = 16 GB → 8 GB, matches reference weight-sharing); **auto-F32** (`HighPrecisionGemm`; TF32 ~1e-3/forward accumulates over the AR loop → degeneration); **repetition-penalty mask→EOS clamp** (masked token 1025 is in the reference's padded −inf region so its penalty is a no-op — the engine wrongly clamped it onto EOS; now skips it).

**Dia e2e regression re-verified** after the shared-code param additions. Golden `/tmp/claude-1000/zonos_golden.py`; tests `ZonosSpeaker/Conditioning/Generate/Phoneme/Sampler/E2eTests`. **Minor:** the pure-C# espeak drops one stress mark (`ˈ` on "this") vs Python `phonemizer` — segmental parity holds.

### AuK / AuK-Flash

✅ (Tencent)

Real weights (`tencent/AuK` 790742b, `tencent/AuK-Flash` 575b92f, `Qwen/Qwen2.5-Omni-3B` f75b40e) vs upstream `Tencent-Hunyuan/AuK` da1f31b run stage by stage in F32 (autocast off, thinker on CPU) with injected noise and posterior eps, 2026-10-06.

Cases: zero-shot clone (11 s JFK reference, 4 s out) and text-only instruct TTS (4.5 s), flash and base. Each stage gets the reference's inputs; a chained run then uses only engine stages with the reference noise.

**CPU backend (instruct):** thinker final layer relL2 2.2e-6; DiT velocity 5e-7 → 2.2e-5 at every step; Euler loop final latent 5.6e-6 (base) / 9.9e-5 (flash); VAE decode 2-3e-6; chained PCM corr 1.00000000 (base) / 0.99999924 (flash).

**CUDA/3060 strict** (`HARTSY_AUK_STRICT=1`: no TF32, cuDNN attention or cuDNN audio convs, F32 GEMM): prompt ids exact (315 / 61 tokens, 275 audio rows); mel 9.5e-7; audio tower 4.2e-4; thinker hidden states 0..35 9e-7 → 1.1e-5 (taps aligned, last = final-normed); fusion coefficients 9e-8, fused text 2e-7; `inv_freq` and t-grids exact; VAE encode 4.7e-6; DiT velocity 4e-5 → 3.5e-4 at every step except flash instruct's first two (1.2e-3, 8.7e-4); VAE decode ≤ 6e-6; chained PCM corr 0.99999988 / 0.99999904 (clone base / flash), 0.99999958 / 0.99934 (instruct base / flash).

**CUDA default flags** (TF32, F16 cuDNN attention, cuDNN audio convs): final thinker layer corr 0.99987 / relL2 1.6e-2; DiT velocity ≤ 1.1e-3 per step except flash instruct steps 0-1 (2.2e-3, 9.8e-3); VAE decode 5e-4 (4.5e-3 on the clipping flash-instruct output); against upstream production's own bf16 thinker at corr 0.975 / relL2 0.22 vs the same F32 reference; chained PCM corr ≥ 0.99991, flash instruct 0.995.

Whisper medium.en: every clone output (reference and engine) reads "The quick brown fox jumps over the lazy dog."; instruct outputs match the reference word for word.

Oracle `tests/python-reference/auk_ref.py`; test `AukRealWeightParityTests` (`HARTSY_AUK_REFDIR`, `HARTSY_AUK_STRICT`, `HARTSY_AUK_BACKEND`). No engine bugs found.

Flash text-only is the sensitive path: its four large Euler steps amplify first-step error, and a CUDA residual of ~1e-3 at t = 0 and 0.076 (1e-5 on CPU, untouched by the strict knobs) leaves its chained PCM at 0.9993; the source op is not identified.

Not covered: both runtimes were fed the same dumped 16 kHz and 24 kHz arrays, so the engine resampler (Swarm hands it 24 kHz and it derives 16 kHz) was not compared with upstream's librosa/torchaudio loading; Vulkan was not run; the CPU backend ran the instruct case only.

The cuDNN audio-conv engines run TF32 regardless of `numerics.noTf32` (5e-4 per VAE pass; `numerics.audioConvCudnn=false` restores 1e-6). The leaked voice description ("A warm man! …", "A warm-hittled man slowly and carly, …") comes out of upstream F32 too: model behavior with short descriptions.

## STT

### Whisper

✅ (tiny→large-v3)

**Log-mel** vs HF `WhisperFeatureExtractor` (transformers 5.15, torch 2.13, CPU; its default torch path) on 12 clips — JFK 16 kHz and 8 → 16 kHz narrowband, whole and cut to 2 / 5 / 10 s, 5 s silence, 5 s white noise, 30 s and 44 s of speech: maxAbs **1.6e-5** (80 mels) / **2.6e-5** (128) on the normalized log-mel, mean ≤ 1.1e-7; the reference's own torch-vs-numpy spread is 1.3e-5 / 1.4e-5.

**Greedy tokens**, with and without timestamps, vs `WhisperForConditionalGeneration` on those features with the engine's decoding rule (CPU backend, F32): **144/144 identical** — tiny, base, small.en, medium, distil-large-v3 and distil-large-v3.5, 24/24 each — with the exact erf GELU (alpha.235).

With the tanh GELU (alpha.233) it was 140/144: tiny and base 23/24, distil-large-v3 22/24, each difference a reference near-tie (margin 0.0037–0.032 logits) that went to the reference's runner-up.

2026-10-01. Tests `WhisperLogMelParityTests` (Integration), `WhisperTokenParityTests` (opt-in) and `WhisperExactGeluTests` (unit: the erf GELU at all four sites), oracle `tests/python-reference/whisper_logmel_parity/whisper_reference.py`; the engine's prompt and suppressed ids are asserted equal to the reference's.

The reference decode is not `generate()`: its suppress lists and timestamp rules are not engine behavior.

### Whisper streaming

✅ (RealtimeSTT)

LocalAgreement-2 + JFK streaming

Built this milestone.

### LongCat-Video-Avatar audio features

🔬 (Whisper-large-v3 for 1.5/1.6, chinese-wav2vec2-base for 1.0)

CPU F32 vs the pinned reference code (LongCat-Video 58eb336, torch 2.6.0+cpu, transformers 4.41.0, Docker Linux container, 2026-11-24), one saved clip (JFK, 11 s, clean speech, not separator output), relRMS: **128-bin log-mel** 5.7e-7 (maxAbs 4.0e-5); Whisper-large-v3 chunk-0 state 0 2.5e-7 and state 32 (post-final-LN) 9.5e-6; pooled `[275, 5, 1280]` 2.3e-6; windowed and grouped `AudioProjModel` inputs for segments 0 and 1 1.1e-6 to 2.8e-6; host-math fixtures (random states, both layouts) 6e-8 and exact copies; wav2vec2 Avatar 1.0 states 0 and 1-12 2.4e-6 to 2.7e-6 from the extractor's `input_values` and from the preprocessed waveform (so the biased-variance normalisation holds), windows and groups 1.4e-6 to 6.8e-6

One clip, one backend; not the vocal separator, loudness normalisation (1.5) or the 1.0 noise/low-pass preprocessing (the dumper seeds the noise and saves the waveform). The post-LN state is the closest to the 1e-5 bound. No GPU run.

C# side rerun 2026-11-26 on `main` 082834c19 plus these tests (Release, CPU, the same dumps): 33 of 33 `LongCat` tests passed, none skipped, every figure here unchanged at the precision given. Tests: `LongCatAudioReferenceTests` (Integration, skipped without the dumps in `tests/python-reference/longcat_audio`).

### LongCat-Video-Avatar driving audio

🔬 (cut to clip + 1 s, zero padding, −23 LUFS on 1.5)

**2026-11-27, `main` `ea38b99d6` plus the change that added this row**, CPU. `dump_driving_audio.py` transcribes the cut and padding lines of the demo and `_loudness_norm` at LongCat-Video `58eb336`; it does not run the demo.

It meters with **pyloudnorm 0.1.1** (the reference's pin), numpy 1.26.4, in a container, on the saved JFK clip: cut case (93 frames, 25 fps, 75,521 samples) loudness −13.619168101 LUFS against the engine's −13.619168079, normalised speech relRMS 4.9e-8; padded case (253 frames, 177,920 samples) the same loudness to the 9 digits printed, relRMS 0.

Integrated loudness of four synthetic signals (one with a silent and a quiet second) within 1e-6 LU. Tests: `LongCatAudioReferenceTests.DrivingAudioPreparation_MatchesTheReference` (Integration, skipped without the dumps), `LongCatDrivingAudioTests`.

The separator's cut is applied to an already 16 kHz clip; the separator and the resampling are not part of this comparison. The Whisper features of the prepared speech are not re-compared here. LongCat real-weight runs recorded before this change used the whole file without the cut, and the 1.5 runs without the loudness step.

### Moonshine

✅

tests pass

—

### Kyutai STT

🔧 (stt-1b/2.6b)

—

Shares the moshi backbone; parity pending (no depformer).

### Cohere Transcribe 2

(2B, nano) ✅ 2B / 🧪 nano

Official `cohere_asr_v2` code of transformers @ `1d95f4f`, float32 on CPU (Docker), `tests/python-reference/cohere-asr/official_ref.py`; ours on the RTX 3060 with exact GEMMs and cuDNN convolutions off, 2026-12-16, clips ar, en, ja from the model repo.

Relative L2 per stage, worst of three clips, 2B: features 4.4e-6, encoder layers 8.2e-6, encoder output 9.1e-6, word timestamp head 4.1e-7, word boundary head 4.2e-7, decoder logits 6.9e-7 with 0 argmax misses (nano: 4.4e-6, 1.2e-5, 7.9e-6, 1.9e-7, 4.0e-7, 5.9e-7).

With the default cuDNN convolutions the 2B encoder output is 1.3e-2 (TF32 in the convolutions).

28 clips, 942 words: 0 transcript differences and 0 word times off by a frame or more (boundary head and CTC head alone); 52 ja/zh words carrying characters the decoder tokenizer has no piece for are compared by position and 5 are off by a frame.

62.5 s LibriSpeech clip (`distil-whisper/librispeech_long`, row 0, CC BY 4.0), two chunks: the text and all 149 words equal, worst difference 0.000 s. Not run: Vulkan, the 2B stages on CPU, Thai/Lao/Khmer, the nano's word times, real torchaudio.

**Long-form transcription (2026-10-28).** Audio is a synthesized Hurston-1 take of a 176-word passage: a 64.3 s take, a 68.7 s take, and a 329.5 s "five-copy" clip (five copies of the 64.3 s take with 2 s of silence between them; 880 reference words). Word error rate is against the reference passage, lowercase words without punctuation; the 64.3 s and five-copy rows score the transcript body only, not the CLI header and trailer. Those rows ran on an RTX 4090 box (the streaming medium five-copy row also ran on its CPU and on Vulkan) with the long-form stack as of PR #574; the streaming Moonshine small and medium rows had the #578 fix applied to the build (CUDA needs it, CPU and Vulkan do not; the tiny row ran without it). The 68.7 s CPU rows are a different take on the long-form stack; their build and scoring method are not recorded. A review fix to cut placement landed after these runs and can move window boundaries, so the figures describe those builds. These are recorded WERs with no pass gate.

| Model | Clip | Backend | WER | Notes |
|---|---|---|---|---|
| Whisper medium.en | 64.3 s take | CUDA | 0.0000 | |
| Whisper medium.en | 329.5 s five-copy | CUDA | 0.0045 | |
| Moonshine base | 64.3 s take | CUDA | 0.0455 | |
| Moonshine base | 329.5 s five-copy | CUDA | 0.0432 | |
| Kyutai STT 1B | 64.3 s take | CUDA | 0.0455 | 8 of 176 words, as for Moonshine base; the two transcripts differ in 6 word spans. |
| Kyutai STT 1B | 329.5 s five-copy | CUDA | 0.0432 | 38 of 880 words, as for Moonshine base; the two transcripts differ in 14 word spans. |
| Moonshine streaming tiny | 64.3 s take | CUDA | 0.0398 | Loaded without the #578 fix. |
| Moonshine streaming small | 64.3 s take | CUDA | 0.0114 | |
| Moonshine streaming medium | 64.3 s take | CUDA | 0.0057 | |
| Moonshine streaming small | 329.5 s five-copy | CUDA | 0.0205 | |
| Moonshine streaming medium | 329.5 s five-copy | CPU, Vulkan, CUDA | 0.0602 | 835 of 880 words, the same on all three backends. The last 45 words of copy 5, closing sentence included, are missing (below). |
| Moonshine streaming small | 68.7 s take | CPU | 0.0284 | A different take from the rows above; build and scoring method not recorded. |
| Moonshine streaming medium | 68.7 s take | CPU | 0.0170 | As above. |

**Streaming Moonshine medium, five-copy clip (known behavior).** The final window, 16.9 s, decodes zero tokens (per-window values were taken on CPU): the first decode step's argmax is end-of-sequence, by a margin of 1.24 over the next token, so the last 45 words of the clip, which end copy 5, are missing; Vulkan and CUDA lose the same 45 words. The first-step margins of the other windows range from 0.07 to 2.6, so this window's margin is inside the range of windows that decode normally. Small decodes the same clip with WER 0.0205.

Streaming Moonshine small and medium failed on CUDA with a linear-shape mismatch when the attention merge buffer took the encoder hidden width instead of heads times head_dim (fixed in PR #578); tiny loaded. A clip over `vram.transcribeMaxSeconds` is refused with a named error for models that have a window (unit-tested). Not recorded here: Whisper variants other than medium.en (distil-Whisper and whisperstreaming included), Moonshine variants other than base, streaming Moonshine tiny on the five-copy clip, the Kyutai 2.6B, real-audio runs of timed segments and the lease path, the measurement behind streaming Moonshine's 30 s cap, window, hard-cut and silent-window counts for the runs above, real-audio diarization of a clip past 6.4 minutes (unit tests only), and a speaker-diarization error rate (the merge distance rests on two clips; see `SpeakerDiarizer.MergeDistance`).

## Codec / VC / music / separation

### Mimi

✅ (codec)

full DECODE corr **1.000000** / maxAbs **2.1e-6** vs `transformers` MimiModel on real `kyutai/mimi` (split-RVQ corr 1.0 / 3.5e-6 standalone)

Rewrote to the HF layout (the scaffold had invented keys): new `MimiSplitRvq` (semantic+acoustic EMA codebooks, `embed = embed_sum/clamp(cluster_usage)`, dual output_proj), depthwise `upsample` ConvTranspose (k4/s2/groups512), `MimiTransformer` fixed to LayerNorm + LayerScale 0.01 + sliding-window 250 + split-half RoPE + exact-GELU (HF keys `input_layernorm`/`self_attn.q_proj`/`mlp.fc1`), new `MimiSeanetDecoder` (pre-fused `decoder.layers.N.conv`, ratios [8,6,5,4], ELU, causal).

Decode order quantizer→upsample→transformer→decoder. Tests `MimiRvqParityTests`; oracle `tests/python-reference/mimi_reference/`. Encode (audio->codes) is a follow-up. Unblocks Kyutai STT/TTS + CSM.

### OpenVoice

✅ (tone-color VC)

Conv2d + GRU validated; speaker encoder



### CAM++ / CamPlus

✅ (speaker)

from `funasr/campplus_cn_common.bin`

—

### S3Tokenizer

✅

from `s3tokenizer` pkg

—

### Vocos / Vocoders

✅

test passes

—

### ACE-Step v1

✅ (music DiT 3.5B)

DiT ~1e-8; DCAE decoder corr 1.0; vocoder corr 1.0 (all numpy-ref parity, every tap)

Full e2e on **CUDA/3060** (bf16 + `CudaBackend.HighPrecisionGemm`) writes finite audio — `Generate_OnCuda_HighPrecision_WritesWav`; CPU e2e env-gated. Parity tests: `AceStep{Dit,Dcae,Vocoder}DiffTests` (numpy refs in tests/python-reference).

### ACE-Step v1.5 turbo

✅ (music DiT 2B)

**condition encoder maxAbs 1.9e-6** · **DiT velocity maxAbs 5.1e-6 (corr 1.0)** · **full 8-step shift-3 turbo Euler loop final latent maxAbs 6.6e-6 (corr 1.0)** — all CPU F32 vs a standalone f32 torch oracle on the **real Comfy-Org turbo safetensors (677 tensors)**. Oobleck VAE decode separately verified corr 0.9999999999.

The Qwen3-block flow-matching DiT (`AceStep15Dit`/`AceStep15ConditionEncoder`) is numerically correct **as built — zero C# bugs found**: RoPE (split-half, θ=1e6), q/k-norm, AdaLN-6 modulation order, un-roped cross-attn, dual time-embed (`t` + `t−r`, cos-first ×1000 sinusoid), Conv1d patch-embed / ConvTranspose de-patchify, alternating sliding(128)/full bidirectional masks, and the SwiGLU MLP all match.

The turbo scheduler (`AceStep15Config.GetTimesteps` + the Euler `z += (σ_next−σ)·v` update, σ_next=0 on the last step) is **bit-identical to the oracle by construction**. Full e2e already runs on **CUDA/3060** (bf16 + `HighPrecisionGemm`) writing finite tonal stereo (rms 0.20).

Permanent test ~~AceStep15DitParityTests~~ (gated on `ACESTEP15_DIT`; refs vendored in `tests/python-reference/acestep15_ref`, oracle `dump_acestep15_reference.py`).

### ACE Music V1 Flash

✅ **2026-12-14 to 12-16, released weights** against `ACE-Music/ACE-Music-V1-Flash` @ `009c3c6b`, upstream's F32, RTX 3060 at the shipped settings, relative RMS, release BF16 / ComfyUI INT8 (sha256 `488199cc…fa71f`): music logits 1.44e-3 / 1.85e-2 (same best token 49 of 49 / 46 of 49; upstream's own BF16 8.2e-3 and 45 of 49); score logits 3.92e-4 / 8.16e-3 (49 of 49 both); one flow call 2.3e-3 / 7.7e-3 (upstream's own BF16 9.6e-3); latents of 300 frames 1.28e-2 / 3.41e-2 and of a 59 s song in three windows 1.18e-2 / 2.56e-2, both against upstream's BF16; decoder 8.57e-4, or 2.92e-6 with exact products (the default rounds products to TF32; upstream's own code moves by 8.6e-4 with that setting).

**Tiny random weights, CPU F32**: logits below 5e-6, flow 3.3e-6, windows 2.5e-6, decoder 1.8e-5. Vulkan (RTX 3060): tiny models up to 1.7e-2, one released flow call 2.9e-4; no song.

Tests `AceFlash*Tests`; reference scripts `dump_ace_flash_*.py`. No upstream reference exists at ten minutes; there only the level, finite values and the memory were checked.

The sampling loop of the pipeline draws its own tokens, so a whole song is not compared with upstream's sample by sample: with the official app's tokens, the flow stage and decoder give its latents to 1.9e-2 to 2.2e-2 and its levels to 0.2 dB, for four songs.

### Magenta RealTime 3

🔬 (live music)

**Released weights** `google/magenta-realtime-3` @ `d432ee58` against `magenta/magenta-realtime` @ `2adbefaa`, CPU F32: MusicCoCa stages from upstream's stage inputs, embedding 1.91e-5, mapper 1.03e-5, unit embeddings 6.85e-7, mapper noise bit-equal (#1839); SpectroStream decoder vs upstream JAX, silent tokens 1.1e-9 and seeded random tokens 1.6e-5 wave max |d|, upstream's own step-vs-layer spread 1.0e-5 (#1889); depthformer, nine teacher-forced frames, temporal output 3.8e-6 and logits 1.8e-6 max |d|, F32 and BF16 weights alike (#1895).

The session (#1897) is checked by construction against a hand-run depthformer and decoder. Through the engine on CUDA (RTX 3060), "disco funk" and "a jazz piano trio" give upstream's golden style tokens.

Tests `MusicCoca*Tests`, `SpectroStream*Tests`, `MagentaDepthformer*Tests`, `MagentaRt*Tests`; reference scripts `tools/magenta/`. Generated music is sampled, so it is not compared with upstream sample by sample, and nobody has listened to it yet.

### MusicGen

✅ (small)

T5-base 1.9e-6 (corr 1.0) · decoder logits teacher-forced corr 0.999999 (maxAbs 1.5e-2, 4 codebooks) · EnCodec-32k decode corr 1.0 (maxAbs 1.4e-6, every SEANet stage bit-exact)

Full e2e on CUDA/3060 writes finite music-like audio (rms 0.23, spectral flatness 0.20 vs 0.56 white-noise baseline). Parity tests ~~MusicGenParityTests~~ (T5/decoder/EnCodec) + ref dump `dump_musicgen_reference.py`. 5 bugs fixed (see below). AR loop is O(n²) full-prefix (no KV cache) → slow but correct.

### Stable Audio Open 1.0

✅ **2026-12-10, released weights** (`stable-audio-open-1.0.safetensors` sha256 `7b20458a…b57e`, `google-t5/t5-base` `a9090354…f5b4`) against `Stability-AI/stable-audio-tools` @ `3241adba` in fp32 on CPU (torch 2.6.0), prompt "128 BPM tech house drum loop", 30 s, CFG 7.

Relative L2, CPU F32 / CUDA F32 / Vulkan F32 (both GPUs: RTX 3060): T5 rows with zero padding and timing tokens 6.2e-7 / 5.8e-7 / 5.9e-7; one DiT forward over the full 1024 frames 2.1e-6 / 1.4e-6 / 2.1e-6; latent after 8 guided DPM++ 3M SDE steps (64 frames) 2.2e-5 / 2.6e-5 / 2.6e-5; decoded audio 3.3e-6 / 3.3e-6 / 3.7e-6.

**CUDA defaults** (F16 blocks, TF32 audio convolutions): DiT 1.6e-3, latent 1.4e-2, decode 8.4e-4; the official code's own fp16 run is 5.8e-3 and 1.2e-1 from the same reference on the first two.

Tests `StableAudioTests` (`HARTSY_STABLE_AUDIO_OPEN1`, `_T5`, `_OPEN1_REFERENCE`), dump `tests/python-reference/dump_stable_audio_open1.py`. The SDE noise is replayed from the dump: the engine's Brownian path has the right distribution but not torchsde's bits, so the same seed gives a different clip than upstream.

Differences from a stock run: T5 in fp32 (upstream fp16) and plain CFG (`apg_scale=0`). CUDA F32 means `ditF16`, TF32 GEMM and attention, cuDNN attention and cuDNN audio convolutions all off. Not compared: the 100-step trajectory.

The default-settings clips passed a listening check on 2026-12-10 ([status](../MODEL_STATUS_AUDIO.md#stable-audio-open-10)).

### Stable Audio Open Small

🔬 **2026-12-10, released weights** (`FastVideo/stable-audio-open-small-Diffusers`, DiT sha256 `ab05de76…29fb`) against `Stability-AI/stable-audio-tools` @ `3241adba` in fp32 on CPU, prompt "128 BPM tech house drum loop", 11 s, engine CPU F32, relative L2, before / after the prompt fix: T5 rows with zero padding and the timing token 1.87 / 5.4e-7; one DiT forward over 256 frames 1.18 / 2.6e-6; latent after 8 ping-pong steps 1.33 / 1.2e-6; decoded audio (from the reference latent) 1.8e-6 both.

**CUDA at the shipped settings** (F32 blocks, TF32, cuDNN audio convolutions), RTX 3060, after the fix: T5 rows 5.0e-7, DiT 1.3e-3, latent 8.0e-4, decode 5.3e-4.

Tests `StableAudioTests.*Small*` (`HARTSY_STABLE_AUDIO_SMALL_DIT`, `_T5`, `_SMALL_REFERENCE`), dump `dump_stable_audio_open1.py --small`. The DiT and latent stages run from the engine's own conditioning, so a wrong prompt encoding shows.

The before figures come from `CpuSmall_TheOldUnmaskedPromptIsFarFromTheOfficialCode`, which runs the old encoding through the same stages. Noise is replayed. The schedule is the release's (logSNR -6 to 2); the pinned upstream commit has since moved its start to -6.2.

### YuE

✅ (music, Stage-1)

**Stage-1 7B LM**: teacher-forced logits maxAbs **2.5e-5**, **corr 1.0**, **argmax 8/8** vs a Llama-2-GQA oracle (CUDA+`HighPrecisionGemm`, bf16).

**XCodec decode** (rewritten this session): **corr 1.000000 (maxAbs 2e-6)** vs the upstream SoundStream decode path (manual RVQ embed-lookup → `fc_post2` 1024→256 → `dac2.Decoder`; decoder loaded 0-missing) → finite 16 kHz audio.

LM (`m-a-p/YuE-s1-7B-anneal-en-cot`) reconciled: GQA `num_key_value_heads=4`, vocab 83968 (were 32/100000); tokenizer markers are SP control symbols `<SOA>`/`<EOA>`/`<stage_1>` (pinned-id + Decode round-trip).

**XCodec rewritten** to the real SoundStream EMA-VQ-12 arch (`XCodecEmaResidualVectorQuantizer` + `fc_post2` + dac2 decoder); `YueCheckpointConverter.LoadXCodec` loads `ckpt_00360000.pth['codec_model']` (converted to safetensors). YuE Stage-1 emits vocal cb0 only; Stage-2 (multi-codebook) intentionally out of scope.

Probe `/tmp/codecprobe` (XCodec parity) + `/tmp/yueprobe` (LM); ref `models/soundstream_hubert_new.py`.

### RVC

🔬 (voice conversion)

**RMVPE** pitch extractor (E2E network) hidden corr **1.000000** · maxAbs **9.5e-8** vs RVC-WebUI `E2E(4,1,(2,2))` on the real `rmvpe.pt` (mel→360-bin posterior; cnn/flat/BiGRU/hidden all bit-exact).

RMVPE was a wrong-arch scaffold (GroupNorm/strided-conv/single-conv/BiLSTM/missing `cnn`); **rewritten** to the real DeepUNet: BatchNorm2d (folded to per-channel affine) + 5× ResEncoderBlock (4 ConvBlockRes + AvgPool2d) + 4 intermediate blocks + 5× ResDecoderBlock (ConvTranspose2d k3 s2 outpad1 + skip-concat) + `cnn` 16→3 + **bidirectional GRU** (forward + reversed-pass over `*_l0_reverse` keys) + Linear 512→360 + sigmoid.

Real keys `unet.{encoder,intermediate,decoder}` / `cnn` / `fc.0.gru` / `fc.1`. Oracle `tests/python-reference/rmvpe_reference/` (vendored `rmvpe_model.py`, 0-missing-key load); test `RmvpeParityTests`.

**Mel front-end fixed 2026-08-10**: `RvcRmvpeConfig.MelConfig()` was silently defaulting to the Slaney mel scale (the `MelSpectrogramExtractor.Config` record default) instead of the HTK scale `rmvpe.py`'s own `librosa.filters.mel(..., htk=True)` requires — same bug class F5-TTS/Vocos already hit.

End-to-end effect on a synthetic 220 Hz harmonic tone: before the fix, median tracked F0 was ~157 Hz (wrong, but stable — not noise); after adding `Scale: MelScale.Htk, SlaneyNorm: false, Center: true` (mirroring `F5VocosConfig`), median tracked F0 is 217.5 Hz.

RVC flow/decoder + index/protect/rms_mix_rate still pending; no real-generation listen test possible on this box (no test RVC voice checkpoint available).

### DeFormer S and M

FP32

Both original checkpoints on RTX 3060, stereo 44.1 kHz diagnostic, 24 channels each. Minimum cosine 0.9999992, maximum RMS error 3.016e-6 against the upstream FP32 network with CPU inverse.

[Inputs, tolerances and CUDA inverse discrepancy](../../Research/DEFORMER.md#reproducing-the-numerical-check). The default BF16 path and musical quality remain unverified.

### Demucs

✅ (htdemucs v4)

**Full model bit-exact** (corr 1.000000 · maxAbs 8.9e-7 vs the raw `demucs` forward, every stage matched) AND **real generation verified**: a real audio clip → `DemucsPipeline.Separate` → 4 stems matches demucs production `apply_model` (deterministic, shifts=0) at corr **1.0/0.99999** (maxAbs 3e-5..5e-4) on all 4 stems, incl. an actual vocals WAV.

Full rebuild of `HtDemucs`/`DemucsConvBlock`/`DemucsCrossTransformer`/`DemucsSpec`, localized via a per-stage oracle.

**14 bugs fixed**: (1) STFT `center=True` double reflect-pad; (2) `channel_(up/down)sampler` top-level keys; (3) DConv residual branches implemented (conv→GN→GELU→conv→GN→GLU→LayerScale, per-freq-row for 2D); (4) DConv **GroupNorm(1) needs rank-4** — rank-3 call silently no-op'd → inline GN over C·T; (5) DConv `compress=8`, inferred from weight; (6) decoder DConv on `inCh`; (7) decoder `conv_tr` (not `conv`), rewrite 3×3; (8) exact erf GELU; (9) time encoder pre-pad to stride multiple; (10) freq_emb scale = 0.2·10 = 2.0 (`ScaledEmbedding`); (11) cross-transformer rewrite (fused `in_proj` QKV + 2D/1D sin pos + self/cross); (12) `norm_out` is `MyGroupNorm` (GroupNorm(1) over tokens×channels), not LayerNorm; (13) `InverseSpec` crop `[pad:pad+length]`; (14) **pipeline `apply_model`**: 7.8 s segment chunking + `use_train_segment` + demucs `TensorChunk.padded` center-pad-with-surrounding-context + `center_trim` + triangular overlap-add (demucs's default `shifts=1` random test-time shift is a non-deterministic augmentation, intentionally not replicated).

Oracle `tests/python-reference/demucs_reference/`; tests ~~DemucsSpecParityTests~~ + ~~DemucsFullParityTests~~ + ~~DemucsStageDebugTests~~ + ~~DemucsRealGenTests~~.

### Kim_Vocal_2

(UVR MDX-Net vocal separator) ✅ CPU F32; ✅ CUDA and Vulkan F32 (parity test and `fx separate`; network, 44.1 kHz stem)

**2026-11-26, CPU FP32 against the real reference on the real `Kim_Vocal_2.onnx`** (engine as merged in `e8206e923`) (sha256 `ce74ef3b…9c8b`): STFT of chunk 0 relRMS 1.8e-7; **all 11 TFC-TDF block outputs at most 1.2e-6**; network output 1.5e-6 (max abs 2.4e-4); separated stem, normalized, 8.1e-7 per channel (max abs 3.6e-7); **16 kHz mono vocals (the C# SoXR-HQ stand-in) against librosa `soxr_hq`: 2.7e-4** (max abs 2.4e-4) with the first stand-in; the current one, not run against this reference, is 2.5e-5 from python-soxr 1.1.0 on the stand-in reference's stem for the same mix

Test `KimVocal2ParityTests` on a constructed 8 s 44.1 kHz stereo clip. Reference: `dump_kim_vocal2_reference.py` driving `audio-separator==0.30.2` with LongCat-Video @`58eb336e` `separate_vocals` (replay asserted equal to the function itself), onnxruntime 1.32.0, librosa 0.11.0, soxr 1.1.0, torch 2.15.0, numpy 1.26.4, in a throwaway `hartsy-ref:cpu` container.

Also on a 24 kHz speech excerpt brought to 44.1 kHz: the first stand-in against `soxr_hq` 5.8e-5, the engine polyphase `Resampler` 9.8e-4. `standin_kim_vocal2_reference.py` (no audio-separator) gave the same network figures.

**Second clip** (first 7.44 s of LongCat `man.mp3`, CPU, stand-in reference with python-soxr 1.1.0, bit-identical to `librosa.resample` on both clips): network 5.4e-6, stem 6.2e-7, **16 kHz 2.3e-4** (the first stand-in was 2.5e-3, over the 1e-3 limit).

On a GPU, synthetic weights: `KimVocal2NetworkTests` 6 of 6 on an RTX 4090 (2026-11-26, `dfb769638` of #1277, merged as `5ff49e539`; one forward test each on CUDA and Vulkan, the other four on CPU).

**Real weights on that 4090 (same commit): all three runs failed** — CUDA TF32 network 2.25e-3; CUDA exact and Vulkan 2.9e-6 (stem 1.7e-6) but 16 kHz 2.57e-2 against scipy `resample_poly`, a different resampler from the one the port uses. `Forward` now forces exact GEMMs.

**Real weights at `03be72744` (merged as `575d2faa7`), 2026-11-26: passed** on CUDA on a server RTX 3060 (worst block 1.58e-6, network 2.95e-6, stems 1.66e-6 / 1.64e-6, peak 2887 MiB) and on Vulkan on a server RTX 4090 (largest 2.94e-6, stems 1.662e-6 / 1.638e-6, peak 2561 MiB).

**At `12902f63b` on another RTX 3060: passed** on CUDA (network 5.5e-6, stems 6.3e-7) and Vulkan (network 5.5e-6, stems 6.1e-7), second-clip reference. The video `--separate-vocals` path ran through LongCat-Video-Avatar 1.6 on an RTX 4090 (2026-11-26, `1ce13303a`; an end-to-end run, not a parity comparison). Not run: F16/BF16.

**`fx separate` through the CLI on a server RTX 3060, 2026-11-26** (`8a0ed543c` with `-b cuda` against `main` `d0e76642a` on the CPU, 7.44 s clip, two alternating rounds, each arm bit-identical between them): CUDA stem 2.343e-5 relRMS from the CPU stem, max 1 LSB, 0.05% of samples; 3 s against 139 to 143 s wall; peak GPU memory 2887 MiB.

**Again on another RTX 3060 with a Vulkan arm** (`8a0ed543c` with `-b cuda` and `-b vulkan` against `d0e76642a` on the CPU, two alternating rounds, each arm bit-identical): CUDA 1.08e-5 and Vulkan 1.04e-5 relRMS from the CPU stem, max 1 LSB. See [KIM_VOCAL2_SEPARATOR.md](../../Research/KIM_VOCAL2_SEPARATOR.md).

### CSM

✅ (Sesame 1B)

**Full frame** bit-exact vs `transformers` CsmForConditionalGeneration (unsloth/csm-1b): backbone + c0 head c0 corr **1.000000** (maxAbs 8.8e-6, argmax exact) AND depth decoder all 31 acoustic codebooks **worstCorr 1.000000, argmax 31/31**; Mimi codec already ✅. End-to-end verified (CPU f32, 1B fits).

Backbone + c0 head + per-codebook audio/text embeddings + audio-frame context + projection + depth-decoder (`DebugFrameLogits`) all match. Depth decoder: position i embeds codebook-(i-1) of input via offset `(i-1)·2051`, pos 0 = backbone hidden, `codebooks_head[k-1]` predicts codebook k.

Converted the transformers checkpoint to the C# sesame layout: `backbone_model.*`→`backbone.*`, `depth_decoder.model.*`→`decoder.*`, `lm_head`→`codebook0_head`, `embed_text_tokens`→`text_embeddings`, `inputs_embeds_projector`→`projection`, `depth_decoder.model.embed_tokens` [32·2051,2048] split into 32 `audio_embeddings.{i}`, `codebooks_head` [31,1024,2051] → 31 transposed `audio_head.{i}`.

Oracle `tests/python-reference/csm_reference/`; test ~~CsmParityTests~~. Needed transformers≥4.52 (env upgraded to 5.12).

### GPT-SoVITS HuBERT / CosyVoice sub-encoders

✅ (validated above)

—

### PocketTTS

✅ (continuous-latent)

every neural component bit-exact vs the real `kyutai-labs/pocket-tts` (CPU f32): Mimi decode **corr 1.000000 / 3.3e-6**, FlowLM backbone **1.000000 / 1.1e-6**, flow_net **1.000000 / 6e-7**, end-to-end (fixed-noise) latents **1.000000** + audio **1.000000 / 2.2e-6**

Built from scratch to the reference: `PocketTtsMimiDecoder` (output_proj + depthwise ConvTrUpsample + 2-layer ProjectedTransformer [interleaved RoPE, sliding-window 250, LayerScale, exact-GELU] + moshi-fused SEANet), `PocketTtsStreamingTransformer` (shared backbone), `PocketTtsFlowNet` (SimpleMLPAdaLN: time RMSNorm unbiased/no-mean, LN eps 1e-6, modulate, SiLU), `PocketTtsFlowLm` (input_linear + bos + AR loop + lsd_decode).

Used the ungated `pocket-tts-without-voice-cloning` weights. Tests `PocketTts{MimiDecode,FlowLm,Gen}ParityTests`; oracles `tests/python-reference/pockettts_reference/`.

**DONE 2026-07-16: full voiced production path wired + parity-verified** (~~PocketTtsVoicedParityTests~~: all 6 transformer layers + hidden + latents **corr 1.000000** with voice-KV priming) + Swarm-deployed word-perfect.

Gotcha: correct weights are the LANGUAGE-SPECIFIC `languages/english/model.safetensors`, NOT the generic `tts_*.safetensors` (corr 0.22 on the weights).

## Wake / front end

### RNNoise

✅ (xiph, `rnnoise10Ga_12`)

Whole denoiser, 48 kHz, CPU F32, 1099 frames of jfk.wav (upsampled with ffmpeg), per-frame RMS error as a share of the reference clip's RMS.

**Against the `--enable-dnn-debug-float` C build** (every layer in float from the same checkpoint — the like-for-like reference): clean median **0.017 %**, p99 0.26 %, max 1.08 %; with white noise at 5 dB SNR median **0.019 %**, p99 0.08 %, max 0.14 %; no frame above 5 % in either.

Against the stock build (conv2 and GRUs on int8 copies): median 0.137 % / 0.166 %, p99 2.04 % / 0.90 %, max 5.13 % (2 frames above 5 %) / 1.80 % — upstream's own int8 and float builds differ from each other by median 0.131 % / 0.163 %, so that gap is upstream quantization, not the port.

**The int8 port (`RnnoisePrecision.Int8`, on the tables from `rnnoise_data.c`) against the stock build:** clean median **0.034 %**, p99 0.46 %, max 1.57 %; noisy median **0.053 %**, p99 0.35 %, max 0.73 %.

The int8 products themselves are exact sums of the same tables and codes, so the residual is the F32 port's (summation order in conv1 and the heads, exact against approximated activations, the front end), with a code moving by one step where an activation differs slightly.

Test `Denoiser_Int8_MatchesUpstreamsDefaultBuild_OnRealSpeech` (gated on `HARTSYINFERENCE_RNNOISE_INT8_REF_DIR`).

Weights: the float `conv1`, `dense_out` and `vad_dense` tables in upstream's `rnnoise_data.c` are bit-identical to `rnnoise10Ga_12.pth` (`tools/convert_rnnoise.py --check-c-tables`), and the C# install path (`RnnoiseInstaller`) and the Python converter produce tensor-identical files.

Reference: xiph/rnnoise @ `70f1d25` with model tarball `rnnoise_data-0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37.tar.gz`, `rnnoise_demo` built with gcc -O2 (SSE2) on x86-64, 2026-09-30. Test `RnnoiseParityTests` (gated on `HARTSYINFERENCE_RNNOISE_WEIGHTS` + `HARTSYINFERENCE_RNNOISE_REF_DIR`).

The tarball's second checkpoint, `rnnoise10Gb_15.pth`, backs the smaller `rnnoise_data_little.c` and is not used.

## Fish Realtime1-Mini ATD

On 2026-12-26 UTC, the CPU F32 encoder in `FishAtdAudioEncoderParityTests` used the geometry from
[the model configuration](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/3fd38d6f911f669452215168e4f97811acee70f7/config.json)
with synthetic weights, 8 mel bins, 3 convolution channels, 2 layers, 2 heads of width 4, FFN width 12 and
output width 5. Three 100-frame blocks give 39 positions. Rows 35 through 38 matched an independent NumPy F64
calculation with maximum absolute error 6.37e-8 over 20 values (limit 1e-5). Changing only the last three
frames left the first three selected rows bit-identical and changed the last by up to 0.00555.
The trained 32-layer tower, GPU execution and live interruption accuracy have not been verified.

On 2026-12-26 UTC, `FishAtdScorerParityTests` passed deterministic 16 kHz PCM through the 128-bin
mel frontend, a two-layer synthetic encoder and one full-attention Qwen3.5 layer of width 8 on CPU F32.
The three 320 ms windows covered startup with four silence blocks, continued decoding and a context reset
with retained audio overlap. An independent NumPy F64 implementation recomputed the full causal sequence.
All 24 logits agreed within 1.32e-7 (limit 1e-5). Replaying after a full reset reproduced the first window.
The test does not cover trained weights, gated delta layers, hardware acceleration or microphone input.

## Fish Realtime1-Mini Thinker

On 2026-12-26 UTC the CPU F32 streaming audio tower processed 22 synthetic blocks of 128 mel bins by
100 frames. The reduced tower used 3 convolution channels, 2 encoder layers, 2 heads of width 4, FFN
width 12 and output width 8. The [configuration](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/config.json)
allows each row to see the previous 255 rows and itself. A NumPy F64 reference applied this mask to all
286 rows together with uninterrupted interleaved rotary positions. All 2,288 projected values agreed
within 8.90e-8 absolute error (limit 1e-5). A 254-row lookback differed by up to 0.000499.
`FishThinkerAudioEncoderParityTests` retains eight reference rows spanning startup, eviction inside the
twentieth block and cache compaction on the next two blocks. It also checks reset and cancellation.
On the same date, `EncodePcm` processed a synthetic 48,001-sample 16 kHz waveform with two pauses and
three amplitude levels. The [frontend reference](https://docs.vllm.ai/projects/vllm-omni/en/latest/api/vllm_omni/model_executor/models/fish_realtime/audio_frontend/)
(source blob `a6228118053cf1e495224a9fc54770cb6aa32e50`) uses a 240-sample overhang for intermediate
blocks and pads final blocks to a multiple of 640 before dropping the last frame. An independent NumPy
F64 calculation used periodic Hann windows, Slaney filters and local dynamic ranges. The 100, 100 and
101 frame blocks matched all 38,528 mel values within 2.79e-6 (limit 1e-4) and all 320 reduced tower
outputs within 5.01e-8 (limit 1e-5). Ten independent final lengths from 0 through 16,240 samples gave at
most 6.72e-8 error. The trained checkpoint, live microphone, GPU and language generation remain unverified.

On 2026-12-26 UTC, `FishThinkerSessionTests` passed the same waveform through the reduced audio tower,
a width-eight full-attention Qwen3.5 layer and a sparse untied output head. The 46-row prompt contains
two text tokens, one opening marker, 40 audio positions across three calls, one closing marker and two
more text tokens. Token 109 was then supplied to the decoder. All 16 selected logits across those two
steps matched a NumPy F64 full-sequence calculation within 1.05e-7 (limit 1e-5). They also matched
one-shot CPU F32 prefill exactly. This is a synthetic state and alignment check. The trained MoE,
Gated DeltaNet layers, token sampling and tool execution were outside this test.

On 2026-12-26 UTC, `FishThinkerReplyTests` compared the service with manual greedy sampling on the
same fixture. Twenty-millisecond chunks gave the same two token IDs as explicit blocks at 16,240,
16,241 and 48,001 samples. The last case gave 115 then 110 in all 50 alternating warm pairs.
The pinned Thinker chat template also ran with the related Drama3 tokenizer and the reduced weights.
In nine scripted reply cases the speech text matched expectations. Two identical calls produced one
proposal. Unknown, malformed, unfinished, cancelled and token-limited calls produced none.
The proposals were never executed. These checks do not establish trained speech quality, real Thinker
tokenizer compatibility or microphone latency.

Also on 2026-12-26, the [Thinker template](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/ef956067ef3ec89fc59d9391719b5472854d8a59/chat_template.jinja)
and Drama3 vocabulary gave the same token IDs before and after the audio slot as Transformers 5.27.1
in eight cases. These used thinking on and off for a first turn, a result, a denial and a result
containing the audio placeholder. With a reduced template and the 48,001-sample fixture, the service
and manual text/audio/text calls produced 115 then 110 in all 50 warm pairs. No real tools ran.

The same day, a scripted reply through the reply decoder and sentence synthesizer used the local
Piper en_US-joe-medium and Kokoro af_heart weights on CPU. The input included private reasoning,
"The blue folder is ready." and two identical tool calls. Direct synthesis received only that
sentence. At speed 1 and seed 42, each voice matched its direct F32 samples in 20 alternating warm
pairs (40,960 samples at 22,050 Hz and 49,805 at 24,000 Hz respectively). Each replay yielded one
proposal and no execution. This verifies real speech synthesis from replayed text.

## Voice agent (end to end)

The phone-call gateway + voice host end-to-end verification that used to live in this section moved with
the code to [HartsyAI/HartsyPhone](https://github.com/HartsyAI/HartsyPhone); see that repo's own checks.

## Signal encoders (EEG)

### Universal Brain base: recording filters

(`Audio/Dsp/Filtering`: notch, band-pass FIR, FFT resampler, robust scaling) ✅ CPU F64 vs MNE

2026-12-15, MNE 1.13.2 run from the source tarball (nothing installed) and scikit-learn `RobustScaler`, a 36 s three-channel 256 Hz recording with 50 and 60 Hz lines.

Test: `RecordingFilterTests` (fixture `Fixtures/UniversalBrain/recording_filter_reference.safetensors`, script `tools/parity/universal_brain_preprocess_reference.py`). Kernels at most 2.2e-15; notch, band-pass and resample stages at most 1.5e-19 (resample 1.2e-19); robust scaling 9.7e-15.

Not reproduced: MNE's float16 cache storage, its IIR filters and annotation handling.

### Universal Brain base: encoder, every stage

(`Models/UniversalBrain`: patch CNN, Fourier channel-position and time embeddings, 12 pre-norm RMSNorm/SwiGLU blocks, registers) 🔬 CPU F32 vs the upstream modules

2026-12-15, `facebook/universal-brain-base` @ `dacd78fe` F32, six channels x 1650 samples (a padding channel, an unknown-position channel, a zero patch).

Reference: the upstream files run verbatim with stubbed imports (`tools/parity/universal_brain_encoder_reference.py`; universal-brain `8bb91c7d`, neuroai `48fad9f8`, torchtitan v0.2.2), CPU float32, so upstream's SDPA branch. Test: `UniversalBrainParityTests` (env `UNIVERSAL_BRAIN_BASE`; bounds 2e-5 stages, 3e-5 output).

Max abs: patches 0; CNN, channel embedding, time embedding, sequence 7.6e-6; block 0 8.6e-6; tokens 5.7e-6; registers 4.4e-6.

Not compared: upstream's CUDA path, which casts q, k, v to BF16 for flash varlen attention. Tiny-checkpoint unit tests cover padding, unknown positions, empty windows, channel order and the refusals.

### Universal Brain base: whole pipeline on a real recording

(`hartsy signal`: MNE-parity filtering, 8 s windows, clamp, encoder) 🔬 CPU F32 vs upstream's preprocessing plus the upstream modules, all 8 windows

2026-12-16, PhysioNet EEG Motor Movement/Imagery `S001R01.edf` (Open Data Commons Attribution 1.0; 64 channels, 160 Hz, 61 s, sha256 `4743b736…8b0c`).

Preprocessing reference: neuralset 0.5.0 `EegExtractor._preprocess_raw` (configured from the release `config.json`) on MNE 1.13.2, run in the `hartsy-ref:universal-brain` image (`tools/parity/universal_brain_neuralset_prep.py`); positions by upstream's route (`standard_1005` montage, `fsaverage_head_to_mni`), also from that image (the engine has no electrode table).

Encoder reference: the upstream modules on that prepared signal (`universal_brain_recording_reference.py`; `facebook/universal-brain-base` @ `dacd78fe` F32; universal-brain `8bb91c7d`, neuroai `48fad9f8`).

The windows are seven whole ones of 8 s from the start plus one that ends with the recording (window 7, our choice for the tail: real data from 53 s to 61 s, overlapping window 6 by 600 of 1,600 samples; upstream drops an incomplete window in pretraining and pads one with zeros in its extractor, so window 7 shows the encoder agreeing on our cut, not the same window rule).

Release build, CPU. CUDA on the 3060 (2026-12-16, default TF32, the same `hartsy signal` run on the same recording, compared with the CPU run's output): tokens (8 x 64 x 16 x 768) max abs 0.0201, relative RMS 7.2e-4; registers (8 x 4 x 768) max abs 0.0055, relative RMS 1.1e-3; 55-103 ms per window after the first; device memory at most 1,333 MiB (582 MiB before the run).

The deviation is TF32 and cuDNN convolution: with exact GEMM and cuDNN off the tiny checkpoint's stages are 1.6e-6 from upstream. Upstream's BF16 flash attention was not compared.

CPU numbers: Prepared signal (64 x 12200) at most 4.8e-7 from upstream's; tokens (64 x 16 x 768 per window; mean abs 0.60, max 9.6) at most 8.1e-6, 1.1e-5, 1.0e-5, 1.4e-5, 8.8e-6, 1.2e-5, 1.0e-5 in windows 0 to 6 and 6.1e-5 in the tail window 7 (all of it in its last patch, which the upstream encoder itself moves by 1.2e-5 under a 1e-7 relative input perturbation, against 4.5e-6 elsewhere); registers at most 2.7e-6 to 4.1e-6 in every window.

Test bounds: signal 1e-5, tokens 1e-4, registers 2e-5.

One recording; the positions are a template montage, not the subject's own; neuralset 0.5.0 from PyPI, not the monorepo commit of the encoder modules.

Time, CPU, 8 logical cores, Release, busy PC: the C# whole run of the 8 windows with filtering 44.9 s; the upstream modules in Python (torch, 8 threads, each window also rebuilds the modules and loads the checkpoint) 2.3 to 9.9 s per window, 45.6 s for the 8, plus 1.2 s of upstream preprocessing. No GPU figure yet.

## GPT-SoVITS fixture maintenance

GPT-SoVITS English frontend: re-run `tools/parity/gptsovits_frontend_dump.py --stress 3000` (3000 seeded random lines, not in CI) whenever the pinned upstream commit or any pinned frontend package (g2p_en, nltk, inflect, wordsegment) changes, and regenerate the fixture.
