# Audio models — status

[Legend](MODEL_STATUS.md) · [Numerical evidence](PARITY_VERIFICATION.md) ·
[Performance](../../benchmarks/scoreboards/AUDIO.md) · [Open work](#remaining-work).

## Consumer-path evidence and constraints

July 2026 CLI/Swarm passes confirmed word-correct speech across the major TTS paths. Component parity
alone does not establish intelligible speech: inspect/listen to audio and use a capable transcription
oracle (medium.en caught failures base.en concealed). Music requires listening, not just finite/nonzero samples.

- 2026-10-15 Whisper audit: every local TTS provider was regenerated through Swarm and transcribed with the medium oracle ([results](../../benchmarks/results/2026-10-15_tts_whisper_audit.md), [follow-up](../../benchmarks/results/2026-10-15_tts_audit_followup.md)). F5-TTS, AuK-Flash, NeuTTS, VibeVoice-1.5B and ZipVoice were fixed to upstream (PRs #419-#422, #426). Bark, Chatterbox, CSM, Kyutai and Qwen3-TTS CustomVoice are at parity with their upstream Python. CosyVoice 2 refuses a voice reference over 20 s (PR #425). VibeVoice-Realtime cannot generate yet.
- CosyVoice and GPT-SoVITS need a reference transcript; CosyVoice historically accepted an empty one and degraded.
- Qwen3-TTS Base uses a reference voice; select CustomVoice/VoiceDesign explicitly for those modes.
  The extension must use unpadded EncodeRaw tokens; padded Encode caused silent/overlong output.
- Dia's word-correct evidence uses Dia-1.6B-0626. CSM uses the bundled 32-codebook Mimi, I32 codec ids,
  all-codebooks-zero EOS, and the speaker/text template; a standalone 8-codebook Mimi is incompatible.
- VibeVoice's July 21 failure did not reproduce on three independent prompts; no cause was established.
- Audio cache paths vary between self-downloading models and registry-backed local families. Resolve through
  Engine; do not recreate download placement in consumers. Dangling cache symlinks require target checks.
- Demucs htdemucs was verified on real music: four distinct non-silent stems, pairwise correlation
  0.007–0.14. htdemucs_6s was wired but not individually exercised in that pass; htdemucs_ft needs its ensemble.
- Resemble-Enhance was real-weight e2e verified July 24 after module-layout/load fixes: 11 s JFK input
  produced 11 s of 44.1 kHz output, RMS 0.138 (input 0.142), word-correct transcript. Full numerical parity
  remains distinct. CPU performance is impractical; see the scoreboard.
- HeartMuLa's source-loader retention was fixed; generation-memory growth and exception masking during
  GraphStream.Dispose were separate follow-ups, not proven fixed by that load-only change.
- RVC needs a user voice checkpoint; registry resolution alone is not generation verification.

## TTS

| Model | Status | Notes |
|---|---|---|
| **GPT-SoVITS v2** | ✅ | HuBERT 1.07e-5, s1 GPT + s2 SoVITS verified, EN end-to-end → 32 kHz on real `lj1995` weights. |
| **Chatterbox** (ResembleAI) | ✅ | Full S3Gen rewrite (== CosyVoice2); enc 2.6e-6 / dec 4.4e-5 / vocoder 1.6e-5; end-to-end on CUDA. |
| **CosyVoice 2** | ✅ | Full zero-shot clone e2e on real weights, Swarm-deployed + whisper word-perfect 2026-07-17. Streaming shipped + Swarm-deployed 2026-08-11 (`CosyVoicePipeline.SynthesizeStream`); one accepted small artifact — an isolated single-word mispronunciation under adversarial content, inherent to the bounded-context-window design, not a fixable tuning knob. A reference over 20 s is refused (the LM is prompted with the whole clip, and the official implementation also drops text or garbles speech past that length); use 5 to 15 s. RTF and next perf lever tracked under Perf follow-ups. |
| **Qwen3-TTS** | ✅ | Bit-exact (RoPE split-half + byte-level tokenizer fixes). 2026-10-15: CustomVoice 1.7B gate WER 0.072 against qwen-tts 0.1.1's 0.095 (4 seeds, Whisper medium). |
| **Piper** (VITS) | ✅ | corr 0.9998 vs onnxruntime; 7 VITS bugs fixed (affect all VITS). **Swarm e2e word-correct 2026-07-13** — fixed the espeak language default (`en` British → the voice's `en-us` American; it was mispronouncing vowels). |
| **Kokoro** (StyleTTS2) | ✅ | ~1e-4 on the CUDA path (added `audio_leaky_relu` / `audio_adain1d` kernels). **Languages alpha.252:** the voice's first letter picks the front-end, as `KPipeline` does. `a`/`b` American and British English use misaki (us_/gb_ dictionaries; 98.7% / 98.6% word agreement). `e`/`f`/`h`/`i`/`p` (es, fr-fr, hi, it, pt-br) use `KokoroEspeakG2P` over the espeak port (99.5–100% word agreement with misaki `EspeakG2P`). **alpha.254:** `j` Japanese (misaki `JAG2P` port: MeCab over UniDic 3.1.0, 474/474 sentences exact) and `z` Mandarin (misaki `ZHG2P` port: jieba, pypinyin and cn2an, 397/397 exact); voices blend as `KPipeline.load_voice` does (`af_bella:0.7,af_sky:0.3`). Whisper-small transcribed CPU generations from jf_alpha, jm_kumo, zf_xiaobei and zm_yunxi correctly. **Quality fix alpha.249:** F0/N predictor now reads the DurationEncoder output and the voice row counts phonemes, so prosody matches the official `KModel` (durations identical, F0 ≤ 0.001 Hz); G2P is a misaki port (98.7% word agreement, was 44%); long text is chunked at 510 phonemes instead of throwing. Against the official model's audio on 3 sentences, pitch-contour correlation rose from 0.31–0.66 to 0.98–0.997. **Swarm e2e word-correct 2026-07-13** — misaki-phoneme g2p + punctuation fix (was silently dropping words); canonical-`.pth` download fallback (was install-401). **Perf pass 2026-09-30 (3060, in-process, af_heart):** 15-word sentence 1145 → 170 ms median (RTF 0.20 → 0.030; 165–191 across nine runs), 5 words 778 → 82 ms, 30 words 2076 → 254 ms; 1552 → 9 device→host syncs per synthesis. The graph stays device-resident (style splits, AdaLN, length regulator, concats, pads, residuals as backend ops; weights preloaded), the BiLSTM recurrence runs on the host from one batched input GEMM, and the NSF vocoder DSP lost its per-element trig and fans fixed frame blocks out through `CpuParallel` while staying bit-exact. Bounded change by TF32 rounding only: log-magnitude-STFT correlation vs the previous engine 0.997 / 0.995 / 0.989 (5 / 15 / 30 words), identical lengths and Whisper-tiny transcripts (content-word recall 100 / 88 / 92 %) — closer than the previous engine's own full-F32 output (0.994 / 0.986 / flipped duration), and waveform-identical to it when both run at full F32. StyleTTS 2 (shares the blocks) waveform-identical at full F32; CosyVoice 2 (shares the NSF DSP) unchanged. Gate met (≤ 250 ms, recall ≥ 80 %); evidence and next levers in [`benchmarks/results/2026-09-30_kokoro_3060_perf.md`](../../benchmarks/results/2026-09-30_kokoro_3060_perf.md). **First synthesis of new text (alpha.232, 3060):** each new sentence length rebuilt ~39 cuDNN conv plans (60-80 ms of heuristic queries), so a call's new sentences ran slower than repeats; the conv engine is now chosen once per power-of-two length bucket. 20 new 15-word sentences: p50 / p95 180 / 220 ms back to back (was 213 / 256) and 195 / 228 ms with 2-5 s gaps (was 245 / 296); repeats unchanged. Bounded change (log-spectral correlation ≥ 0.99995, same lengths and recall), order-independent; evidence in [`benchmarks/results/2026-10-01_kokoro_first_synthesis_3060.md`](../../benchmarks/results/2026-10-01_kokoro_first_synthesis_3060.md). |
| **F5-TTS** (v1 Base) | ✅ | Flow-matching DiT verified bit-exact: velocity corr 1.0, full CFM sample loop (generated mel) corr 1.0, Vocos corr 0.9999. 4 bugs fixed (ConvNeXt filler-mask, ×1000 timestep scale, erf/tanh GELU split, cond-anchored CFG + end-only ref-clamp). ([details](#f5-tts)) 2026-10-15: short generations and the reference-text count follow upstream (PR #419); long text is chunked and cross-faded as upstream does (PR #421), paragraph 20.87 s against upstream 20.82 s. |
| **ZipVoice** (k2-fsa) | ✅ | Zipformer backbone (`fm_decoder`+`text_encoder`) parity cosine 1.0 (2026-07-19). 2026-10-15: text front end, reference handling and long-text chunking match upstream; rows 02-05 of the Whisper gate are word-perfect on every take, as upstream's are. ([details](#zipvoice)) |
| **AuK / AuK-Flash** (Tencent) | Catalog: structural (SUPPORTED_MODELS.md). Evidence: ✅ | Stage-by-stage real-weight parity against upstream F32 on CPU and CUDA (thinker, audio tower, fusion, DiT velocity, sampler, VAE; chained clone PCM corr ≥ 0.999999 with reduced precision off, ≥ 0.99995 with default flags) and live Swarm runs 2026-10-06: intelligible 24 kHz speech and word-exact zero-shot clones on flash and base. Short voice descriptions leak into the speech, upstream too. ([details](#auk), [evidence](PARITY_VERIFICATION.md)) 2026-10-15: flash `Yes.` fixed by the short-text speed (PR #419); flash gate mean WER 0.204 to 0.007. |
| **Kyutai TTS** (tts-1.6b-en_fr) | ✅ | **Fully intelligible e2e in pure C# 2026-07-16** (whisper medium.en: "So hello there, this is a test of the Cuta[=Kyutai] text-to-speech model" — matches the script, no clipping, 62 frames/4.96s vs moshi ref 71/4.4s). 2026-10-15: gate WER 0.061 against moshi 0.2.13's 0.118 (12 seeds, Whisper medium). ([details](#kyutai-tts)) |
| **ResembleEnhance** | ⚠️ mixed | Real-weight enhancement e2e recorded July 24; full mel→mel numerical parity remains pending. |
| **MeloTTS** (English-v3) | ✅ | Real-weight e2e in pure C#. ([details](#melotts)) |
| **Spark-TTS-0.5B** | ✅ | Real-weight e2e bit-exact, fully in-engine (controllable mode): LM logits corr 1.0 (top-1 100%), greedy tokens 32/32 global + 179/179 semantic match Python, BiCodec wav corr 1.0 (factorized VQ, FSQ d-vector, AdaLN PreNet all corr 1.0). ([details](#spark-tts-05b)) |
| **Fish Audio S2 Pro** (`fishaudio`) | 🧪 | **Real-weight CPU run 2026-10-06:** "Hello, this is a test of the Fish Audio speech model." (seed 7, 69 frames, 3.2 s) transcribed word-exact by Whisper base.en — 18.5 min on 4 CPU cores, so the CPU path is for verification only. Dual-AR (36L slow + 4L fast) matches the official `DualARTransformer` to 2e-6 on a tiny random checkpoint (`tools/fish_audio/s2_dual_ar_reference.py`); the ModifiedDAC decoder matches the official code to ~1e-7 on a tiny checkpoint and 3e-6 on the real `codec.pth` (`tools/fish_audio/modded_dac_reference.py`); the tokenizer matches HF `tokenizers` on the S2 prompt set. Voice cloning: the codec encoder reproduced 690/690 codes of a real clip vs the official encoder (`modded_dac_reference.py`); **cloned-voice run 2026-10-06:** the generated clip above as reference (with its transcript), seed 7, "The quick brown fox jumps over the lazy dog." → 2.97 s, transcribed word-exact by Whisper base.en (CPU, 16.7 min). Not done: GPU and Swarm runs, multi-speaker/long-form runs. Weights are Fish Audio Research License (non-commercial). **Live Swarm run 2026-10-06 (swarm.hartsy.ai, AudioLab `fishaudio_tts`, engine alpha.264):** "Hello, this is a test of the Fish Audio speech model." transcribed word-exact by Whisper base.en (3.2 s, 44 s end to end). |
| **Fish Audio Drama 3** (`fishaudio-drama3`) | 🧪 | Qwen3.5-MoE 35B-A3B backbone + codebook tower + S2's ModifiedDAC, ported from fish-speech `fish_omni` (5415669). On a tiny random checkpoint run through upstream's own modules (`tools/fish_audio/drama3_reference.py`), the prompt hidden states match to 7.6e-6, the main-token logits to 1.6e-6, the teacher-forced tower logits to 7.2e-7 and the hidden state after a fed frame to 1.8e-6 (`FishAudioDrama3ParityTests`). Loads the FP8 build (experts → Q8_0), the GPTQ int4 build (→ Q4_0, bit-exact) and an unquantized one, plus `bf16`/`q8`/`q6`/`q5`/`q4` re-quantization through a disk cache. Multi-reference cloning, revision turns (`SpeechRequest.History` / `AudioResult.Turns`) and progressive streaming are in; streamed audio equals one-shot audio. Not done: any real-weight run, any GPU run (the Q4_0 MoE kernel and expert offload are untested on a device), the Whisper audit, AudioLab wiring. Weights are Fish Audio Research License (non-commercial). |
| **Haru-4B** (`haru`, full-duplex speech-to-speech) | 🧪 | Qwen3.5-4B trunk + VibeVoice acoustic codec + one-step MeanFlow head, `higurashi-ai/Haru-4B` @ `8d6e83bc` (Apache-2.0; the codec is the MIT VibeVoice tokenizer, whose card forbids voice impersonation without recorded consent and real-time voice conversion). Not a text-to-speech model: `ISpeechService.OpenDuplexAsync` (live, frame by frame), `RespondAsync` (a recording in, a reply of the same length out), `hartsy duplex` and `POST /v1/native/duplex/respond`; variants `haru`, `haru:q8`, `:q6`, `:q5`, `:q4` (language-model matrices converted once into a disk cache; native BF16 is 10.5 GB). **CPU, released weights, 2026-11-17:** against the upstream PyTorch model with the same BF16 weights widened to F32, hidden states 5.1e-5, text logits 4.8e-5, F32 PAD/EOP logits 2.7e-5, MeanFlow head 9.5e-7; a 16-frame conversation on a phone recording, greedy with every random draw replayed, gives identical tokens and text and audio within 1.9e-3 of peak (the model starts to speak by itself). Tiny checkpoint: codec, head, language model and the whole loop match upstream, DRY penalty equal on 8 histories ([details](../Research/HARU_ARCHITECTURE.md#evidence)). **GPU, RTX 3060, 2026-11-17:** `haru:q8` answers a real question in coherent English whose Whisper transcript (whisper-base, with its usual word errors) agrees with the model's text stream (8.1 GB VRAM) and with the codec's BF16 weights kept on CUDA the whole model stays resident under the Windows guard: 67 to 73 ms median per frame on an idle card (106-frame run, 3-second tail); a 5-minute run on a shared card gave 98 ms median, 226 ms p99 and 6.6% of frames over the 133 ms budget, so a live session needs a two to three frame output buffer; `q6`, `q5` and `q4` run faster (66 to 77 ms) but their replies are unintelligible, and `q4` differs from upstream at frame 3 (Q8_0 matches 16 of 16 tokens; `HaruQuantizedParityTests`, CUDA). Native BF16 has CPU parity only, no GPU run. **Live, 2026-11-17:** `GET /v1/native/duplex/ws` and `DuplexVoiceSession` run a paced conversation: a 10-minute session on the 3060 (`haru:q8`, 8 kHz microphone audio, two frames of lead, quiet card, counters as fixed in #972) had 0 late frames, 0 rebases, 0 dropped audio or reply frames, compute median 59 ms, p99 83 ms, max 223 ms ([details](../Research/HARU_ARCHITECTURE.md#evidence)). **Not done:** a remote client over a real network, a lead-0 run, a 4090 run, a mixed Q8_0/K-quant file (none of three tried was coherent), echo behaviour (an 8 kHz microphone stream was resampled and answered coherently; a real phone line was not tried); no AEC in the engine (use headphones); base model, no instructions or tools. `HaruRealWeightsTests` is opt-in (`HARU_REAL_DIR`). |
| **Haru-122B A10B Preview** (`haru-122b`, `haru-122b:192e`, full-duplex speech-to-speech) | 🚧 | The Haru-4B loop on a 48-layer Qwen3.5 mixture-of-experts trunk (160 or 192 Japanese-pruned experts, top 8, a trained router bias), `OS-Software/Haru-122B-A10B-Preview-NVFP4-JA-Pruned-GGUF` @ `36b30b10` (Apache-2.0; the codec is the MIT VibeVoice tokenizer, with the same voice-rights note as Haru-4B). The experts stay GGUF NVFP4, mapped from the file; a CUDA expert cache holds the ones routed most and uploads the rest, and every other backend refuses with the memory it would need. **Done (CPU, F32):** router bias, expert count from the file, NVFP4 reads and the per-expert output scale against the upstream modules on a tiny checkpoint ( [details](../Research/HARU_ARCHITECTURE.md#haru-122b)). **Done (RTX 4090, 55 GB RAM, 2026-12-16):** three 300-frame conversations (English twice, Japanese once, temperature 0.7, a card and a reference voice) speak sentence by sentence and the Japanese one answers the question. **Runs and is correct, not real time:** 321-394 ms per frame against a 133 ms budget, first frame 55-117 s, expert cache hit rate 51-62 %, 0.8-1.1 GB uploaded per frame. **Not done:** the CUDA kernel and tiny-model offload runs on the RTX 3060, speed work (host-RAM expert cache), Vulkan (no NVFP4 shader; refused); the RTX 3060 cannot hold the dense part. |
| **Breeze TTS 2** (`breeze`) | 🧪 | **Real-weight CPU run 2026-10-06:** plain ("Hello, this is a test of the Breeze speech model."), voice design (cfg 4) and cloned voice ("The quick brown fox jumps over the lazy dog.") all transcribed word-exact by Whisper base.en. T5Gemma2 encoder and Qwen3 backbone + depth decoder match the official modules on tiny random checkpoints (`tools/breeze/`). Reference clips go through the audio tokenizer's own Mimi encoder (the main checkpoint's `codec_model.*` is a different encoder). Not done: GPU and Swarm runs. Weights are research / non-commercial. **Live Swarm run 2026-10-06 (AudioLab `breeze_tts`, alpha.264):** "Hello, this is a test of the Breeze speech model." transcribed word-exact (4.1 s, 48 s end to end). |
| **FishSpeech 1.5** | ✅ | DualAR LM verified: slow (24-layer) corr 1.0, fast depth-LM (4-layer) corr 0.9999. Firefly-gan-vq codec decode corr 1.000000 (maxAbs 5.0e-6) vs fish-speech v1.5.1 (`PARITY_VERIFICATION.md:121`). Swarm e2e word-correct 2026-07-13/14. Not verified: voice cloning (the Firefly encoder is not ported). |
| **Dia-1.6B** | ✅ | **Swarm e2e word-correct 2026-07-15 (10/10, all 3 turns) — root cause was the WRONG CHECKPOINT.** The full transformer was already bit-exact; the "loops *Hello there* / non-verbal garbage across seeds" symptom was the engine faithfully running the **old** `nari-labs/Dia-1.6B` release. ([details](#dia-16b)) |
| **Orpheus** | ✅ | **Swarm e2e word-correct 2026-07-14** (Llama-3.2-3B + SNAC-24k). Fix was the prompt frame (missing BOS 128000 + StartOfAi 128261/StartOfSpeech 128257). Perf: 10 s via a fused BF16 lm_head GEMV (lm_head was 90% of decode). |
| **Bark / Chatterbox / VibeVoice / FishSpeech** | ✅ | Swarm e2e word-correct (2026-07-13/14). ([details](#bark--chatterbox--vibevoice--fishspeech)) 2026-10-15: VibeVoice-1.5B fixed to upstream (PR #422), gate mean WER 1.573 to 0.073 against upstream 0.117; Bark and Chatterbox at parity. |
| **VibeVoice-Realtime-0.5B** (`vibevoice:realtime`) | 🔧 | **2026-08-10**: split-LM architecture built and loads against the real checkpoint (4-layer text encoder + 20-layer TTS backbone as two genuinely separate weight-bearing Qwen2 stacks, binary EOS classifier, `tts_input_types` splice — all confirmed from the real 608-key `model.safetensors`, not the architecture doc's prose). **Cannot generate yet**: the released checkpoint ships a decode-only acoustic VAE (zero encoder keys at all), so zero-shot voice cloning is architecturally impossible against it; upstream's own precomputed per-speaker `.pt` voice caches (confirmed via pickle disassembly: nested `DynamicCache` objects, not a flat state dict) need a dedicated deserializer that doesn't exist yet. `Synthesize`/`SynthesizeStream` throw `NotSupportedException` rather than produce unconditioned audio. Not yet surfaced in the AudioLab UI. |
| **StyleTTS2** (LibriTTS, clone) | ✅ | **Clone e2e word-intelligible 2026-07-15** (in-process; Whisper recovered 5/7 content words from a reference-voice clone). Re-checked 2026-09-30 on the 3060 through the production front-end (espeak `en-us` with punctuation, clean 24 kHz reference `sesame/csm-1b` `prompts/read_speech_c.wav`): whisper-medium content-word recall 100 % on a 15- and a 30-word sentence, 75–100 % on a 5-word one. ([details](#styletts2)) |
| **NeuTTS** | ✅ e2e | Default and clone paths have recorded consumer evidence; wider voices and numerical parity remain separate gates. 2026-10-15: prompt tokens and phonemes match upstream (PR #420); gate sentences 02-05 mean WER 0.231 to 0.018, upstream 0.003. |
| **Zonos-v0.1** (transformer) | ✅ | **Voice clone e2e word-perfect through the Swarm gallery 2026-07-17.** Installed as `Audio Models/Zonos/transformer`; `GenerateText2Image` with a real reference clip saved to the output gallery, Whisper medium.en transcribed *"Hello, this is a test of the Zonos Text-to-Speech System."* — verbatim, including the coined word "Zonos". ([details](#zonos-v01)) |

## STT

| Model | Status | Notes |
|---|---|---|
| **Whisper** (tiny → large-v3, `*.en`) | ✅ | JFK clip transcribes correct content words (verified 2026-07-13; the end-to-end test was removed in the 2026-08-06 suite cleanup). **Swarm e2e word-perfect 2026-07-13** on the real JFK clip; fixed the `en-US` default-language crash (locale-code normalization). **English-only `.en` checkpoints fixed 2026-09-30 (alpha.221):** they returned an empty transcript after running to the token limit because their special-token layout sits one below the multilingual one (EOT 50256, SOT 50257, prompt = SOT + `<|notimestamps|>`, no language/task token, vocab 51864) and every id was hardcoded to the multilingual layout. `WhisperEnglishOnlyTests` (Integration+RealWeights, CPU): `whisper-small.en` JFK 11/11 content words in 64 s, `whisper-tiny` transcript unchanged. Variants `whisper:tiny.en|base.en|small.en|medium.en`; `distil-small.en`/`distil-medium.en` share the layout. **GPU-resident decode 2026-09-30 (alpha.227): small.en on the RTX 3060 transcribes 2 / 5 / 10 s utterances in 124 / 116 / 194 ms median** (in-process, warm; 16 kHz and 8 k → 16 k narrowband alike, JFK 11/11, narrowband recall = 16 kHz), with the same tokens as the prior build for small.en, tiny, small, medium and distil-large-v3 / v3.5 ([results](../../benchmarks/results/2026-09-30_whisper_3060_perf.md)). **Log-mel matches the reference 2026-10-01 (alpha.233):** the 400-point centered STFT (201 bins, 3000 frames → 1500 encoder positions) replaced a 512-point uncentered one (2997 → 1499); against HF `WhisperFeatureExtractor` the normalized log-mel differs by at most 1.6e-5 (80 mels) / 2.6e-5 (128), and CPU greedy tokens equal an HF reference decode on 140 of 144 cases across tiny, base, small.en, medium and distil-large-v3 / v3.5 ([parity](PARITY_VERIFICATION.md#stt)). small.en on the 3060: 95–116 / 105–119 / 173–178 ms median for 2 / 5 / 10 s, gate met; narrowband recall gate (full clip and slices ≥ 5 s) met, the 2 s slice's recall informational ([results](../../benchmarks/results/2026-10-01_whisper_logmel_3060.md)). **Exact GELU 2026-10-01 (alpha.235):** the encoder (both conv-stem activations, every MLP) and the decoder (every MLP) use Whisper's erf GELU instead of the tanh approximation; with the alpha.233 log-mel the CPU greedy tokens equal an HF reference decode on all 144 cases (tiny, base, small.en, medium, distil-large-v3 / v3.5; 12 clips, with and without timestamps), from 140 with the tanh form; small.en latency on the 3060 unchanged ([results](../../benchmarks/results/2026-10-01_whisper_erf_gelu_3060.md)). **Long-form:** windows of up to 30 s, cut near each window's end in a quiet stretch where one exists, then joined. Run 2026-10-28 for `whisper:medium.en` only, on CUDA (RTX 4090); the other variants were not run ([PARITY](PARITY_VERIFICATION.md#stt)). **Word timestamps (2026-11-17):** `WordTimestamps` returns true per-word spans for the Whisper family by cross-attention DTW (OpenAI method; alignment heads from `generation_config.json`, upper-half fallback), and `AudioRequest.AlignText` times known text instead of transcribing. Verified on `whisper-base`, CPU, one window: a 13-word clip with each word voiced on its own, every word over its measured burst on both paths. Not run: GPU, multi-window, non-English, distil (its teacher heads do not fit, so it uses the fallback heads). |
| **Whisper streaming** (RealtimeSTT) | ✅ | LocalAgreement-2 + JFK streaming. **Long-form:** the engine gives it the same 30 s windows as Whisper; no long-form run is recorded. |
| **Moonshine** | ✅ | Tests pass. **Swarm e2e word-perfect 2026-07-13** on real (JFK) + synthetic clips; ~2 s for 9 s audio on the 3060. **Long-form:** windows of up to about 29.7 s (decoder positions less one, over 6.5 tokens/s). Run 2026-10-28 for `moonshine:base` on CUDA (RTX 4090) ([PARITY](PARITY_VERIFICATION.md#stt)). |
| **Moonshine streaming** (tiny/small/medium) | ✅ | Real-weight parity verified 2026-07-19 for tiny (encoder/decoder cosine ~1.0); small and medium parity not run. **Engine-wired 2026-07-20** as `moonshinestreaming`; JFK clip word-perfect end-to-end (CPU, size not recorded). Full-utterance batch only; true chunked/incremental streaming not yet implemented. **Long-form:** windows capped at 30 s (its decoder positions would allow 68.8 s). On CUDA, small and medium need the attention merge-buffer fix in PR #578 (a linear-shape mismatch without it); tiny loaded. In the recorded runs medium dropped the last window of a 329.5 s clip: it decoded zero tokens on CPU, and the same 45 words were missing on Vulkan and CUDA (known behavior). Run 2026-10-28 on CUDA (RTX 4090) for tiny (64.3 s take only), small and medium, and on CPU and Vulkan for medium's 329.5 s clip ([PARITY](PARITY_VERIFICATION.md#stt)). |
| **Kyutai STT** (stt-1b / 2.6b) | 🔧 | Shares the moshi backbone; parity pending (no depformer). **Long-form:** windows of up to about 29.3 s (1B) and 56.3 s (2.6B). Run 2026-10-28 for the 1B on CUDA (RTX 4090); the 2.6B was not run ([PARITY](PARITY_VERIFICATION.md#stt)). |
| **Cohere Transcribe 2** (`coheretranscribe`, 2B; `coheretranscribe:nano`) | ✅ 2B / 🧪 nano | `CohereLabs/cohere-transcribe-2.0` @ `e7a14c47` and `-nano` @ `d99838e2`, Apache-2.0, 14 languages, 48-layer Conformer encoder (the shared `ConformerLayer`) and an 8-layer cached decoder; `hartsy transcribe -m coheretranscribe [--timestamps | --align-text]`. **RTX 3060, 2026-12-16, exact GEMMs:** 28 test clips in 14 languages, 56 of 56 transcripts equal the official `transformers` code's (nano 28 of 28), verbatim WER 9.25 % (69/746 words) and CER 12.23 % (ja, zh), 0.078 real-time factor, peak card use 6.2 GB (0.7 GB of it other use). Word times from the two alignment heads: 942 words, every start and end equal to the official code's to the hundredth of a second, except 5 of the 52 Japanese and Chinese words carrying characters the decoder tokenizer has no piece for, which are one frame off (see [PARITY](PARITY_VERIFICATION.md#stt)). `--align-text` takes one 35 s chunk and assumes the text is in the audio (text that is not spoken is still laid over it). **Long form:** a 62.5 s LibriSpeech clip cut into two chunks at 32.9 s gave the official text and all 149 word times exactly, including the 7 words within 2 s of the border, in 2.5 s. The same 28 clips re-run on the 3060 at the merged head (2026-12-16 22:00 EST, build of 9716a3eca, shared card, peak 6.5 GB): 0 text differences, 0 boundary-head and 0 CTC-only times off by a frame, the same 5 ja/zh words one frame off; the long-clip and stage-parity tests passed; speed over 27 clips after warm-up: plain decode 27.8 s, decode plus words 31.7 s, known text 16.9 s. The nano matches stage by stage, but its own word times were not compared with upstream's. **Not run:** Vulkan; the 2B stages on CPU; Thai, Lao and Khmer windows; the aligner against real torchaudio; a speed comparison with upstream on a GPU (the reference ran on CPU). |

## Turn detection

**Fish Realtime1-Mini ATD** 🔧 The opt-in `FishAtdScorer` connects the streaming mel frontend, causal audio
encoder, Qwen3.5 trunk and turn decoder. [Component checks](PARITY_VERIFICATION.md#fish-realtime1-mini-atd)
cover reduced synthetic weights and recorded scores. Checkpoint comparison and microphone tests remain open.

## Speech input for language models

**Fish Realtime1-Mini Thinker** 🔧 `FishThinkerAudioEncoder` turns one 128 by 100 mel block into 13
embeddings of width 2048. [Reduced CPU checks](PARITY_VERIFICATION.md#fish-realtime1-mini-thinker)
cover streaming, bounded attention, cancellation and the 16 kHz `EncodePcm` frontend. Advance by 16,000
samples after each 16,240-sample continuing call. A final call emits 1 to 14 embeddings and resets the
stream. `FishThinkerSession` combines these blocks with caller-supplied text token IDs and returns
Qwen3.5 vocabulary logits. Engine's `FishThinkerReplyService.Generate` takes contiguous 16 kHz mono
chunks, supplies the overlap and samples after the last chunk. It streams visible answer text and
returns proposed calls for host approval at a clean stop. The caller supplies text history and keeps
the session exclusive. Every started turn resets the session on exit. For output, `GenerateSpoken`
takes a caller-selected synthesizer lease and delivers mono sentences at its sample rate. Cancel
the turn and clear queued playback on interruption.

For a tool follow-up, keep earlier turns in `History`. Call `WithToolRound` with the currently offered
tools and only the messages appended by `ToolLoop` during this spoken turn. Include each assistant
call group followed by its results in order, including denials. Pass the returned options and the same
PCM samples to the next generation. This repeats audio encoding so the service can release the session
while the host waits for approval. Trained Thinker weights, its released tokenizer and real microphones
remain open.

## Wake word

| Model | Status | Notes |
|---|---|---|
| **Wake front-end + backbone** (openWakeWord mel + Google `speech_embedding`) | ✅ | Real-weight parity vs the shipped ONNX graphs under onnxruntime 2026-08-16: mel max abs 2e-3, embedding relative L2 2e-3. Constants were read out of the graphs, not the upstream docs, which are wrong — n_fft/window is **512** (not the commonly cited 25 ms), hop 160, 32 bins, power spectrum, `10·log10`, floor `max − 80 dB`. Backbone activation is a **clipped LeakyReLU** `max(leaky(x,0.2), −0.4)`, not ReLU. Weights via `OnnxWeightLoader`; forward passes are C#. |
| **Wake heads** (openWakeWord family) | ✅ | All three shipped architectures load and match onnxruntime within 1e-4 (alexa agrees to 7 decimals). They genuinely differ: `alexa` has no LayerNorm, `hey_mycroft` does, `hey_jarvis` prefixes weights with `model.` **and bundles a second `verifier_model.*` that must not be loaded as the main head**. The loader discovers width and LayerNorm presence from the weight names. hey-buddy's gated/residual heads are a different architecture and are not supported. |
| **Wake streaming pipeline** | ✅ | Reproduces openWakeWord's streaming contract (1280 new samples + 480 left context per mel call), verified against a Python implementation of the same contract over 11 s of real speech: 113 consecutive scores within 1e-4. Diverges deliberately by withholding scores until 76 real mel and 16 real embedding frames exist (~1.3 s) instead of seeding buffers with random audio. |
| **Wake routing / config / webhooks** | ✅ | Per-word settings (threshold, smoothing, refractory, `route` tag, `requiredSpeaker`) persist to `{modelRoot}/wake-words.json` via `WakeWordConfigStore`, written atomically; `wake-train` records its measured threshold there so the number is not lost when the command exits. Detections POST to configured webhook URLs so out-of-process services can subscribe. `route` is opaque to the engine — it is echoed on the detection event and never interpreted, which is what lets one engine feed several agents. |
| **Wake satellite transport** | ✅ | TCP + Wyoming-style framing; device-keyed sessions, ping/pong, seq-gap reset. Hosted by the API server behind `HartsyInference__WakeEnabled`. Cost: 11 s of audio through the full mel→backbone→head chain completes in under 2 s wall clock in Release **including** model load and test-host startup (RTF < 0.18), so one worker thread sustains at least ~5 concurrent satellites; the precise per-chunk figure has not been isolated. In Debug it is roughly 10x slower — do not benchmark this on a Debug build. |
| **Custom wake-word training** | ✅ | `hartsy wake-train "<phrase>"` synthesizes the phrase across Kokoro voices, augments (gain + noise), embeds through the frozen backbone via the real `WakeDetectionPipeline` (so training features cannot drift from inference features), and fits a ~213k-param head with hand-written Adam. Backward pass is gradient-checked against an independent double-precision forward; deleting one ReLU derivative moves it 3,400%. Verified end to end 2026-08-16: `"hey hartsy"` trained on 3 voices **fired at 0.6961 on a 4th voice it never heard** and stayed silent through 11 s of unrelated speech. ⚠️ **Two honest limits.** (1) The auto-suggested threshold overfits a small held-out set — it proposed 0.90, which would have *missed* that unseen-voice detection at 0.6961; treat it as an upper bound and lower it. (2) False accepts are reported per hour precisely because a small negative set looks fine as a percentage and is unusable in a room: with one negative recording the run reported ~1.8%/window ≈ 800/hour against openWakeWord's target of <0.5/hour. Point `--negative-audio` at hours of real room audio. |
| **Silero VAD v6** | ✅ | Ported and parity-verified against the shipped ONNX under onnxruntime: **4.77e-6 max abs over 343 chunks** of jfk.wav, non-vacuity proven by perturbing the reference. Architecture: right-only reflect pad of 64 (NOT symmetric) → fixed-DFT Conv1d STFT (kernel 256 / stride 128) → **magnitude** → 4-conv encoder k3 pad1 strides 1/2/2/1 → **ReLU on the LSTM hidden state** (absent from every written description of this model) → LSTMCell(128) → final conv → sigmoid. For the fixed 576-sample contract the encoder collapses to T=1, so the graph's trailing `ReduceMean` is vacuous and is not implemented. ⚠️ **Upstream ships two different revisions of this model**: `silero_vad_16k.safetensors` and `silero_vad.onnx` on silero-vad master have identical architecture and an identical fixed DFT basis, but every learned tensor differs (correlations 0.90–0.99, max abs up to 18). We derive our safetensors from the **ONNX**, because the ONNX is what silero's own `utils_vad.py` runs and what everyone benchmarks against. The original upstream safetensors is re-downloadable from `raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad_16k.safetensors` (md5 `8e4a09a0fa2dfa1d09441da4c110b2fd`) if that choice is ever revisited. Since 2026-09-30 the forward runs the STFT and the four encoder convolutions as matrix products over time-major activations; re-verified against the same onnxruntime reference at **8.9e-7 max abs over 343 chunks**. **Not yet gated into the wake pipeline** — it exists as `SileroVad`/`SileroVadStream` and is the next integration step. |
| **Cleanup of generated audio** (no model) | ⚠️ opt-in | `Dsp/Cleanup/AudioCleanup`, off by default; with `off` the samples are untouched. `buzz` takes out the waveform that a frame-based decoder repeats with every latent frame; the model supplies the frame length. Two clean 30 s recordings came back as the same arrays, but that is not a promise for all music: a synthetic note held for 30 s on an overtone of the frame rate opened the test by itself and changed the audio by -51 dB, and so did hi-hat samples alone on every third frame, which moved by -23 dB. On the 59 s song `vocal60_windows.wav` from ACE Music V1 Flash it lowers the pattern by 5 / 16 / 18 dB at 1.5-6 / 6-12 / 12-16 kHz. **Limits for music that repeats with the frames** (amplitude lost, synthetic parts mixed into real songs): identical drum samples every third frame 1 %, every second frame about 13 % (measured in a synthetic song); a 100 Hz note held for the whole song 3 to 18 % above 600 Hz, a 50 Hz one about 20 %; a note at the frame rate itself cannot be told from the pattern. `light` and `strong` add up to 6 or 10 dB of hiss reduction in quiet moments. **That part is unproven:** it cannot tell soft treble from hiss, and made quiet treble above 4 kHz darker on two clean recordings. CPU only: 208 s of stereo at 48 kHz took 13 s (`buzz`) or 24 s (with hiss) of CPU time and about 0.4 GB of memory. Used by ACE Music V1 Flash (`hartsy music --cleanup`); not tested on other models. |
| **RNNoise** (xiph noise suppression) | ✅ | Installs from xiph's own release: `RnnoiseInstaller` fetches the `rnnoise_data-<sha256>.tar.gz` upstream's `download_model.sh` fetches from media.xiph.org, refuses it unless the SHA-256 matches the one upstream pins in `model_version`, and converts `models/rnnoise10Ga_12.pth` — the checkpoint behind the C library's default tables — in C#; `tools/convert_rnnoise.py` is the offline reference and produces a tensor-identical file. BSD-3-Clause; nothing is re-hosted. Parity with upstream's float build: median 0.017 % per-frame error on real speech ([evidence](PARITY_VERIFICATION.md#wake--front-end)); upstream's stock build runs conv2 and the GRUs on int8 copies and is not the like-for-like reference. Through `RnnoiseStream` at 16 kHz: 40 ms latency, and on jfk.wav with white noise at 5 dB SNR the SNR goes from 5.0 to 11.1 dB, noise between words drops 32.6 dB and speech keeps its level within 0.4 dB. ✅ **Voice front-end gate met at `RnnoisePrecision.Int8`** (redefined 2026-10-01 to the live 20 ms cadence on one core: quiet p50 ≤ 3 ms and p99 ≤ 5 ms; with 4 memory-streaming threads no late frame and p99 ≤ 10 ms; 0 B and no GC; `VoiceFrontendBenchTests` on an i7-6900K). F32 misses it under load.<br>• **Int8, since alpha.234, for the voice front end only:** conv2 and the GRUs run on the int8 tables upstream's default C build compiles in (`RnnoiseInt8Tables`, byte-equal to gcc's arrays), with uint8 codes and exact int32 sums as that build makes them; conv1 and the heads stay F32. 3.2 MB of weights per 10 ms instead of 11.5 MB, 4.5 MB per paired 20 ms instead of 16.9 MB. Parity with upstream's default build: median 0.034 % / 0.053 % (clean / noisy). SNR 5.0 → 11.1 dB, gaps −33.0 dB, speech −0.4 dB; Whisper small.en recall 100 % at both precisions on every row. Spinning clock: quiet p50 1.07–1.08 ms, p99 1.20–1.59 ms; 4 streaming threads p50 1.80–2.11 ms, p99 3.56–4.25 ms, none late; 8 threads p99 4.34–6.17 ms.<br>• **Sleeping clock, as the audio thread runs:** under `schedutil` the core idles between frames and runs at 1.3–1.7 GHz, so a frame takes about 2.7× longer: quiet p50 2.93–2.94 ms, p99 3.91–4.05 ms; 4 streaming threads p99 5.84–6.90 ms, none late.<br>• **The wake stack stays F32:** `WakeModelSet` loads `RnnoisePrecision.Float`, and a test holds it there with the int8 tables installed.<br>• **F32 under load:** layer-major pairing (alpha.231) cut it to 16.9 MB per 20 ms, but at the live cadence with 4 streaming threads F32 still measures p50 6.6–7.3 ms and p99 10.5–11.1 ms. The cause is memory stalls: each stage takes its weight bytes over the thread's share of DRAM bandwidth. |
| **Speaker identification** | ✅ | `Speakers/` — CAM++ (192-d) embedding, L2-normalized centroids on disk, cosine scoring with open-set rejection. Wired into detection: events carry `speaker`, and `WakeWordConfig.RequiredSpeaker` is now **enforced** (it fails CLOSED when identification is unavailable — silently ignoring a restriction is worse than missing a trigger). Scores the wake word together with the command that follows it, because text-independent verification degrades badly at wake-phrase length. ⚠️ Threshold **0.35 is uncalibrated** — no EER measured on this codebase or a real microphone. Every match logs the nearest name and raw score, so calibration data accumulates in production logs. CAM++ weights are read from the Chatterbox bundle (`Models/audio/tts/ResembleAI--chatterbox/s3gen.safetensors`); no standalone checkpoint is present. |
| **Wyoming / Home Assistant endpoint** | ✅ | `Wyoming/` on port 10600, off by default (`HartsyInference__WyomingEnabled`). Implements `describe`→`info`, `ping`/`pong`, `transcribe`+`audio-*`→`transcript`, `synthesize`→`audio-*`, `detect`→`detection`/`not-detected`. ASR/TTS route through the same `InferenceQueue` as HTTP routes. ⚠️ **Real Wyoming framing differs from the satellite protocol's**: it writes `data` as a separate `data_length`-prefixed block, not inline, so this needed its own codec — a test written against our own writer would have passed while HA desynced on its first request. Also, Wyoming's `info` decoder fails **silently** on a missing key, so the manifest writes every field unconditionally including explicit nulls. Streaming ASR/TTS variants are not implemented and correspondingly not advertised. Wake scoring is host-supplied via `WakeDetectorFactory` and is **not yet wired**, so HA sees ASR and TTS but not wake words. |

## Codec / voice conversion / music / separation

| Model | Status | Notes |
|---|---|---|
| **OpenVoice** (tone-color VC) | ✅ | Conv2d + GRU + speaker encoder validated. |
| **CAM++ / CamPlus** (speaker) | ✅ | From `funasr/campplus_cn_common.bin`. |
| **S3Tokenizer** | ✅ | From the `s3tokenizer` package. |
| **Vocos / vocoders** | ✅ | Test passes. |
| **GPT-SoVITS HuBERT / CosyVoice sub-encoders** | ✅ | Validated above. |
| **ACE-Step v1** (music DiT 3.5B) | Code only (no catalog id). Evidence: ✅ | DiT ~1e-8 + DCAE decoder corr 1.0 + vocoder corr 1.0; full e2e on CUDA/3060 (bf16 + `HighPrecisionGemm`) writes finite audio. |
| **ACE-Step v1.5 turbo** (music DiT 2B) | ✅ | DiT/cond-encoder/8-step loop all corr 1.0 (~1e-6) vs torch oracle on the real Comfy-Org turbo weights; Oobleck VAE corr 0.9999999999; e2e finite tonal stereo on CUDA. Songs decode in parts: 600 s finishes on an RTX 3060, 8.2 GB peak. ([details](#ace-step-v15-turbo)) |
| **Mimi** (codec) | 🔬 | DSM moshi-native decode has bit-exact reference evidence; CSM requires its bundled 32-codebook variant. Do not generalize across codec checkpoints. |
| **MusicGen / AudioGen** | ✅ | T5-base corr 1.0 + decoder logits corr 0.999999 + EnCodec-32k decode corr 1.0; e2e on CUDA writes music-like audio. 5 bugs fixed (T5/EnCodec). |
| **YuE** (music, Stage-1) | ✅ | Stage-1 7B LM corr 1.0 (argmax 8/8) + XCodec (SoundStream) decode corr 1.0 → generates 16 kHz vocal audio. ([details](#yue)) |
| **HeartMuLa** (oss-3B) | ✅ | LM corr 0.9996–0.9999 + HeartCodec rewritten: flow-match estimator corr 1.0 + ScalarModel corr 1.0 → generates 48 kHz audio (CPU + CUDA). ([details](#heartmula)) |
| **YuE2** (music, 3B AR+NAR) | ✅ | Shares only its name with YuE v1 — different stack, tokenizer, codec and sample rate. All six parity gates pass against `yue2_infer` 0.1.5: AR greedy logits + tokens, the exported KV prefix the acoustic stack consumes, the acoustic velocity, the full 32-step midpoint solve, the Oobleck VAE, and the logit processor. Generates up to six minutes of 48 kHz stereo with intelligible sung lyrics, via CLI, HTTP and the AudioLab extension. **Faster than the reference implementation end to end** ([details](#yue2)) |
| **ACE Music V1 Flash** (music, 2B LM + flow) | ✅ | Not a version of ACE-Step. Every stage matches upstream on the released weights, in BF16 and with ComfyUI's INT8 ConvRot file. Writes songs of up to ten minutes at 48 kHz stereo through CLI and HTTP on an RTX 3060, with about 4 GB of card memory for its own use. Restricted licence: a credit must be shown, and a music generation service needs a separate one. ([details](#ace-music-v1-flash)) |
| **MiniMax Music 3** | ✅ | Prompt ids exact; condition encoder, DiT block 0 and the full 36-layer DiT match diffusers (meanAbs < 1e-3); vocoder maxAbs 1e-4 with a distinct stereo fold; window/crop geometry reproduces the reference's 529408-sample stitch. Generates real 44.1 kHz stereo on CUDA. AR parity corr 0.9999989 on CUDA, flow parity corr 0.999996, and end-to-end output confirmed by ear as real music with intelligible sung lyrics. ([details](#minimax-music-3)) |
| **Magenta RealTime 3** (`magenta-rt3`, live music, 48 kHz stereo) | 🔬 | Text-to-music with live style changes; audio input and audio style prompts are not part of this version. MusicCoCa, the depthformer and the SpectroStream decoder each match upstream; the 3060 does not reach real time (RTF 2.11). Nobody has listened to the output yet. ([details](#magenta-realtime-3)) |
| **RVC** (voice conversion) | 🔬 | RMVPE front-end wired as the default F0 estimator (`VcCatalog.ConvertRvc`), corr 1.000000/maxAbs 9.5e-8 vs real `rmvpe.pt` ([details](../Checklists/PARITY_VERIFICATION.md)). YIN remains selectable via `f0_method`. RVC flow/decoder + index/protect/rms_mix_rate still pending. |
| **DeFormer S and M** (separation) | FP32 reference | [12 stereo stems](../Research/DEFORMER.md) through local FX. Both official checkpoints passed every channel on the numerical fixture. Local files only, CC BY-NC 4.0. Musical quality and long recordings remain untested. |
| **Demucs** (separation) | ✅ e2e | Real htdemucs CPU output: four distinct stems; full numerical parity remains pending. See consumer-path evidence above. |
| **Kim_Vocal_2** (vocal separation, UVR MDX-Net TFC-TDF-UNet, `-m kim-vocal-2`) | ✅ CPU, CUDA, Vulkan F32 | Matches the reference on the real weights (2026-11-26, `audio-separator` 0.30.2 + LongCat `separate_vocals`): every network block relRMS at most 1.2e-6, stem 8.1e-7, 16 kHz vocals against librosa `soxr_hq` 2.7e-4 with the first resampler stand-in, 2.5e-5 from python-soxr with the current one on a stand-in reference stem ([parity](PARITY_VERIFICATION.md)). Real CLI run: a constructed 8 s mix separates from SI-SDR 0.51 dB (mix) to 17.10 dB, 5 m 58 s on a Debug build. On a second speech clip the 44.1 kHz stem matches to 6.2e-7 and the 16 kHz hand-off to video recipes is 2.3e-4 from `soxr_hq`. The parity test also passes on CUDA (RTX 3060, two machines) and Vulkan (RTX 4090 and RTX 3060), 2026-11-26, `03be72744` and `12902f63b`; when those ran, Vulkan took the decoder's transposed convolutions on the host (31 to 41 s per chunk on one RTX 3060, about 1.3 s on CUDA); a Vulkan shader was added later on 2026-11-26. `fx separate` runs it on the engine's GPU backend: through the CLI on a server RTX 3060 (CUDA, 2026-11-26, `8a0ed543c`) the stem is 2.3e-5 relRMS from `main`'s CPU stem, 3 s against 139 to 143 s for a 7.44 s clip. On another RTX 3060 (same head, 2026-11-26) the CUDA and Vulkan stems are 1.1e-5 and 1.0e-5 relRMS from the CPU stem. The video pre-step stays on the CPU. SwarmUI: AudioLab does not offer the model yet; a local AudioLab change ran it in a separate instance with output bit-identical to the CLI (2026-11-26, engine `586847e90`). The out-of-memory fall back to the CPU triggered on a card under CUDA (server RTX 3060 with 728 MiB free, 2026-11-26, `586847e90`), with a stem bit-identical to an earlier CPU run there; it has not been triggered under Vulkan. Quantization and LoRA do not apply: the only released weights read for this port are 32-bit float ONNX (66.8 MB), with no quantized release to compare against, and a vocal separator takes no LoRA adapter; it runs in F32 only. `--separate-vocals` ran through LongCat-Video-Avatar 1.6 (server RTX 4090, 2026-11-26, `1ce13303a`): the output soundtrack is 20.06 dB SI-SDR against the clean speech, from a driving mix at -6.48 dB; lip sync and frame quality are not claimed. Licence of the weights unstated. ([details](../Research/KIM_VOCAL2_SEPARATOR.md)) |
| **Inworld Voice Isolator** (speech isolation, 48 kHz, `-m voice-isolator` offline 64M and `-m voice-isolator-realtime` causal stream 58M) | 🔬 | Apache-2.0 code and weights. Real weights match the upstream golden fixtures through the renderer and stream classes (CPU F32, 2026-11-26, worst max abs 5.7e-7 at tolerance 1e-4). The engine/CLI path ran on the final build (2026-11-26, 3060): `fx separate sample_14.wav -m voice-isolator -b cuda` exits 0 in 21 s and `-m voice-isolator-realtime -b cuda` exits 0 in 37 s, both on CUDA (2026-11-26, commit f9b2a2178). Transcripts: offline WER 2.8%, realtime WER 0.0%. **Backends:** both models run on CUDA or Vulkan when the engine has one (CPU rerun when the card is full); on the final head the device runs beat the CPU on every golden case. Device golden cases (real weights, 3060, final head, 2026-11-26): CUDA max abs 1.2e-7 to 1.8e-7 and Vulkan 1.7e-7 to 5.7e-7, both at the CPU level. An earlier CUDA run (2.6e-5 to 8.5e-5) was TF32 GEMMs; the network now runs under `ExactGemmScope`. `VoiceIsolatorGoldenParityTests` also passed 12/12 on real weights on an RTX 4090 (2026-12-04, engine main `cd1651d31`, including Vulkan; per-case errors not recorded). The STFT stays on the host (`IBackend.Stft` has no GPU path). The Mamba causal-conv runs on CUDA and Vulkan backend ops; the CPU keeps its host loop, which is faster there. Intelligibility (Whisper medium.en transcription of `fx separate sample_14.wav` output, 2026-11-26, 3060): the offline voice transcribes with 1 error in 36 words (WER 2.8%) and the realtime voice with 0 (WER 0.0%), against Whisper's transcript of the input clip (a reference from the same ASR, not a human transcript). Exit codes alone do not qualify. **Listening check (the user, by ear, 2026-11-26):** the user said "yes sounds great" on five files of `sample_14.wav`. Provenance, as reported by the run owner (not independently re-run): the offline voice `85d9df99…` and offline background `65981dc6…` are the CUDA device-route run from the final batch. The realtime voice `3fce274f…` and realtime background `ac78d4bd…` are from an earlier realtime run that was routed to CPU (before the routing change); the CPU build at `210dfbe09` gives the same hashes. The input `b475f5ce…` is the fixture `sample_14.wav`. A second CUDA offline run at head `c6ebb2f9` gives a byte-identical voice (`cc49623f…`), so the device route is run-to-run deterministic at that head. The listened offline voice `85d9df99…` comes from an earlier build and differs from that head by at most 3 LSB int16 (mean 0.23, about 23% of samples). So the device-route offline pair was heard, and the realtime device route was not. The row stays 🔬 until the device realtime outputs are confirmed by ear. ([parity](PARITY_VERIFICATION.md)) ([details](../Research/VOICE_ISOLATOR_ARCHITECTURE.md)) |
| **CSM** (Sesame) | ✅ | Fixed 2026-07-21 (unsloth/csm-1b key remap + bundled 32-cb Mimi + I32 codes dtype + real all-zero EOS + `[speaker]text` prompt template); Whisper word-perfect on two independent sentences. `hartsy speak -m csm`. |
| **Stable Audio Open Small** | 🔬 | Every stage matches stable-audio-tools on the released weights since the 2026-12-10 prompt fix; before it the prompt encoding was wrong and the old ✅ covered only the separate components. Open: nobody has listened to the fixed output yet. ([details](#stable-audio-open-small)) |
| **Stable Audio Open 1.0** (`stable-audio-open-1.0`, text-to-music and effects, up to 47.5 s) | ✅ | Every stage matches stable-audio-tools on the released weights on CPU, CUDA and Vulkan; CLI and `/v1/native/music` give the same file; the clips passed a listening check (2026-12-10). ([details](#stable-audio-open-10)) |
| **ControlFoley** (`controlfoley`, text-to-audio) | 🧪 | Generator network, CLIP text/image encoder + tokenizer and VAE + BigVGAN v2 decoder each match the official python on tiny random checkpoints (`tools/controlfoley/`) and on real weights (decoder 7e-5 waveform diff, CLIP 6e-7, network velocity 8.8e-5 on a truncated real network). Full-depth CPU run 2026-10-06 (bf16 matrices, 4 s, 10 steps, 9 min): finite, non-silent, broadband output; no semantic oracle for the audio and no python comparison of the full 54-block network (needs 11 GB fp32). Video (Synchformer, CAV-MAE-ST) and reference-audio (CLAP, MusicGen-Style timbre) encoders match python on real weights (alpha.265) and are wired into `MusicRequest` (`Video`, `MaskAwayClip`, `NegativePrompt`, `ReferenceAudio`; alpha.267/268) and the AudioLab provider; their weights load on first use from the original checkpoints. **Live Swarm runs 2026-10-07 (AudioLab `controlfoley_sfx`, 4090, 10 steps, 4 s):** the official `tc_v2a` example (video + "thunder strike") and the official `ac_v2a` example (video + reference clip, no prompt) each returned 44.1 kHz mono audio (rms 0.11 and 0.06, peaks 0.9); not judged semantically, and no python comparison of the full pipeline output. Weights are CC-BY-NC-4.0. The earlier text-only live run (2026-10-06, alpha.264, "rain falling on a tin roof", 4 s, 10 steps) returned audio with rms 0.06; also not judged semantically. |
| **DiffRhythm / AudioLDM 2 / ACE-Step XL** | ❌/🔧 | Music roadmap; see the [Remaining work](#remaining-work) section for the per-model build state and ROI order. |
| **PocketTTS** (continuous-latent) | ✅ | **Swarm-deployed + parity-verified 2026-07-16.** Production voiced path built on the verified cores: `PocketTtsStreamingTransformer.ForwardPrimed` (voice-KV prefix + RoPE offset), `PocketTtsFlowLm.GenerateVoiced` (LUT conditioner + out_eos stop + noise std=√temp), `PocketTtsVoice` (KV-state loader), rewritten `PocketTtsPipeline` (SentencePiece + emb_std/mean denorm). ([details](#pockettts)) |
| **IndexTTS-1.5** (zero-shot clone) | Catalog: structural (SUPPORTED_MODELS.md). Evidence: ✅ | Real-weight verified and swarm-deployed against `IndexTeam/IndexTTS-1.5`: Conformer-Perceiver speech conditioning → biased HF GPT-2 T2S decoder (two-pass: AR code sampling, then latent re-extraction) → custom 24 kHz BigVGAN-v2 with an embedded ECAPA-TDNN d-vector, conditioned on the GPT's own hidden states rather than a decoded mel — the shipped `dvae.pth` is training-only and unused at inference. Fixed post-launch: an I64-dtype load crash on the real checkpoint's GPT-2 position-id/mask buffers, and missing top-p (nucleus) sampling + a 20ms tail fade-out. No emotion/duration control (see IndexTTS-2.5 below). The Hartsy 1.5 pack runs when its tokenizer and converted vocoder are in `tts/IndexTeam--IndexTTS-1.5` under the audio cache; its main checkpoint may be elsewhere under that cache and declares its own stand-in path. A CUDA CLI run produced a 3.5-second waveform from the unmodified pack with downloads disabled; the run used the fallback text normalizer and was not assessed by ear. |
| **IndexTTS-2.5** (emotion-controllable zero-shot clone) | Catalog: structural (SUPPORTED_MODELS.md). Evidence: ✅ | **Swarm-deployed + real-weight verified 2026-10-06.** CAM++ speaker conditioning → biased GPT-2 T2S decoder (same two-pass shape as 1.5, extended with the emotion-Conformer+Perceiver conditioning slot and an inert zero-valued duration stub the real checkpoint never actually uses) → semantic-codec `vq2emb` + explicit-target-length regulation → a 13-layer U-ViT flow-matching DiT (AdaLN, RoPE attention, SwiGLU FFN, WaveNet final stage) solving 25-step CFG-guided flow matching → the stock 22.05 kHz BigVGAN-v2 (no embedded speaker encoder, unlike 1.5's). Verified twice: a local real-weight pipeline test against all 4 HuggingFace repos (`IndexTeam/IndexTTS-2.5`, `facebook/w2v-bert-2.0`, `funasr/campplus`, `nvidia/bigvgan_v2_22khz_80band_256x`), and a real generation on swarm.hartsy.ai through the `indextts2_tts` AudioLab provider — piped back through Whisper, which transcribed "Hello! This is a real test of indexed. 2.5 voice cloning." against the input "Hello, this is a real test of IndexTTS two point five voice cloning." (the "indexed"/"2.5" rendering is Whisper's own phonetic guess at a non-dictionary model name plus its number formatting, not a TTS defect — same pattern as 1.5's own Whisper round-trip above). Zero-shot cloning is wired end to end on the Engine/CLI/AudioLab path; the emotion-reference, explicit-vector and free-text modes are exposed on the Engine/CLI/HTTP path (see the IndexTTS-2.0 row for how they were verified; AudioLab's UI doesn't surface them yet). |
| **IndexTTS-2.0** (emotion-controllable zero-shot clone, `indextts2:2.0`) | Catalog: structural (SUPPORTED_MODELS.md). Evidence: ✅ | **Real-weight verified 2026-10-06** against `IndexTeam/IndexTTS-2`, `amphion/MaskGCT`, `facebook/w2v-bert-2.0`, `funasr/campplus`, `nvidia/bigvgan_v2_22khz_80band_256x`. Same GPT/S2Mel/BigVGAN stack as 2.5, three differences: (1) the GPT's speaker conditioning is the `conformer_perceiver` path — 1.5's Conformer+Perceiver over the w2v-bert feature, giving 32 latents plus two real `speed_emb` slots, no language embedding; (2) text goes through SentencePiece `bpe.model` (12k vocab) instead of tiktoken; (3) the semantic handoff to S2Mel is `vq2emb(codes) + gpt_layer(second GPT pass)` with MaskGCT's RepCodec (no resample, `target = codes × 1.72`), where 2.5 decodes its own bundled EnhancedCodec with no second pass. Verified by a CPU real-weight pipeline test that generated neutral, emotion-vector, emotion-reference and free-text-emotion speech from one reference voice; the neutral clip transcribed through Whisper-base as exactly the input text ("Hello there, this is a test."). `IndexTts2Version` selects the branch. **Accuracy pass (alpha.257):** every stage is now numerically compared with the PyTorch reference (feature scaling, conformer positions, decode positions, 2.0 prompt condition, resampling, segmentation and text normalization); greedy decoding reproduces the reference's codes exactly; per-segment streaming and a reference-conditioning cache are available. |

## Signal encoders (EEG)

| Model | Status | Notes |
|---|---|---|
| **Universal Brain base** (Meta FAIR, `hartsy signal`) | 🔬 EEG only | Research encoder, not a medical device; CC-BY-NC-4.0, non-commercial. Recording in, one 768-wide token per channel and half second out. Filters match MNE; every encoder stage and all 8 windows of one real 61 s recording match the upstream preprocessing and modules at F32 on the CPU; on CUDA (3060) the recording's tokens match the CPU's to 7.2e-4 relative RMS with TF32, 1.6e-6 per stage with exact GEMM, 1.3 GB of device memory ([evidence](PARITY_VERIFICATION.md#signal-encoders-eeg), [architecture and scope](../Research/UNIVERSAL_BRAIN_ARCHITECTURE.md)). MEG, iEEG, fMRI and fNIRS are refused by name. |

## Notes

- Build audio with `-m:1`; the Audio test suite crashes under xunit parallel, run it sequentially
  (`-- xUnit.ParallelizeTestCollections=false`) and reuse a model cache via `paths.modelCacheRoot`.

## Remaining work

Distilled from the retired PHASE_5_AUDIO / MUSIC_MODELS_COMPLETION_PLAN / MUSIC_PARAM_AUDIT /
AUDIO_TTS_BRINGUP_PLAN plans. Items now ✅ above (Bark, CSM, Orpheus, Kyutai TTS, StyleTTS2 clone, Demucs,
Spark-TTS, Zonos, PocketTTS, CosyVoice 2, Chatterbox clone) are omitted.
See [ROADMAP.md](ROADMAP.md) for cross-cutting infra (multi-GPU, kernel perf, quant, serving).

### Build / validation status
- [ ] Validate missing audio backend operations per target model; compiled audio kernels already ship.
- [ ] Codec STOI validation (pending checkpoints).
- [x] Vulkan audio window on alpha.421 (2026-11-11, RTX 4090): WER 0 on 8 of 11 providers (Qwen3-TTS, CosyVoice 2, FishSpeech, F5-TTS, VibeVoice, Orpheus, MeloTTS, Spark-TTS). Kokoro and StyleTTS 2 stopped on depthwise `ConvTranspose1d`; the op fix is in the alpha.424 PR. The branch build passes both on the same date (one run each): Kokoro RTF 2.77, StyleTTS 2 RTF 2.48, WER 0 on all 10 providers it ran. Drama 3 needs CUDA. CUDA on the same engine: WER 0 on all 11 rows.

### Not-started ASR / TTS models
- [ ] NVIDIA NeMo family: Parakeet CTC / RNN-T / TDT, Canary, FastConformer.
- [ ] SenseVoice, FireRedASR.
- [ ] XTTS-v2, ChatTTS, Higgs Audio v2, CosyVoice 1.

### Checkpoint-gated scaffolds (backbone verified, need real weights)
- [ ] Kyutai STT (no depformer).
- [x] Fish-Speech firefly-gan-vq codec decode (parity in `PARITY_VERIFICATION.md:121`). The encoder, which cloning needs, is still open.
- [ ] Resemble Enhance numerical parity and practical runtime; real-weight loading/e2e is verified above.
- [ ] GPT-SoVITS enc_p (zero-shot clone encoder).
- [ ] StyleTTS2 random-mode (no-reference) diffusion sampler + whisper-drop quality follow-ups.

### AuK follow-ups
- [ ] Find the CUDA op behind the ~1e-3 Flash text-only velocity residual at t = 0 and 0.076 (1e-5 on CPU; survives
  every precision knob in `AukRealWeightParityTests` strict mode).
- [ ] Verify the reference resample path: parity fed both runtimes the same 16 kHz and 24 kHz arrays, so the engine's
  24→16 kHz `Resampler` (production gets 24 kHz from Swarm) against upstream's librosa/torchaudio loads is unchecked.
- [ ] Run `AukRealWeightParityTests` on Vulkan (`HARTSY_AUK_BACKEND=vulkan`) and the clone case on the CPU backend.

### Streaming
- [ ] Extend streaming beyond the implemented paths (including CosyVoice); validate latency/quality per provider.

| Model | Streaming | Notes |
|---|---|---|
| **Piper** | ✅ sentence-chunked | Refactored onto the shared `SentenceChunkedSynthesis.StreamBySentence` (`Task.Run` as the scheduler seam); the descriptor's private loop is gone. Gate: streamed concatenation byte-identical to the per-sentence reference loop on `en_US-ryan-medium`, seed 1234, CPU (`SentenceStreamingTtsDigestTests`). |
| **Kokoro** | ✅ sentence-chunked (new) | `TtsCatalog.Kokoro` is a `StreamingTtsRunner`: voice pack resolved once per job, `EnglishG2P` per sentence, sentences over 300 chars clause-split (PLBERT's 512 positions count phonemes, so the text bound is a proxy; `KokoroPipeline` also chunks any phoneme string over 510). Whole-text `Synthesize` unchanged and digest-identical to a direct `KokoroPipeline` call; two-sentence stream Whisper-base verified 10/10 content-word recall on CPU. Through `SpeechService.SynthesizeStreamAsync` the runtime holds `_genLock` for the whole stream (the old text-split loop released it between chunks), so a wake transcription on the same engine queues behind a Kokoro stream. A caller that interleaves STT with Kokoro synthesizes one sentence per call through an `ISynthesizerLease` instead, taking the device gate per sentence rather than for the whole stream. |
| **Voice session: Kokoro replies** | ✅ sentence-chunked from LLM deltas | `HartsyInference.Voice` streams the model's reply through `SentenceChunkedSynthesis.StreamFromDeltas` with the model set's GPU thread as the scheduler seam (two sentences in flight): one `ISynthesizerLease` call per sentence under a per-job device gate, resampled to the outbound rate in 20 ms frames. RTX 3060: a 15-word sentence takes 195 ms median on the session's GPU thread (198 ms the first time). A turn's first sentence (18 words, never synthesized before) takes 241 ms, within the 250 ms budget. Both use the length-bucketed conv plans (alpha.232) after the bucket warm-up. Reply Whisper-verify: 8/9 content words. |
| **Voice session: Whisper turns** | ✅ per endpointed utterance | Silero-closed segments (700 ms of silence, 15 s cut) go to an `ITranscriberLease` in English. CPU, Whisper tiny through the whole session: JFK content-word recall 100 %, 91 % after the gateway's 16k → 8k → 16k path. RTX 3060, Whisper small.en in the session: 89-156 ms per utterance, JFK 11/11. |
| **Voice session: RNNoise + Silero front-end** | ✅ gate met at int8 | Silero alone 0.57 ms per 20 ms frame on the audio thread. `Denoise` now defaults **true** and loads RNNoise at `RnnoisePrecision.Int8` (the voice front end only — the wake stack's own loader stays Float); a missing int8 table fails the load loudly, never a passthrough. Redefined gate, quiet spinning 20 ms cadence: p50 1.07-1.08 ms, p99 1.20-1.59 ms (gate p50 ≤ 3, p99 ≤ 5 ms, **met**); 4 streaming threads p99 3.56-4.25 ms, none late. RNNoise adds 640 samples (40 ms) of algorithmic delay ahead of both endpointing and barge-in detection. |

### Music runs: progress, streaming, WAV format

Every music family reports its stages as `StepPreview` ticks (stage name, stage i/n, step/total, overall fraction). `POST /v1/native/music/stream` sends them as SSE `progress` events and ends with a `complete` event shaped like the `/v1/native/music` reply; a bad request gets an ordinary 400/501 before the stream starts. `/music`, `/stream`, `/score` and `/budget` use the long-running queue. A short speech job still waits for a running song, because `AudioRuntime` runs one audio job at a time. The CLI prints a live stage line, writes the ABC score next to the WAV as `<name>.abc`, and takes `--wav-format pcm16|pcm24|float32` (the request field is `wavFormat`; the default is 16-bit PCM).

### ACE Music V1 Flash

A description and optional lyrics to a song of up to ten minutes, 48 kHz stereo. Not a version of ACE-Step: the weights, the code and the licence
are others. `hartsy music "<lyrics or [Instrumental]>" -m acemusicflash -g "<description>"`.

**Stages.** A Qwen3.5-2B language model that runs layers 8 to 15 twice writes a plan (caption, tempo, key, length) and then 25 music tokens for each
second. A 24-layer Qwen3.5 flow stage, conditioned by two small text encoders, turns them into latents in 16 midpoint steps without guidance. A
spectral decoder makes the samples, which are levelled to -16 LUFS with upstream's soft clip. The stages take turns on the card.

**Licence.** ACE Music v1 Flash Community License. Commercial use is free up to USD 500,000 of yearly revenue; above it you must notify the licensor
within 30 days. A service whose main purpose is making music from users' prompts needs a separate written licence at any revenue. Every product that
uses the model must show "ACE Music" with a link to [acemusic.ai](https://acemusic.ai), and its output must not train other models. *ACE Music v1
Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*

**Options**

| Option | Default | What it does |
|---|---|---|
| `--whole-song` | off | Renders the latents in one piece. Default: windows of 31 s that share 10 s, as the official app does. The flow stage alone took 8.2 to 9.6 s in one piece and 13 to 20 s in windows for a 59 s song, and 34 and 99 s for a 208 s song, where one piece used 2.5 GiB next to the weights and windows 0.4 GiB. The static was often a little lower with windows, but not for every seed |
| `--cot full` | off | The model writes a score in ABC notation before the music. It cost 4 to 34 s more for a 60 s song and is not a quality switch. Off in both official clients (`src/crates/acemusic/src/client/songs.rs:80`, `src/web/index.html:118`), although `options.py:83` has it on |
| `--bpm`, `--key`, `--time-signature`, `--language`, `-d` | the model's own plan | Fixes that field of the plan |

**Static.** Songs can hold a faint pattern at 25 Hz, the decoder's frame rate, and some hiss. It comes with the released model: the official app's
tokens through this engine give the official app's levels to 0.2 dB, and upstream calls the hiss the model's current quality level (their issue 7). How
loud it is differs from song to song, so another seed can help.

**Not supported yet:** covers, a given or edited ABC score, LoRAs, streaming playback, the drafter that speeds up the language model. Each is refused
by name or has no option. Vulkan gives correct values on the tiny models but has no attention kernel for heads of 256, so it is not usable for songs.

**Parity** is in [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md). No upstream reference exists at ten minutes; there only the level and the memory
were checked.

**Performance** (RTX 3060 12 GB, INT8 file, CLI, seed 4242, 2026-12-16, engine `cc902d6b5`, whose code is `main` at `03e3dbdeb`; loading is not
counted; one run each, in this order):

| Song | plan, score and music tokens | text | flow stage | decoder | all stages |
|---|---|---|---|---|---|
| instrumental, 30 s, first song after a pause | 50.6 s | 15.2 s | 21.7 s | 13.8 s | 101.3 s |
| folk with vocals, 59 s, windows | 40.7 s | 1.4 s | 15.7 s | 16.0 s | 73.8 s |
| the same with `--whole-song` | 43.1 s | 1.1 s | 9.0 s | 14.6 s | 67.8 s |
| the same with `--cot full`, 60 s | 47.2 s | 1.1 s | 15.1 s | 14.5 s | 77.9 s |

Other programs used the PC during all runs. Warm runs of the one-minute song in windows took 62 to 76 s, and the music tokens vary most. The first
song after a pause is slower in every stage (108 to 129 s for the one-minute song), most likely because the 6.9 GB file had to come from the disk.

The card peaked at 4.3 to 4.4 GiB in use, 0.6 GiB of it before the run. The process used 3.2 GiB of working set and 6.3 GiB of private memory; on
Windows the private figure includes the card memory. The official app v0.2.2 made
a 59 s song in 54.7 s in windows and in 57.5 s in one piece on the same card, as a warm server whose stages overlap, with its language model in
INT8 on vLLM and its own music tokens.

### Magenta RealTime 3

Google's live music model (`google/magenta-realtime-3` @ `d432ee58`, CC-BY-4.0: credit "Magenta RealTime by Google"):
text-to-music with live style changes; audio input and audio style prompts are not part of this version.
A style prompt becomes 12 tokens through MusicCoCa (text encoder, mapper at seed 0 as upstream's `embed_style`, quantizer; on the CPU), the
depthformer makes 12 codes per 40 ms frame from the style and the previous frames, and the SpectroStream decoder streams them to 1920 stereo
samples at 48 kHz. A style change applies from the next frame the model makes; the decoder holds one frame back, so it is heard 40 ms
later than that.

- CLI: `hartsy live-music "disco funk" --seconds 60 --then 30:"a jazz piano trio" -o out` writes a WAV. `--then SECONDS:prompt` may repeat;
  `--temperature` (1.0), `--top-k` (30), `--style-guidance` (1.4) and `--seed` (0) set the sampling.
- Engine: `engine.LiveMusic.OpenAsync(spec, request)` returns a stream with `Generate`, `SetStyle`, `SetStyleTokens` and `SetSampling`.
  The model stays loaded between streams and an engine release closes the open ones.
- API: `GET /v1/native/live-music/ws`. The first message opens the stream (`model`, `modelPath`, `request`, `leadFrames` 1 to 50, default 4,
  `format` `pcm16` or `f32`); the server replies `ready`, then sends one binary message per frame, paced to stay at most `leadFrames` ahead
  of playback. The client sends `{"type":"style","prompt":...}` or `{"type":"style","tokens":[...]}`, `{"type":"sampling",...}` and
  `{"type":"close"}`; stats arrive every 5 s and at the end, with the count of frames that came late. One stream is open per server at a
  time; a failure or an engine release mid-stream ends with an error event, the final stats and a close.
- Files: the six files of the repository layout (`checkpoints/mrt3_base.safetensors`, the SpectroStream decoder and the four MusicCoCa files),
  each pinned by sha256 in the catalogue. `--model-path` takes the folder or the checkpoint file.

Measured on an RTX 3060 12 GB (CUDA, F32 checkpoint, 2026-12-17):

| Run | ms per 40 ms frame | Real-time factor | Peak card use | Weights left on the host | Load |
|---|---|---|---|---|---|
| 60 s stream, style change at 30 s | 84.4 | 2.11 | 11.22 of 12.9 GB | 150 MB | 10.9 s warm, 78 s cold |

The 3060 does not reach real time: the stream needs a frame in under 40 ms and takes about twice that. A short run of 50 frames took
134.8 ms per frame (RTF 3.37, 11.15 GB, 184 MB on the host), as the first frames are slower. A 20 s CLI run gave 72.1 ms per frame (RTF 1.80).
Nobody has listened to the output yet; what is known is from numbers only. The 60 s WAV is non-silent throughout (RMS 0.04 to 0.15 per
second), its spectral centroid falls from about 4.7 kHz to about 2.5 kHz after the change to "a jazz piano trio", and 184 samples reach full scale.

Through the engine on CUDA, "disco funk" and "a jazz piano trio" give upstream's golden style tokens. Not run: Vulkan, the 4090, a
listening check. Not in this version: audio input and audio style prompts, prefill from a recording, and a BF16 checkpoint
([ROADMAP](ROADMAP.md#magenta-realtime-3-left-out-of-the-first-version-model_status_audiomd)).

### YuE2

Lyrics + style tags → an editable ABC score → up to fifteen minutes of 48 kHz stereo. A Qwen3-geometry 3B AR LM plans
the score and emits one semantic codec token per 25 Hz frame; a second stack of identical geometry but its own
weights flow-matches 64-channel acoustic latents while attending over the AR's per-layer KV cache; an Oobleck VAE
decodes them. Despite the name it shares **no** architecture with YuE v1.

**Covers from a recording.** `hartsy music --cover <audio> -g <style> "<lyrics>"` (the API field is `cover`) transcribes the
recording into an ABC score with SheetSage2, then renders that score in the style and lyrics you give. The default is the
melody-only score planned in `melody` mode; `--keep-harmony` (`keepHarmony`) keeps the chords and plans in `full` mode.
`--duration` sets the length as for any song. The transcriber needs a GPU and is refused up front on a CPU engine. It is
removed from the card and from memory before the music model loads, also after a failure or a cancel; a music model that is
already resident stays unless memory is short. A transcription cut at the decoder's token limit goes on, and says so in the
result notes (`transcriptionTruncated`, `transcriptionWarning`) next to the score that was rendered (`abc`) and the window
count (`transcriptionWindows`). A cover is refused, naming the field to change, with `--abc` or with `--cot off`.
Before rendering either ABC score, the engine checks for a consistent octave-high prediction. The upstream
decoder at `fc5537d` returned MIDI 60 for the first note of both C3 and C4 synthetic scales with the merged
BF16 weights. For a single non-overlapping instrumental line spanning at least four pitch classes, the engine
samples two 80 ms blocks inside every note. Only if the octave below accounts for at least 75% of each block's
energy and the decoded pitch at most 10% does it lower the line. Short notes (under 240 ms), ambiguous evidence
or other voices keep the original prediction. A clipped tail shorter than the stitcher's 40 ms minimum is
left unchanged and excluded from the check. This does not change the tokens replayed between windows.

`--score-only` with `--cover` writes the transcription and loads no music model. `hartsy transcribe <audio> -m sheetsage2`
writes the whole score as `<name>-0001.abc` and `<name>-0001.melody.abc` (never over an earlier pair) and prints the window
count and whether it was cut; `--json` prints all of it, and the API route `POST /v1/native/transcribe/score` returns it.
**Not yet real-weight verified**: the order of events, the refusals and the release are pinned by CPU tests with fake runners;
no cover has been rendered from a real recording. Time and peak VRAM of the transcription: `TODO-3060`.

**Instrumentals.** `--instrumental` (`instrumental`) makes a song with no singing from the score you give, the cover's
transcription, or one the model plans first on the same runner and seed. The vocal melody moves to the instrumental voice
(chords are kept, except for a cover without `--keep-harmony`), the lyrics become exactly the section tags of that score, and
the style words follow the reference (`Instrumental, <style>, no vocals, no singing, no choir, no spoken words.`). Sung words in
the lyrics are dropped with one warning. A truncated or empty planned score is an error. ACE-Step, ACE Music V1 Flash and
MiniMax Music 3 honour the flag with `[Instrumental]` lyrics; every other family refuses it by name. Planning time and peak
VRAM on the 3060 for a covered and a planned instrumental: `TODO-3060`.

**Quantized checkpoints.** Both published builds load: `yue2_3b_bf16.safetensors` and the `int8_convrot` repack,
which stores 229 Linear weights as int8 with a per-output-row scale in a Hadamard-rotated basis (ConvRot group 256).
On CUDA those stay packed at one byte per parameter and the int8 GEMM reads them directly; on a backend with no int8
path `QuantizedWeightPolicy` widens them at load. Three entries are decoded during conversion because this model
reads them on the host: the embedding table, which is gathered row by row, and `llm2vae` and the timestep MLP, which
run against an F32 activation it builds itself. A fourth, the AR stack's 32,769-row semantic head window, is decoded
in `Yue2ArLm` — it is a GEMM, but that row count is not a multiple of four, which the cuBLASLt int8 path requires, so
a packed window would be dequantized in full once per token. A GGUF build loads through the same
container and `AudioLmQuant` picks a placed `q4_k`/`q8_0` file over the dense one, but nothing publishes a GGUF YuE2
yet and nothing is quantized at load. **Not yet real-weight verified** — the int8 path is pinned by synthetic cases
and by the published header, and still needs a song rendered against the BF16 baseline.

**LoRA is not wired.** No merge runs for YuE2, so a request carrying a LoRA is refused by name before the model loads
(`NotSupportedException`, HTTP 501) instead of rendering the base model's song. The intended mapping when the shared merge lands is the AR stack as the text-encoder
target and the acoustic stack as the transformer target.

**Duration is a context budget.** At 25 tokens a second the 24,576-token context holds about 980 seconds minus
whatever the prompt and score already spent, so the ceiling is 900 s and the *effective* limit is per-request:
`Max Duration` is trimmed to what actually fits and the granted length comes back as `budgetSeconds` in the result
metadata. A song that then runs out of that budget also returns `truncated=true`, rather than silently stopping
mid-phrase. The release's own preset is 9,000 tokens (360 s) and remains the default.

Raising the ceiling does **not** make the model write longer songs — length is decided by the lyrics and the score.
It stops a song that genuinely wants to be longer from being cut off. Verified at 479.9 s of real music from
extended lyrics, which is past the point where the acoustic stage splits into more than one chunk (~465 s at a
typical prefix): energy is continuous across the split and the step at the seam is smaller than 1.09% of the steps
in the track, because each chunk's AR prefill carries its own full context and the latents are one noise draw
sliced per chunk.

Long form is bounded but not free: peak VRAM is **~18.4 GB at 360 s and ~22.0 GB past 480 s** on a 4090, flat in
song length beyond that (the acoustic chunk and the VAE tiling both cap), so these lengths want a 24 GB card. The
semantic AR also slows over a long cache — 106.8 tok/s at 236 s against 70.1 tok/s at 843 s — which is decode
attention latency over the cache, not bandwidth.

**Saving stages and resuming.** `--save-stages` (API: `saveStages`) returns one stage bundle beside the song: a safetensors
file whose arrays are the score ids, the semantic codec tokens and the acoustic latents, and whose metadata holds the
request as it ran, the checkpoint's name, size and header hash, the engine version and a sha256 of every array. No path
or user name goes into it. `--from-stages FILE` (API: `resumeFrom`, base64) continues from the last stage it holds, or
from `--stage semantic|acoustic|decode`, and gives exactly the samples the direct run gave when nothing else changes
(proved on the tiny model for both placements and for a song of several chunks; and on the 3060 with the int8 checkpoint, a 60 s song: the resumes at `semantic`, `acoustic` and `decode` give the direct run's WAV byte for byte, PCM sha256 d2aadf45036e).
What may differ on a resume, by the schema's rules. At `semantic`: the lyrics, the genre, the score (`yue2Abc`), the seed, the
steps, the LoRAs, and the sampling settings (duration, CFG, temperature, top-k, top-p, repetition penalty, penalty window,
minimum tokens); `yue2Cot` cannot change. At `acoustic`: the seed, the steps and the LoRAs. At `decode`: the decoder and the WAV
format. The planner settings (`yue2AbcTemperature` and the rest) are ignored by every resume. A changed setting the stage does
not read is reported once as an ignored input; a changed setting the stage continues from is refused, with the stage that
would take it (lyrics or style at `acoustic`, for example). A skipped stage loads nothing:
a `decode` resume uploads the VAE only. A bundle made with another checkpoint of the family resumes with one warning and a
`resumeWarnings` note. A 900 s song is about 5.8 MB of latents (900 x 25 x 64 x 4 bytes), about 7.8 MB as base64, under
Kestrel's 30 MB default body limit. Caveat for `decode` resumes: Resident and Sequential placements decode with tiles of
1024 and 512 frames. Measured on the 3060 (int8, 60 s): a `decode` resume with `vram.lowVram=1` is NOT bit-identical to the
resident one (sha256 differs; largest sample difference 8.2e-4 of full scale, about 27 steps of 16-bit; SNR 73 dB). The
earlier wording "differ only within float rounding" was not measured and is withdrawn; the difference is small but real.

**Decoder choice.** `--vae legacy` (API: `decoder`) swaps only the Oobleck decoder for `m-a-p/YuE2-Vae-legacy` (revision
`d0585a9c`, `model.safetensors`, 530,512,720 bytes, CC BY-NC 4.0; fetched once into the audio cache, sha256 pinned). The
language model is not loaded again. A file with other tensor names or shapes is refused by its file name before any stage
runs. Measured on the 3060: `legacy` against the standard decode of the same latents differs clearly (SNR 17.8 dB, largest
sample difference 0.49), as a different decoder should. **Not measured here, for the user:** listen to one song with each decoder.

**Performance** (RTX 4090, full song, same lyrics and seed as the baseline, measured 2026-09-12 at alpha.73):

| | ours | `yue2_infer` 0.1.5 (PyTorch) |
|---|---|---|
| wall / audio | 97.1 s → 236.1 s | 92.4 s → 207.6 s |
| RTF (audio ÷ wall) | **2.43×** | 2.25× |

8% ahead on rate, and the warm SwarmUI path matches the engine harness (2.45×). The lead comes from the score
planner and the VAE — **per unit both transformers are still slower than the reference's** (9.20 vs 7.90 ms/token
on the semantic pass). Full breakdown and reproduction steps:
[`benchmarks/scoreboards/AUDIO.md`](../../benchmarks/scoreboards/AUDIO.md#yue2-vs-the-reference-implementation).

Getting there took four measured wins and four measured rejections; the rejections are recorded in the CHANGELOG
because they are the more reusable result. Notably **CUDA-graph decode is a 23% regression here** — the AR is
GPU-bound (CPU issue 3.70 ms/token is fully hidden under a 4.12 ms GPU tail), so removing dispatch cost buys
nothing while the device-position op variants cost more.


### Music — not built
- [ ] Stable Audio Open 2 and Stable Audio 3 (Open 1.0 is ✅; Open Small is 🔬 until its fixed output has been listened to).
- [ ] Stable Audio Open 1.0 in SwarmUI: the AudioLab extension has a provider for Open Small only.
- [ ] DiffRhythm, AudioLDM 2, ACE-Step XL.
- [ ] YuE Stage-2 upsampler.
- [ ] Shared music infra: G2P, MuQ-MuLan, CLAP, GPT-2 continuous decoder.

### Music — P2 params
- [ ] ACE-Step task modes (retake / repaint / edit / audio2audio / LoRA).
- [ ] MusicGen extend_stride / melody / continuation.
- [ ] YuE stage-2 + dual-track.
- [ ] ACE-1.5 cover-mode LM.

### Remaining TTS clone paths
- [ ] Qwen3-TTS ICL mode and Kyutai clone; NeuTTS clone has recorded e2e evidence.

### Perf follow-ups
- [ ] Dia realtime (CUDA-graph decode + CFG batching).
- [ ] AudioGen duration cap 45s → 30s (unroot-caused).
- [ ] ZipVoice GPU-residency pass: 8 times real time on the 4090 with one core busy and the GPU 17% loaded.
- [ ] Per-provider unload endpoint.
- [ ] CosyVoice2 streaming real-time-factor pass — currently ~8× real-time end to end, live-verified
      2026-08-11 (`CosyVoicePipeline.SynthesizeStream`). The flow+vocoder stage alone already tunes to
      ~3.45× (`CosyVoiceFlow.InferenceGrowingWindowed`, chunkSizeTokens=25/windowSizeTokens=150/
      marginFrames=40); the LM's own autoregressive speech-token decode is the dominant remaining cost
      (steady ~7.6-8.2s live per 25-token chunk vs. ~2.8-3.0s for that chunk's flow+vocoder work alone) —
      that's the next lever, not further flow/vocoder tuning. First-chunk latency 25.7s warm / 36s cold.

## Details

Verification evidence, bugs found, and caveats for the rows above. Moved out of the status
tables on 2026-08-06 so the tables stay scannable — no content was dropped.

### CosyVoice 2

**Two streaming designs measured and REJECTED before `CosyVoiceFlow.InferenceGrowingWindowed` was adopted (2026-08-11, real weights, real generation).** Both were removed from the source in the 2026-08-22 dead-code pass; their measurements are recorded here so neither gets re-attempted blind.

**(1) Self-conditioned chunking** (`InferenceChunk` — roll the model's own previous chunk mel forward as the next call's `cond` prompt): NOT VIABLE. Causes a real, progressive mel-domain **mean-level drift**. Chunk 0's returned-mel mean/std (-3.68/1.48) sits close to the matching monolithic range (-3.90/1.55 — chunk 0's lookback is the real reference clip, no self-conditioning yet); by chunk 8 the mean has drifted to **-3.23 vs the monolithic -4.23** (std stays close, 2.06 vs 1.98 — a LEVEL shift, not spectral corruption). Because mel is log-scale that ~1.0-nat drift compounds roughly exponentially in audio: per-second RMS ratio (chunked ÷ monolithic) grew **1.34× → 2.72× → 2.90× → 4.63× → 5.61× → 7.16× → 3.98× → 5.78× → 7.46×** over a 9.36 s utterance (15-token chunks, 3-token lookahead), clipping near ±1.0 well before the end. Making the lookback cumulative (MORE self-generated context, not less) made it **worse** (RMS ratio ~4.5× vs ~2.2×) — which rules out context-length truncation as the cause and confirms the mechanism is **exposure bias** from feeding generated mel back as `cond`, which CosyVoice2's flow decoder was only ever trained to receive as REAL reference-clip mel. Content stays correct throughout (Whisper word-perfect at every drift level) — a level/energy bug, not a corruption bug. A pre-drawn full-utterance noise buffer sliced per chunk (`x0Override`, tried first as the obvious suspect) does **not** fix it: the drift is in `cond`'s conditioning distribution, not the CFM noise seed. Untried design lever if anyone picks this back up: pin `cond`'s prompt region to the REAL reference-clip mel for every chunk and use only token-domain lookback for local continuity — that breaks the feedback loop, at the cost of losing mel-domain continuity with the preceding chunk (whether that trades this drift for a new boundary-discontinuity artifact is untested).

**(2) Unbounded growing recompute** (`InferenceGrowing` — recompute the full target-token history every call against the unchanged real prompt): correct but DISQUALIFYING on cost. `cond` is never self-generated so there is no drift, but it is O(current-length) per call and **O(n²) total**. On a real 26.2 s utterance (656 LM tokens, 15-token chunks) per-call wall clock grew **1.66 s (first chunk) → 18.6 s (last chunk)**, an 11.24× spread; total **360.69 s across 44 calls for 26.2 s of audio = 13.75× real time**. It looked fine on a 9.36 s test utterance and was badly disqualifying at 26.2 s — do not assume a short utterance's timing generalizes. Two properties worth knowing before re-deriving them: its final call is **bit-exact to a monolithic `Inference` call** (it was kept for a while as a harness sanity check), and it was the **decisive discriminator** for the bounded-window design's one known artifact — the "quick brown fox" → "quit brown fox" substitution reproduces byte-for-byte across every bounded config swept (windowSizeTokens ∈ {150, 200, 300} × marginFrames ∈ {40, 60} × chunkSizeTokens ∈ {15, 25}) but the unbounded path transcribes the word **correctly** on the same utterance/seed. That is what proved the artifact needs near-complete bidirectional history rather than margin/chunk-size tuning, and is why it is accepted (~1.25% WER, isolated, non-cascading) rather than chased.

### F5-TTS

Flow-matching DiT verified bit-exact: velocity corr 1.0, full CFM sample loop (generated mel) corr 1.0, Vocos corr 0.9999. 4 bugs fixed (ConvNeXt filler-mask, ×1000 timestep scale, erf/tanh GELU split, cond-anchored CFG + end-only ref-clamp). **Swarm e2e word-correct + perf pass 2026-07-13:** with a real voice ref it transcribes word-perfect (medium.en); **6.4 s** by routing the `F5ConvPosEmbed` grouped Conv1D off the host loop to `backend.Conv1d` (GPU), output bit-parity (RMS-envelope corr 1.0000).

### ZipVoice

Zipformer backbone (`fm_decoder`+`text_encoder`) parity cosine 1.0 (2026-07-19). **Engine-wired 2026-07-20** as `zipvoice`; Swarm `/API/GenerateText2Image` verified: clones the JFK reference voice, produces valid non-silent 24 kHz mono speech.

**2026-10-15 against k2-fsa/ZipVoice 2f7326f** (`generate_sentence`, piper_phonemize 1.5.0, Whisper medium, [results](../../benchmarks/results/2026-10-15_zipvoice_upstream_ab.md)): the espeak voice is `en-us` (the pipeline loaded the British `en` voice), clauses and marks follow piper_phonemize (`EspeakClauseReader`), symbols are code points, numbers and abbreviations go through `EnglishTextNormalizer`, the reference goes through pydub's `remove_silence` (`PydubSilence`: prompt samples, RMS and mel match on the sweep clip), the target length is float32, and long text runs in 25 s chunks with a 0.1 s cross-fade and edge trim. Gate rows 02-05 transcribe word-perfect on every take (upstream the same); row 01 `Yes.` is heard as `Yeah` on 8 of 8 takes (upstream 11 of 12); durations match upstream's within a median 3.5%. Tests: `ZipVoiceFrontendParityTests`, `ZipVoiceAudioParityTests` on a fixture dumped by `tools/parity/zipvoice_frontend_dump.py`.

Limits: the shared espeak port reads about 5% of words in prose differently from piper's espeak build (all-caps acronyms, `km`/`pm`, `ok`, brands, `+`, `°`, `example.com`, `con-` reduction; word agreement with upstream's tokens 93.7% on the cached data, 95.5% on piper's own), Chinese needs jieba and pypinyin and is not ported, and generation is slow: 8 times real time on the 4090 (21.7 s of speech in 180 s, one core busy, GPU 17% loaded) against 0.5 for upstream on a 3060.

### Kyutai TTS

**Fully intelligible e2e in pure C# 2026-07-16** (whisper medium.en: "So hello there, this is a test of the Cuta[=Kyutai] text-to-speech model" — matches the script, no clipping, 62 frames/4.96s vs moshi ref 71/4.4s). **ROOT-CAUSE of the earlier gibberish: the cross-attention voice source was built with only the T real voice rows.** moshi `make_condition_attributes` pads the voice to `max_speakers=5` slots → the 4 empty slots become the learned `speaker_wavs.learnt_padding` vector, and `ConditionFuser.get_cross` then adds a continuous sin pos-emb over all `5·T=625` rows (`cross_attention_pos_emb=True`). Those 500 padding rows are NOT inert — cross-attention attends over all of them — so omitting them shifted every cross-attention output (~1% error in the outlier activation dims) and, compounded over the autoregressive loop, produced non-speech + clipping + wrong length. Fix: load `speaker_wavs.learnt_padding`; `MoshiConditioner.ComputeCross` now emits `[1, 5·T, 2048]`. Also: text token must be **sampled** (temp_text 0.6/top-k 25), not argmax — the new_word/pad choice paces the words (`MoshiTtsGenerator` host-samples text). Cores verified (backbone 1.3e-4, depformer teacher-forced 27/32 argmax + ~0.99 corr = sampling-robust, conditioner ~1e-8, **Mimi decode bit-exact corr 1.0** — DSM moshi-native keys + interleaved RoPE). **Perf: 9.7 s** for the 62-frame gen on a 3060 by making the depformer's per-weight-set QKV/out/gate projections device-resident (they were sliced fresh each Block call, so the weight cache never hit and re-uploaded every op — H2D_MISS_BIG 6469→466 calls, Linear 0.356→0.045 ms/call). moshi (bf16 + CUDA-graph) is 2.3 s on the same 3060; the remaining gap is per-op launch overhead on the 32-codebook cascade (SDPA 2.7 s + Linear 2.5 s) that a per-frame CUDA-graph capture would close. **Swarm-deployed 2026-07-16** via the AudioLab extension (`kyutaitts_tts`, `KyutaiTtsModel` orchestrates `MoshiTtsGenerator` + `Mimi` + `KyutaiSttTokenizer` directly against published engine alpha.49 — no engine change; pre-embedded `kyutai/tts-voices` speaker, default `expresso/ex03-...`): live `/API/GenerateText2Image` → whisper medium.en word-perfect ("Kyutai"→"QTIE" brand mishearing), 5.52 s, peak 0.47.

### MeloTTS

Real-weight e2e in pure C#. **Swarm e2e word-correct 2026-07-13** — earlier "corr 0.9993 noise-0" was stale: the real e2e produced gibberish from a `PytorchPickleLoader` **stride bug** (bert-base-uncased Linear weights, saved as `.t()` views, loaded transposed → garbage BERT features), fixed with a stride-gather (`MakeRowMajor`, no-op for contiguous — helps all `.pth` models). Also added **number normalization** (`normalize_numbers`: years/currency/ordinals/decimals were dropped). `MeloTts` facade + gated parity test.

### Spark-TTS-0.5B

Real-weight e2e bit-exact, fully in-engine (controllable mode): LM logits corr 1.0 (top-1 100%), greedy tokens 32/32 global + 179/179 semantic match Python, BiCodec wav corr 1.0 (factorized VQ, FSQ d-vector, AdaLN PreNet all corr 1.0). `SparkTtsPipeline.LoadFromDirectory`/`LoadAsync` + `SynthesizeControllable(text, gender, pitch, speed)`; `SparkTtsTokenizer` runs NFC + the Qwen2 split regex over `GgufTokenizer`; 33/33 upstream prompts (8 texts, controllable and zero-shot) tokenize identically (`SparkTtsPromptParityTests`). Sampling follows HF `generate` (temperature, then top-k, then top-p over the top-k set). The engine always runs controllable mode; a reference clip is ignored. Zero-shot cloning would need the BiCodec encoder side (wav2vec2 + ECAPA), not built; `BuildZeroShotPrompt` mirrors `process_prompt` for when it is.

### Dia-1.6B

**Swarm e2e word-correct 2026-07-15 (10/10, all 3 turns) — root cause was the WRONG CHECKPOINT.** The full transformer was already bit-exact; the "loops *Hello there* / non-verbal garbage across seeds" symptom was the engine faithfully running the **old** `nari-labs/Dia-1.6B` release. The current **`nari-labs/Dia-1.6B-0626`** (a drop-in: identical 343 keys + shapes, only weight *values* differ — decoder-embed corr 0.297 between the two) produces the **full 3-turn dialogue** and **emits EOS to stop itself at 11.44 s** (985 frames, doesn't run to the cap). Proven by a layer-diff A/B against the nari `dia` package (which itself hardcodes `-0626`): our forward/sampling/EOS/RoPE/masking all matched — the "divergence" was just base-vs-0626 weights, not a bug. Fix = extension repo `Dia-1.6B`→`Dia-1.6B-0626` (ships `pytorch_model.bin` → `PytorchPickleLoader`, no engine change); rebuilt + restarted Swarm → `GenerateText2Image` transcribes 10/10 (medium.en).

**Single short sentences reliably produce non-speech, confirmed as model behaviour not a port bug (2026-10-01).** A one-sentence, 56-char prompt (tagged `[S1]` or not — the port already auto-tags) never fires EOS and runs the full 1720-frame default cap; Whisper transcribes the result as `[Music]`. Ran upstream nari-labs Dia-1.6B-0626 itself on the identical sentence, same seed, same cap (local weights, no download — both the Dia and DAC checkpoints are safetensors under misleading `.bin`/`.pth` names, loaded directly with `safetensors.torch.load_file` since the `dia`/`dac` packages' own torch-pickle-based loaders fail against them under torch 2.6): upstream also never fires EOS, forces the sequence to the cap at step ≈1704 (its own accounting), and Whisper transcribes its output as `[Music]` too. Same inputs, same failure in the reference implementation — nothing in the port's conditioning/CFG/delay-pattern/EOS-rule is implicated. Fix (`fix/dia-short-prompt-cap`): `DiaTtsModel.Session.CapForTextLength` scales `maxTokens` down for short text (12 frames/char, floor 200) so a doomed generation fails in seconds instead of tens of seconds; does not and cannot make Dia produce speech from one short sentence. Dia is a dialogue model — upstream's own convention is `[S1]`/`[S2]`-alternating turns, roughly 5-20s of speech; AudioLab-side guidance to that effect is the complementary fix, tracked separately.

### Bark / Chatterbox / VibeVoice / FishSpeech

Swarm e2e word-correct (2026-07-13/14). **VibeVoice perf pass DONE 2026-07-17: RTF 0.78** — 6.47 s for an 8.27 s clip, faster than real time. Three rounds, **zero new kernels** (all reused `IBackend` ops): (1) **VAE convs** — acoustic/semantic causal convs were CPU `float*` loops (`VibeVoiceOps.CausalConv1d`/`CausalConvTranspose1d`) interleaved with GPU FFN ops (device↔host round-trip per ConvNeXt block); routed `SConv1d`/`SConvTranspose1d` → `backend.Conv1d`/`ConvTranspose1d`, channels-first RMSNorm → `Transpose2D`+`RmsNorm`+`Transpose2D`, layer-scale → groups=C kernel-1 `Conv1d` (`gamma`→`[C,1,1]`), streaming combine/tail → `Concat`/`SliceLastDim` (134→9.08 s; prefill 43.8→0.33 s / 133×, per-frame decode 944→25.5 ms). (2) **Batched CFG** — cond+uncond stacked into one N=2 diffusion-head forward (9.08→7.21 s). (3) **Head host-glue→GPU** — `SliceAlongLastDim`/`AdaLnModulate`/`AdaLnGatedAdd`/`RmsNormNoAffine` (~25 syncs/forward) → `SliceLastDim`/`AddScalar`+`Mul`+`Add`/`RmsNorm`-with-ones (7.21→6.47 s). Behavior-preserving: output corr **0.999585** vs the host path, identical Whisper transcript, 15/15 VibeVoice unit tests pass. Four stages now balanced (diffusion/LM/acoustic/semantic ≈ 31/31/24/11 %); remaining lever is CUDA-graph capture (major rewrite). `benchmarks/results/vibevoice_tts_2026-07-17.md`. Bark/Chatterbox perf still pending.

### StyleTTS2

**Clone e2e word-intelligible 2026-07-15** (in-process; Whisper recovered 5/7 content words from a reference-voice clone). Every custom piece **verified vs the Python `yl4579/StyleTTS2` reference**: StyleEncoder **corr 1.000000** (StarGAN-v2 learned-downsample + spectral-norm σ-fold + odd-width replicate-pad), new **HiFiGAN generator corr 0.999999** (`StyleHifiGanGenerator`: 4-stage 10·5·3·2 upsample + AdaIN/Snake noise-res + MRF + Snake α + conv_post/tanh, reusing `AdaSnakeResLoader`) with an exact **`StyleSineGen`** harmonic source (corr 1.0). The vocoder is `type: hifigan`, NOT Kokoro's iSTFTNet (wired via a gated `KokoroIStftNetDecoder(useHifiGan)`); the bert/text-encoder/prosody reuse Kokoro. **Bug fixed along the way:** the shared `AdaInstanceNorm1d` used a single-pass `E[x²]−E[x]²` variance that went NaN via catastrophic cancellation on the HiFiGAN's ~30 k-sample stages → switched to a stable two-pass double variance (regression-clean for Kokoro). **Swarm extension wired 2026-07-15** — `StyleTts2Model.Descriptor` (provider `styletts2_tts`, already registered in `AudioEngine`) downloads `epochs_2nd_00020.pth`, builds the pipeline via `LoadFromCheckpoint` (in-engine 178-symbol tokenizer + reference-mel front-end), and clones from `req.ReferenceMono24k` through `SynthesizeCloneFromAudio`. **Swarm e2e clone-verified 2026-07-15** — deployed via a local-engine pack (`alpha.48.2-local`, both extension pins), installed through `AudioLabInstallEngine`, generated through `/API/GenerateText2Image` with a real reference clip (jfk.wav): Whisper medium.en heard *"And so my fellow Americans ask Ned what our country can do for you"* (12/13 words; misses are ASR mishears of correctly-pronounced words), `.swarm.json` metadata sidecar present, ~0.8× wall RTF warm. Kokoro regression through the same live engine = word-perfect. **Also fixed a shared engine bug surfaced here:** `EspeakTranslator.MatchRule` indexed out of bounds (crash) when a word's pre-context scanned left past the per-word buffer start (e.g. "Americans") — guarded the boundary read as a space (espeak's clause buffer is space-padded), fixing all espeak TTS (F5/NeuTTS/Piper/StyleTTS2); purely additive (the branch previously always threw). **Quality fixes 2026-07-15 (48.4-local) after a user listen, diagnosed by A/B-ing our intermediates against the real python StyleTTS2 inference:** (1) reference-mel front-end built the filterbank at 24k/12k but `meldataset.to_mel` relies on torchaudio's DEFAULT 16k/8k (no `sample_rate`/`f_max` arg) + centers a win<n_fft window — fixed (`ComputeReferenceMel` 16k/8k + `CenterWindowInFft`), mel corr 0.93→0.9994, fixes tinny/wrong-voice timbre; (2) the "wave"/slur was PHONEMES not synthesis (proved: our phonemes → real model reproduce the garble) — extension used espeak "en" (British) not "en-us", and `PhonemizeToIpa` stripped punctuation → run-on prosody; fixed via `en-us` + new `preservePunctuation` overload (vocab already maps `.`/`,` identically), natural sentence now Whisper word-perfect. NB jfk.wav is a low-fi ~3.4 kHz reference — use a clean 24 kHz clip. Remaining: Random-mode diffusion (no-reference) still a scaffold; minor espeak-port stress quirks.

### Zonos-v0.1

**Voice clone e2e word-perfect through the Swarm gallery 2026-07-17.** Installed as `Audio Models/Zonos/transformer`; `GenerateText2Image` with a real reference clip saved to the output gallery, Whisper medium.en transcribed *"Hello, this is a test of the Zonos Text-to-Speech System."* — verbatim, including the coined word "Zonos". Every component also matches the reference on real weights: ResNet293 speaker encoder (mel corr **1.0**, 128-d embedding corr **1.0** CPU / **0.999999** CUDA vs `SpeakerEmbeddingLDA`; full `EmbedFromWav` path cos **1.000000** vs golden), prefix conditioner cond+uncond corr **1.0**, phoneme tokenizer (189-symbol) exact, backbone prefill logits corr **1.0** + argmax-exact for all 9 codebooks, decode logits bit-exact (maxAbs ~3e-5) for 33 AR steps, greedy matches Python bit-for-bit (301 frames). **THE bug that blocked e2e (fixed 2026-07-17):** `ZonosConditioning.BuildPrefix` returned the prefix **channels-first `[1, D, P]`** while `ZonosPipeline.Generate`/`Prefill` consume channels-**last `[1, P, hidden]`** (read `Shape[1]` as seq-len) — so `ZonosTts` fed the backbone a transposed prefix → garbage → instant EOS (8–18 frames). The generate parity tests passed only because they used golden `[1,P,D]` tensors, and the conditioning test's compare-helper *transposed to mask it*; added a **per-token prefix guard** (`EnginePrefix_PerToken_LocalizesDivergence`) that catches a layout regression (transpose collapses per-token corr to ~0). Also fixed the espeak stress port for `$u+` words ("this"/"that" keep primary stress in espeak-ng 1.51). Earlier fixes: 3 backbone parity bugs via parameterizing the reused `DiaAttention`/`DiaMlp` (**interleaved RoPE**, **`up·silu(gate)` MLP half**, **`1/√head_dim` scale**), delay-revert off-by-one, `Tensor.CastTo` F64→F32 (LDA doubles), single backbone (16 GB→8 GB), `PreloadWeights`, auto-**F32** (`HighPrecisionGemm`; TF32 1e-3/fwd accumulates over the AR loop). **Perf (2026-07-17): GPU-resident decode → ~6× (203→32 ms/frame stochastic on the 4090).** Replaced the host-glue attention block (host RoPE + `DiaHeads` reshapes + `RepeatKv` + host KV append, which broke the CUDA activation-residency cache and re-uploaded the O(n²) growing K/V every step) with a resident path mirroring the LLM `GenericTransformer`: `DiaAttention.SelfForwardFlash` (Q/K/V Linear straight into head-shaped tensors → `ApplyRopeInterleaved` GPU rope → `Permute0213` → `FixedKvCache` in-place `KvCacheAppend` → GQA-native `FlashAttention`, no K/V replication), gated on new `IBackend.FlashDecodeSupported` (CPU/Vulkan keep the host path). Greedy `Generate_Greedy` stays bit-parity. Now GPU-compute-bound on F32 Linear GEMVs (F16 is the next lever but risky — F32 is deliberate, TF32 degenerates over the AR loop). Speaker-encoder host syncs + MLP host-SwiGLU remain minor follow-ups. Extension `zonos_tts` wired (`ZonosModel.cs` + `ZonosTts` facade); golden `zonos_golden.py`; tests `ZonosSpeaker/Conditioning/Generate/Phoneme/E2eTests`.

### ACE-Step v1.5 turbo

DiT/cond-encoder/8-step loop all corr 1.0 (~1e-6) vs torch oracle on the real Comfy-Org turbo weights; Oobleck VAE corr 0.9999999999; e2e finite tonal stereo on CUDA. **Perf 2026-07-12:** DiT rewritten host-orchestrated → GPU-resident (device modulation/gated-residual/RoPE/KV-repeat, no per-op D2H sync); bit-identical to the pre-rewrite path (CPU golden maxAbs 0), **measured 55.3 ms/step = 0.44 s for the 8-step turbo DiT at 10 s audio on a 3060** (real weights, `AceStep15DitGpuBench`). Applies to all 9 variants. Follow-ups: F16 activations (needs a split-half F16 RoPE kernel), CUDA step-graph, XL quant.

**Long songs, 2026-12-16 (RTX 3060, 12 GB):** the decode runs in parts of at most 1,024 latent frames (41 s), so a 600 s song finishes in 71 s at
8,153 MiB peak for the whole card. Before, the decoder asked for one 7,031 MB block, was refused, and the song started again. Stop works
between parts; a refused part continues in smaller ones. Reading a source song for covers and edits still encodes it in one piece.

### YuE

Stage-1 7B LM corr 1.0 (argmax 8/8) + XCodec (SoundStream) decode corr 1.0 → generates 16 kHz vocal audio. **2026-08-05: full pipeline now ACTIVE** — Stage-2 (m-a-p/YuE-s2-1B-general) + per-stem Vocos vocoders added to the weights catalog, vocoder `.pth`→safetensors auto-converts on first load (`EnsureVocoders`), Stage-1 precision is a policy (`numerics.audioLmQuant`, un-quantized bf16 when layer-split across GPUs). Verified perceptually + via Whisper STT (sung lyrics transcribe intelligibly; the old cb0-only 16 kHz draft transcribed as NOTHING — that path was the "garbled" mode and is now only a fallback when s2/vocoders are absent). **2026-08-05: the sharded-YuE Whisper check is now a committed regression test**, not a manual session — `YueLmShardingEngineTests.LmSharding_RealEngine_UnquantizedStage1_PooledAcrossGpus_ProducesAudio` generates real `[verse]/[chorus]` lyrics through the bf16 layer-split path and asserts >=50% Whisper content-word recall (real run: heard "Golden morning breaks across the ocean" for an 8.0s/400-frame clip, 2/4 target words hit — the clip length only reached the verse, not the chorus, so recall is duration-bound, not a quality ceiling). Stage-2/vocoder numerical parity vs the Python reference NOT yet run — STT + listening evidence only.

### HeartMuLa

LM corr 0.9996–0.9999 + HeartCodec rewritten: flow-match estimator corr 1.0 + ScalarModel corr 1.0 → generates 48 kHz audio (CPU + CUDA). **Perf (RTX 3060, 3b-base):** ~91 ms/frame ≈ 11 fr/s bf16 (~0.9× realtime, memory-bandwidth-bound). CUDA-graph decode of the backbone + depth steps (`numerics.csmGraph`, default on) is bit-identical + ~5% (launch overhead is only ~8/91 ms). Disk-cached weight quant (a `-q8` model id, not the `numerics.audioLmQuant` knob) is **1.41× faster** (64.8 ms/frame ≈ 15.4 fr/s, past real-time) + ~1/2 VRAM — the fix was pinning the quant weights GPU-resident (`PreloadWeights`, quantized-only); the Q8 fused GEMV is faster than bf16 when resident.

### Stable Audio Open Small

**Prompt fix, 2026-12-10.** The engine encoded the 64-token window without a mask and passed the encoded padding to the DiT; the
official conditioner masks the padding in T5 and zeroes those rows. On the released weights that put the DiT output 1.18 (relative
L2) away from the official one, and the final latent 1.33; both are below 3e-6 now. Every clip made before the fix is affected. The
earlier parity runs fed each component the reference's own inputs, so they could not see it.

Component level only, each part fed the reference's own inputs (July 2026): DiT/VAE/timing-conditioner cosine 1.0 each. **Engine-wired 2026-07-20** as `stableaudio` (was built+parity-verified but had no `MusicCatalog` entry, and the AudioLab extension's own binding was also missing — both fixed). **GPU-residency perf pass 2026-07-20**: host RoPE/multi-head-reshape/ping-pong-scheduler loops ported to existing `IBackend` ops (`ApplyRopeSingle`/`Permute0213`/`RepeatKvHeads`/chained `Scale`+`Add`) — no new kernels needed, cosine 1.0 held after rewrite. Swarm `/API/GenerateText2Image` verified: 11.89s stereo 44.1kHz in 2.85s gen time.

### Stable Audio Open 1.0

Stability AI's 1.06B text-to-audio DiT: v-prediction EDM with classifier-free guidance over DPM++ 3M SDE, 100 steps and CFG 7 by
default. The file is `stabilityai/stable-audio-open-1.0`'s `model.safetensors` from Comfy-Org's ungated copy (identical
sha256); T5-base is a separate download (`google-t5/t5-base`), because the checkpoint holds no text encoder. Evidence is in
[PARITY_VERIFICATION.md](PARITY_VERIFICATION.md).

- **Listening check, 2026-12-10: passed.** The project owner listened to three clips made at the defaults on an RTX 3060, seed 1, and
  judged that they sound right: a 30 s drum loop (md5 `5f834e2d70e714f8623c945c0cf5cf78`), a 10 s hammer in the rain
  (`052dfda8f63a0d0e6cb252e58dc6f53c`) and a 45 s piano piece (`36fd69fc5915080be82f501c22f26014`). The 100-step run is not
  compared with upstream number by number.
- **Licence.** Stability AI Community License (5 July 2024): research, non-commercial, and commercial use below US$1M annual
  revenue with registration at Stability AI; above that, an enterprise licence. Redistribution keeps the notice and "Powered by
  Stability AI".
- **The prompt's zero rows matter.** The official DiT discards the cross-attention mask, so the rows that pad the prompt to 128
  stay in the softmax as zeros. Leaving them out moves the DiT output by 34 % (relative L2) for an 8-token prompt.
- **The full window is always denoised.** 1024 latent frames (47.55 s) whatever the requested length; the timing tokens and a
  trim set the duration, so a short clip costs as much as a long one.
- **Guidance** is the plain formula the model was released with. stable-audio-tools has since made APG (`apg_scale=1`) its
  default; that is not implemented here.
- **Level.** The decoder often passes full scale. Such a clip is divided by its peak; the model card's script peak-normalizes
  every clip, quiet ones too.
- **Precision.** The blocks run in F16 on CUDA (`numerics.ditF16=false` for F32). CPU and Vulkan run F32.
- **Speed and memory, RTX 3060 12 GB, 2026-12-10**, 30 s clip, 100 steps, 229 to 238 ms a step against 269 to
  270 ms for stable-audio-tools in fp16 (229 to 231 ms in the same GPU hold); decode 1.2 s against 26 s; a warm API request 26 s against 53 s. The card rose by
  6.5 GB against 10.7 GB. Reading the weights from a cold disk is extra (about 40 s once).

### PocketTTS

**Swarm-deployed + parity-verified 2026-07-16.** Production voiced path built on the verified cores: `PocketTtsStreamingTransformer.ForwardPrimed` (voice-KV prefix + RoPE offset), `PocketTtsFlowLm.GenerateVoiced` (LUT conditioner + out_eos stop + noise std=√temp), `PocketTtsVoice` (KV-state loader), rewritten `PocketTtsPipeline` (SentencePiece + emb_std/mean denorm). All transformer layers + hidden + latents **corr 1.000000** vs `pocket_tts` 2.1.0. Voice REQUIRED (default `alba`). Weights = non-gated `kyutai/pocket-tts-without-voice-cloning` `languages/english/` (NOT the generic `tts_*.safetensors`). Whisper `medium.en` word-perfect via `/API/GenerateText2Image`.

### MiniMax Music 3

Lyrics + caption → 44.1 kHz stereo, up to six minutes. Qwen3-8B global LM (one 25 Hz semantic RVQ code per frame)
+ 0.6B depth decoder (seven residual codebooks) → the two models' **hidden states**, not their codes, condition a
2.4B flow-matching DiT whose latents a DAC-style vocoder decodes.

**Verified against diffusers PR #14456** (dump script: `tests/python-reference/dump_minimax_music3_reference.py`):

| Component | Result |
|---|---|
| Prompt assembly + token ids | exact (6 string cases + the README example's 58 ids) |
| Condition encoder | meanAbs < 1e-5 |
| DiT block 0 | meanAbs < 1e-4 |
| Full 36-layer DiT | meanAbs < 1e-3 at t=0 cond, t=0 uncond and t=0.5 |
| Vocoder | maxAbs < 1e-4; left/right provably distinct |
| Window/crop geometry | reproduces the reference's 529408-sample two-window stitch |

**Verified end to end**: a 25 s generation with the model card's Structured Caption was confirmed by listening —
real music with intelligible sung lyrics. That listening check is the gate that matters here; the numbers below
each cover one stage under forced inputs and, on their own, never distinguished music from noise.

**Both stage gates pass.** `MiniMaxMusic3ArParityTests` (teacher-forced, 8 frames) reaches corr 1.00000000 at
meanAbs 6.8e-7, and its frame-0 assertion confirms the skip rule directly. `MiniMaxMusic3FlowParityTests` runs the
whole flow stage from the reference's frame hiddens and forced noise across two windows: per-window latents
corr 0.9999990, stitched audio corr 0.9999963.

**The flow-stage divergence, found and fixed (2026-08-13)**: the stage first measured `corr 0.870` against the
reference *even when fed the reference's own frame hiddens and forced noise*. Bisecting one Euler step against
captured internals (`--stage flowprobe`) cleared the condition encoder (corr 0.99999996) and pinned it to the DiT —
which nonetheless passed on `CpuBackend`. The cause is engine-wide, not model-specific: **`Tensor.Reshape` reads
`DataPointer`, which syncs a device tensor back to the host and hands out a HOST pointer**, so the returned view has
no GPU residency. Applying rotary in place through such a view wrote to host memory while the device copy stayed
un-rotated, and CUDA then ran attention with no rotary at all. Allocating q/k/v directly at the rank-4 shape the
rotary op wants — and dropping the token-major attention entry point, which forced the reshape — cut the DiT's error
36x (meanAbs 4.1e-2 to 1.1e-3) and took the flow stage to stitched-audio corr 0.999996. **The generalizable lesson:
never `Reshape` a tensor that may be device-resident and then mutate it in place.**

**Levels**: the rotary fix is audible in the numbers. Same seed, same prompt, 17.8 s multi-window on the 3060 at
`:q4` — before the fix -19.5 dBFS peak 0.60, after it **-15.8 dBFS peak 1.0**, against the official 32 kHz asset's
-16.6. No level step at either window seam. Clips under ~10 s still measure ~20 dB quieter; that is intro material,
not a decode bug, and it is the third short-clip level scare on this machine. Do not "fix" it with normalization.

**Measured VRAM and timing** (3060, `:q4`, 30 s of audio, 7 windows): completes at ~10 GB peak in 226 s —
autoregressive 110.5 s, flow 105.0 s, vocoder 2.2 s. Two VRAM lessons are baked in here. Undisposed
`Tensor.Reshape` views used to grow the activation cache per denoising step, whose fingerprint is VRAM climbing
with the *number of forwards* rather than with tensor size. And the correctness fix that removed those reshapes had
to drop the token-major attention entry point (it needs rank-2, and reaching it from the rotary op's rank-4 layout
is what forced the reshape), which regressed the 3060 from a working 30 s generation to OOM at 12 s — fixed by
hoisting the fourteen per-block working tensors to one instance-level set reused across all 36 blocks and every
forward. Parity is byte-identical across that change.

Stage timing is emitted at `Info`; the CLI defaults to `Warning`, so use `diagnostics.logLevel=Info` to see it.

**User-selected flow transformer** (`--model-path`, a host's `localPath`): the layout is read from tensor names, not the
file name. Loaded: the official diffusers `transformer` (file, shards, index or folder), the Hartsy repack (the same
tensors merged into one fp32 file, no condition encoder), a Comfy-Org DiT (fp32, fp16, int8 ConvRot), and a GGUF whose
tensors keep the diffusers names (the community Serveurperso and audio-cpp builds are named so). Refused by name: the
condition encoder alone and fused-QKV `blk.N.attn_qkv` GGUFs made for native C++ runtimes. F16 norm and bias vectors are
widened to F32 on load: left F16 they turn a device-resident DiT to NaN, which reads as silent audio. Real-weight runs
(3060, `:q8` language model, 4 s, seed 1): the Hartsy fp32 file, and the engine's own Q8_0 and Q4_K_M GGUF of it, all
non-silent stereo 44.1 kHz; the Q8_0 DiT correlates 0.995 with the fp32 one, Q4_K_M 0.876. Int8 ConvRot and the
community GGUF files themselves are covered by synthetic tests only.

**Performance grind plan: `MINIMAX_MUSIC3_PERF.md`** (phases, hardware protocol, out-of-scope list).

**Versus the reference** (4090, 15.0 s of audio = 375 frames = 3 windows, identical prompt/seed/steps, generation
time only with model load excluded on both sides): this engine's Q8 path takes **36.7 s** (AR 26.0, flow 10.3,
vocoder 0.4) against the diffusers reference's BF16 **49.4 s** (AR 34.9, flow+vocode 14.6) — **1.35× faster**, and
faster in both stages independently. Reproduce the baseline with `mm3-ref/stagebench.py`, which stages AR then frees
it before the flow stage exactly as the engine does; run it unstaged and the reference OOMs a 24 GB card at ~22 GB
resident.

The comparison is Q8 against BF16 because **this engine's own BF16 path does not fit 24 GB** while the reference's
does: `CudaBackend.LinearImpl` runs with `cacheWeightCast: true`, so each BF16 weight also caches a device-side
dtype cast, roughly doubling the 17.2 GB language model. That is a genuine gap, not a measurement artifact — a
like-for-like BF16 comparison is not currently possible on this hardware, and fixing the cast caching would both
close it and make the bare variant usable on a 24 GB card.


### AuK

Instruction-conditioned flow-matching DiT (1.53B, 10 double + 20 single blocks) with a Qwen2.5-Omni-3B thinker encoder (36 hidden states fused by learned softmax weights) and a 24 kHz BigVGAN-flow VAE. Flash is the 4-step distilled variant (fixed t-grid, no CFG). **Real-weight parity (2026-10-06):** on the CPU backend (text-only case) every stage matches the upstream F32 reference to F32 rounding, and the reference-audio stages (audio tower, VAE encode) match on CUDA at 4e-4 / 5e-6; the layer taps, `inv_freq`, chat framing, tokenizer, mel padding and RMSNorm epsilon all check out. CUDA with reduced precision off is within 5e-4 relL2 per stage except a ~1e-3 residual in Flash's first two text-only steps (source op not identified). Default flags keep TF32 and F16 attention; their drift through the thinker (final-layer corr 0.99987) is far inside upstream production's own bf16 thinker (0.975 against F32). Upstream runs the DiT under bf16 autocast; the engine runs it in F32 (TF32 GEMMs). Numbers: [PARITY_VERIFICATION](PARITY_VERIFICATION.md). Qwen2.5-Omni is under the Qwen Research License and is not re-hosted.

**Live Swarm run (2026-10-06, `swarm.hartsy.ai`, AudioLab `auk_tts`, Whisper-medium STT on the output):** both variants load and generate at the requested length (4.5 s and 7 s clips are exactly 24 kHz × seconds). Flash instruct TTS (about 8 s wall clock per 4.5 s clip) transcribed as the target text ("AuK" heard as "OK"). Zero-shot cloning with flash and base transcribed word-exact. Base instruct TTS (about 11 s per 4.5 s clip) with a long upstream-style voice description was clean on 2 of 2 seeds. **Observation:** short descriptions ("A warm middle-aged man speaking slowly and calmly.") leak into the speech on both variants (for example "A warm man, the quick brown fox ..."), and flash leaked "A man," even with a long description on one seed. Small sample; recommend long descriptions. The parity run settles the cause: upstream in F32, on identical inputs and noise, speaks the same leaked words ("A warm man! …" on base, "A warm-hittled man slowly and carly, …" on flash), so the leak is model behavior, not an engine numeric difference.
