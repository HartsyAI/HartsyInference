# Speech, music and signal models

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/Audio.md)

## Consumer checks

Listen to generated audio. Use a capable transcription oracle for speech.
Whisper-medium caught errors missed by base.en. The
[October 2026 audit](../../benchmarks/results/2026-10-15_tts_whisper_audit.md) and
[follow-up](../../benchmarks/results/2026-10-15_tts_audit_followup.md)
cover specific SwarmUI builds.

- CosyVoice and GPT-SoVITS need a reference transcript; CosyVoice historically accepted an empty one and degraded.
- Qwen3-TTS Base uses a reference voice; select CustomVoice/VoiceDesign explicitly for those modes.
  The extension must use unpadded EncodeRaw tokens; padded Encode caused silent/overlong output.
- Dia's word-correct evidence uses Dia-1.6B-0626. CSM uses the bundled 32-codebook Mimi, I32 codec ids,
  all-codebooks-zero EOS, and the speaker/text template; a standalone 8-codebook Mimi is incompatible.
- VibeVoice's July 21 failure did not reproduce on three independent prompts; no cause was established.
- Audio cache paths vary between self-downloading models and registry-backed local families. Resolve through
  Engine; do not recreate download placement in consumers. Dangling cache symlinks require target checks.

## TTS

The rows record historical outputs. Check [stage comparisons](Parity/Audio.md)
for the measured subset.

| Model | Status | Notes |
|---|---|---|
| **GPT-SoVITS v2** | ✅ | HuBERT 1.07e-5, s1 GPT + s2 SoVITS verified, EN end-to-end → 32 kHz on real `lj1995` weights. |
| **Chatterbox** (ResembleAI) | ✅ | Full S3Gen rewrite (== CosyVoice2); enc 2.6e-6 / dec 4.4e-5 / vocoder 1.6e-5; end-to-end on CUDA. |
| **CosyVoice 2** | ✅ | Full zero-shot clone e2e on real weights, Swarm-deployed + whisper word-perfect 2026-07-17. Streaming shipped + Swarm-deployed 2026-08-11 (`CosyVoicePipeline.SynthesizeStream`); one accepted small artifact — an isolated single-word mispronunciation under adversarial content, inherent to the bounded-context-window design, not a fixable tuning knob. A reference over 20 s is refused (the LM is prompted with the whole clip, and the official implementation also drops text or garbles speech past that length); use 5 to 15 s. RTF and next perf lever tracked under Perf follow-ups. |
| **Qwen3-TTS** | ✅ | Bit-exact (RoPE split-half + byte-level tokenizer fixes). 2026-10-15: CustomVoice 1.7B gate WER 0.072 against qwen-tts 0.1.1's 0.095 (4 seeds, Whisper medium). |
| **Piper** (VITS) | ✅ | corr 0.9998 vs onnxruntime; 7 VITS bugs fixed (affect all VITS). **Swarm e2e word-correct 2026-07-13** — fixed the espeak language default (`en` British → the voice's `en-us` American; it was mispronouncing vowels). |
| Kokoro | ✅ | CUDA path ~1e-4. Sentence streaming, including LLM replies. See [audio benchmarks](../../benchmarks/scoreboards/AUDIO.md). |
| **F5-TTS** (v1 Base) | ✅ | Flow-matching DiT verified bit-exact: velocity corr 1.0, full CFM sample loop (generated mel) corr 1.0, Vocos corr 0.9999. 4 bugs fixed (ConvNeXt filler-mask, ×1000 timestep scale, erf/tanh GELU split, cond-anchored CFG + end-only ref-clamp). 2026-10-15: short generations and the reference-text count follow upstream (PR #419); long text is chunked and cross-faded as upstream does (PR #421), paragraph 20.87 s against upstream 20.82 s. |
| **ZipVoice** (k2-fsa) | ✅ | Zipformer backbone (`fm_decoder`+`text_encoder`) parity cosine 1.0 (2026-07-19). 2026-10-15: text front end, reference handling and long-text chunking match upstream; rows 02-05 of the Whisper gate are word-perfect on every take, as upstream's are. |
| **Kyutai TTS** (tts-1.6b-en_fr) | ✅ | **Fully intelligible e2e in pure C# 2026-07-16** (whisper medium.en: "So hello there, this is a test of the Cuta[=Kyutai] text-to-speech model" — matches the script, no clipping, 62 frames/4.96s vs moshi ref 71/4.4s). 2026-10-15: gate WER 0.061 against moshi 0.2.13's 0.118 (12 seeds, Whisper medium). |
| **ResembleEnhance** | ⚠️ mixed | Real-weight enhancement e2e recorded July 24; full mel→mel numerical parity remains pending. |
| **MeloTTS** (English-v3) | ✅ | Real-weight e2e in pure C#. |
| **Spark-TTS-0.5B** | ✅ | Real-weight e2e bit-exact, fully in-engine (controllable mode): LM logits corr 1.0 (top-1 100%), greedy tokens 32/32 global + 179/179 semantic match Python, BiCodec wav corr 1.0 (factorized VQ, FSQ d-vector, AdaLN PreNet all corr 1.0). |
| **FishSpeech 1.5** | ✅ | DualAR LM verified: slow (24-layer) corr 1.0, fast depth-LM (4-layer) corr 0.9999. Firefly-gan-vq codec decode corr 1.000000 (maxAbs 5.0e-6) vs fish-speech v1.5.1 (`Parity/Audio.md:121`). Swarm e2e word-correct 2026-07-13/14. Not verified: voice cloning (the Firefly encoder is not ported). |
| **Dia-1.6B** | ✅ | **Swarm e2e word-correct 2026-07-15 (10/10, all 3 turns) — root cause was the WRONG CHECKPOINT.** The full transformer was already bit-exact; the "loops *Hello there* / non-verbal garbage across seeds" symptom was the engine faithfully running the **old** `nari-labs/Dia-1.6B` release. |
| **Orpheus** | ✅ | **Swarm e2e word-correct 2026-07-14** (Llama-3.2-3B + SNAC-24k). Fix was the prompt frame (missing BOS 128000 + StartOfAi 128261/StartOfSpeech 128257). Perf: 10 s via a fused BF16 lm_head GEMV (lm_head was 90% of decode). |
| **Bark / Chatterbox / VibeVoice / FishSpeech** | ✅ | Swarm e2e word-correct (2026-07-13/14). 2026-10-15: VibeVoice-1.5B fixed to upstream (PR #422), gate mean WER 1.573 to 0.073 against upstream 0.117; Bark and Chatterbox at parity. |
| **StyleTTS2** (LibriTTS, clone) | ✅ | **Clone e2e word-intelligible 2026-07-15** (in-process; Whisper recovered 5/7 content words from a reference-voice clone). Re-checked 2026-09-30 on the 3060 through the production front-end (espeak `en-us` with punctuation, clean 24 kHz reference `sesame/csm-1b` `prompts/read_speech_c.wav`): whisper-medium content-word recall 100 % on a 15- and a 30-word sentence, 75–100 % on a 5-word one. |
| **NeuTTS** | ✅ e2e | Default and clone paths have recorded consumer evidence; wider voices and numerical parity remain separate gates. 2026-10-15: prompt tokens and phonemes match upstream (PR #420); gate sentences 02-05 mean WER 0.231 to 0.018, upstream 0.003. |
| **Zonos-v0.1** (transformer) | ✅ | **Voice clone e2e word-perfect through the Swarm gallery 2026-07-17.** Installed as `Audio Models/Zonos/transformer`; `GenerateText2Image` with a real reference clip saved to the output gallery, Whisper medium.en transcribed *"Hello, this is a test of the Zonos Text-to-Speech System."* — verbatim, including the coined word "Zonos". |
| **CSM** (Sesame) | ✅ | Fixed 2026-07-21 (unsloth/csm-1b key remap + bundled 32-cb Mimi + I32 codes dtype + real all-zero EOS + `[speaker]text` prompt template); Whisper word-perfect on two independent sentences. `hartsy speak -m csm`. |

- Fish Audio S2 Pro and Breeze TTS 2 ran on CPU and in AudioLab alpha.264
  (2026-10-06). Whisper transcribed both test clips word for word.
  Fish Drama 3 has streaming equivalence checks only. Verify real weights,
  GPU kernels, quality and AudioLab. Both families have non-commercial weight terms.
- VibeVoice Realtime 0.5B needs nested `DynamicCache` state deserialization.
  Unconditioned fallback is refused. PocketTTS has a voiced SwarmUI run on 2026-07-16.
- IndexTTS 1.5, 2.0 and 2.5 have real-weight evidence despite structural catalog labels.
  The 1.5 unmodified pack ran with a fallback text normalizer without listening review.
  Version 2.0 uses SentencePiece, Conformer/Perceiver and MaskGCT RepCodec.
  Its CPU pipeline ran neutral, emotion-vector, reference and free-text modes, with
  exact greedy codes against PyTorch. 2.5 uses CAM++ and EnhancedCodec.
  AudioLab clone support does not establish UI coverage of all emotion modes.

### Kyutai TTS

`tts-1.6b-en_fr` produced intelligible speech on 2026-07-16.
Check [backbone and depformer results](Parity/Audio.md) separately from cloning.

### AuK

Tencent base and Flash have [real-weight stage comparisons](Parity/Audio.md) and
SwarmUI clone runs. Short descriptions can leak into speech upstream too.

- [ ] Find the CUDA op behind the ~1e-3 Flash text-only velocity residual at t = 0 and 0.076 (1e-5 on CPU; survives
  every precision knob in `AukRealWeightParityTests` strict mode).
- [ ] Verify the reference resample path: parity fed both runtimes the same 16 kHz and 24 kHz arrays, so the engine's
  24→16 kHz `Resampler` (production gets 24 kHz from Swarm) against upstream's librosa/torchaudio loads is unchecked.
- [ ] Run `AukRealWeightParityTests` on Vulkan (`HARTSY_AUK_BACKEND=vulkan`) and the clone case on the CPU backend.

## Duplex speech

[Haru-4B](../Research/HARU_ARCHITECTURE.md) `8d6e83bc` had a CPU replay with identical
tokens over 16 frames (2026-11-17). Use `hartsy duplex` or `ISpeechService`.
Remote latency, real phone lines and echo control remain open. Use headphones.
The VibeVoice codec’s card forbids impersonation without recorded consent and real-time
voice conversion. Haru-122B A10B Preview `36b30b10` ran three 300-frame conversations
on a 4090 (2026-12-16). Frames took 321–394 ms against a 133 ms budget.
Vulkan lacks the NVFP4 shader and a 3060 cannot hold the dense portion.

## STT

- [Whisper, Moonshine and Kyutai runs](Parity/Audio.md#stt) include short and longer clips.
  Whisper-base CPU word times were checked on 13 isolated words in one window.
  Check GPU, multi-window, non-English and distil fallback heads separately.
  Kyutai 1B ran on CUDA. 2.6B and numerical parity remain open.
- Cohere Transcribe 2 has 2B stage and word timing checks, including a two-chunk clip.
  Read the Japanese/Chinese exceptions. Still test nano timestamps, 2B CPU stages,
  Vulkan, Thai/Lao/Khmer windows, real torchaudio and GPU speed versus upstream.

## Turn detection

**Fish Realtime1-Mini ATD** 🔧 The opt-in `FishAtdScorer` connects the streaming mel frontend, causal audio
encoder, Qwen3.5 trunk and turn decoder. [Component checks](Parity/Audio.md#fish-realtime1-mini-atd)
cover reduced synthetic weights and recorded scores. Checkpoint comparison and microphone tests remain open.

## Speech input for language models

**Fish Realtime1-Mini Thinker** 🔧 `FishThinkerAudioEncoder` turns one 128 by 100 mel block into 13
embeddings of width 2048. [Reduced CPU checks](Parity/Audio.md#fish-realtime1-mini-thinker)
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

## Wake, streaming and speech cleanup

- [Wake tests](Parity/Audio.md#wake--front-end) cover openWakeWord features, heads
  and streaming. Use hours of room audio for `wake-train --negative-audio`.
  One small negative set gave ~1.8% per window, roughly 800 false triggers per hour.
  Speaker identification uses 192-D CAM++ centroids. Calibrate thresholds on real negatives.
- Wyoming (opt-in port 10600) uses a separate `data_length` block. Do not reuse satellite
  framing. Host wake scoring and streaming Wyoming ASR/TTS were outside the endpoint check.
- Silero v6 matched ONNX Runtime within 8.9e-7 over 343 chunks. RNNoise uses Xiph’s
  SHA-pinned `rnnoise10Ga_12`. Check timing and quality separately from wake integration.
  Voice sessions use endpointed Whisper turns and can stream Kokoro replies by sentence.
- Resemble-Enhance produced an intelligible 11 s JFK clip at 44.1 kHz. Numerical parity
  and practical CPU speed remain open. The optional buzz/hiss cleanup was tested on ACE Music.
  Hiss filtering can darken clean treble.

## Codecs, conversion and separation

| Model | Status | Notes |
|---|---|---|
| **OpenVoice** (tone-color VC) | ✅ | Conv2d + GRU + speaker encoder validated. |
| **CAM++ / CamPlus** (speaker) | ✅ | From `funasr/campplus_cn_common.bin`. |
| **S3Tokenizer** | ✅ | From the `s3tokenizer` package. |
| **Vocos / vocoders** | ✅ | Test passes. |
| **GPT-SoVITS HuBERT / CosyVoice sub-encoders** | ✅ | See [component comparisons](Parity/Audio.md). |
| **Mimi** (codec) | 🔬 | DSM moshi-native decode has bit-exact reference evidence; CSM requires its bundled 32-codebook variant. Do not generalize across codec checkpoints. |
| **RVC** (voice conversion) | 🔬 | RMVPE front-end wired as the default F0 estimator (`VcCatalog.ConvertRvc`), corr 1.000000/maxAbs 9.5e-8 vs real `rmvpe.pt` ([details](Parity/Audio.md)). YIN remains selectable via `f0_method`. RVC flow/decoder + index/protect/rms_mix_rate still pending. |
| **DeFormer S and M** (separation) | FP32 reference | [12 stereo stems](../Research/DEFORMER.md) through local FX. Both official checkpoints passed every channel on the numerical fixture. Local files only, CC BY-NC 4.0. Musical quality and long recordings remain untested. |
| **Demucs** (separation) | ✅ e2e | Real htdemucs CPU output: four distinct stems; full numerical parity remains pending. |

- Demucs htdemucs emitted four non-silent stems with pairwise correlation 0.007–0.14.
  That run excludes 6s and the FT ensemble.
- [Kim_Vocal_2](../Research/KIM_VOCAL2_SEPARATOR.md) has CPU, CUDA and Vulkan F32
  comparisons. `--separate-vocals` on LongCat Avatar 1.6 reached 20.06 dB SI-SDR
  from −6.48 dB input (4090, 2026-11-26). This says nothing about lip sync.
  The weight licence is unstated.
- [Inworld Voice Isolator](../Research/VOICE_ISOLATOR_ARCHITECTURE.md) has renderer
  and stream comparisons to golden fixtures on CPU, CUDA and Vulkan.
  `voice-isolator` offline and `voice-isolator-realtime` ran via CUDA CLI on a 3060.
  The offline GPU voice was heard on an earlier build (`85d9df99…`), within three int16
  levels of `cc49623f…`. Realtime GPU output still needs listening review.

## Music and sound

| Model | Status | Notes |
|---|---|---|
| **ACE-Step v1** (music DiT 3.5B) | Code only (no catalog id). Evidence: ✅ | DiT ~1e-8 + DCAE decoder corr 1.0 + vocoder corr 1.0; full e2e on CUDA/3060 (bf16 + `HighPrecisionGemm`) writes finite audio. |
| **ACE-Step v1.5 turbo** (music DiT 2B) | ✅ | DiT/cond-encoder/8-step loop all corr 1.0 (~1e-6) vs torch oracle on the real Comfy-Org turbo weights; Oobleck VAE corr 0.9999999999; e2e finite tonal stereo on CUDA. Songs decode in parts: 600 s finishes on an RTX 3060, 8.2 GB peak. |
| **MusicGen / AudioGen** | ✅ | T5-base corr 1.0 + decoder logits corr 0.999999 + EnCodec-32k decode corr 1.0; e2e on CUDA writes music-like audio. 5 bugs fixed (T5/EnCodec). |
| **YuE** (music, Stage-1) | ✅ | Stage-1 7B LM corr 1.0 (argmax 8/8) + XCodec (SoundStream) decode corr 1.0 → generates 16 kHz vocal audio. |
| **HeartMuLa** (oss-3B) | ✅ | LM corr 0.9996–0.9999 + HeartCodec rewritten: flow-match estimator corr 1.0 + ScalarModel corr 1.0 → generates 48 kHz audio (CPU + CUDA). |

HeartMuLa load-only fixes did not establish stable generation memory or error handling.
ControlFoley (CC BY-NC 4.0) produced audio. Check semantic fit and compare full output
with Python.

### GroovaMusic Producer

Local academic research only under the [upstream licence](https://huggingface.co/inclusionAI/GroovaMusic/blob/51f5abf61b1aacc19c25e210f2d915931224c577/LICENSE.txt).
The engine does not fetch this checkpoint. Preserve the release layout under `Models/audio/music/groovamusic/`
with `groova/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json}` and `msvae/model.safetensors`.
A host may instead pass the full path to `groova/model.safetensors` as `ModelSpec.LocalPath`.

`hartsy music "[Instrumental]" -m groovamusic -g "slow ambient, felt piano"` runs the direct Producer path.
The prompt holds lyrics and the genre field holds style. The default budget is 30 seconds, 40 flow steps per
patch and 1.5 guidance. Output is 48 kHz stereo. The model can stop early. Optional ABC planning is unsupported.
A local RTX 3060 CUDA smoke test with release `51f5abf61b1aacc19c25e210f2d915931224c577`, seed 8675309,
4 flow steps and an instrumental prompt wrote 48,000 stereo PCM16 frames in 64.82 seconds including load.
Channel RMS was 0.0700 and 0.0561 with peak 0.3491 and no clipping. This checks execution and file integrity.
AudioLab also generated 96,000 stereo frames through Swarm's GenerateLive path in a 75-second test.

On an RTX 5090 with weights loaded, 40 steps, guidance 1.5 and matched initial noise, the CUDA decoder
took 1.046 s for 2 s of audio and 4.752 s for 10 s. The previous path took 2.311 s and 11.503 s.
Upstream BF16 PyTorch took 1.771 s and 9.231 s eager, or 1.134 s and 5.533 s compiled.
These are medians of one to five warm runs with profiling disabled. Python computed one extra feedback step.
The CUDA path packs the flow decoder projections in FP16 and replays the solver with CUDA graphs.
Use `--set numerics.ditF16=false` to keep the original precision. That setting reproduced the original
2 s WAV byte for byte. Graph replay also matched the optimized 2 s WAV with graphs disabled.

A separate 180 s budget run including model load took 62.2 s and stopped at 124.8 s of stereo audio.
The original took 141.5 s and stopped at 120.32 s. Neither had a full second of digital silence. The optimized file had
22 full-scale samples versus six originally. Precision changes can alter later patches and stopping time.
The upstream eager BF16 run stopped at 85.44 s with the same 45 prompt tokens, seed 350021, settings
and noise regenerated from the engine RNG before casting. The full-track loudness values were −15.51 LUFS
for Python, −15.70 for the original and −15.72 for FP16. Over the shared 85 s, the original and FP16
runs had long-term spectral cosine similarities of 0.986 and 0.978 to Python. Their one-second RMS
envelope correlations were 0.385 and 0.183. The arrangements diverged. This single example checks
signal integrity and similarity only. Listening quality equivalence remains unverified.

On a Windows RTX 3060 with 12 GB, eight warm requests in one process alternated the two placement
policies in order A A B B B A A B. The previous policy evicted all resident language weights on a
partial flow preload. The revised policy releases idle vocoder weights first and evicts language
projections to cover the remaining shortfall. Median time for 2 s at 40 steps and seed 123 fell from
12.03 s to 8.18 s. All float32 stereo buffers matched the previous optimized output byte for byte.
Separate profiles with graph replay disabled showed prefill falling from 1.58 s to 0.24 s and
residual LM feedback from 2.25 s to 0.98 s. Windows memory pressure still affects repeat times.

The flow graph also captures the conditioning, patch and velocity projections. A Windows RTX 3060
test at 40 steps and guidance 1.5 alternated the previous and expanded graphs twice. Warm 8 s
synthesis averaged 14.57 s and 14.20 s respectively. A separate 180 s song (seed 1433681793)
took 344.62 s and 338.43 s in a single pair of standalone .NET 10 runs, excluding model load.
Each pair had byte-identical stereo float32 output. These comparisons use the same engine host for
both arms. The published Swarm run with the same seed produced different audio.

The packed decoder also uses the shared token-major attention path when batch planning succeeds.
Two alternating RTX 3060 pairs at the same settings and seed 8675309 averaged 9.27 s versus 9.12 s
warm for 5 s of audio with only this layout change. Against the original graph and layout, two
alternating pairs averaged 14.51 s versus 13.97 s warm for 8 s. Stereo float32 matched in every pair.
The same 180 s standalone song took 316.77 s with both changes and matched the original float32
output. That run ended with 50 MiB more resident weights, so the timing includes placement effects.

### ACE Music V1 Flash

`hartsy music "<lyrics or [Instrumental]>" -m acemusicflash -g "<description>"`
creates up to ten minutes of stereo 48 kHz audio. This model is separate from ACE-Step.

**Licence.** ACE Music v1 Flash Community License. Commercial use is free up to USD 500,000 of yearly revenue; above it you must notify the licensor
within 30 days. A service whose main purpose is making music from users' prompts needs a separate written licence at any revenue. Every product that
uses the model must show "ACE Music" with a link to [acemusic.ai](https://acemusic.ai), and its output must not train other models. *ACE Music v1
Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.*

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

### Magenta RealTime 3

`google/magenta-realtime-3` @ `d432ee58`, CC BY 4.0. Credit “Magenta RealTime by Google”.
Each 40 ms frame emits 12 codes. Decoder buffering delays a style change by one frame.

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

RTX 3060, CUDA F32, 2026-12-17. A 60 s stream with a style change halfway took
84.4 ms per 40 ms frame, slower than real time. Golden style tokens matched and
audio energy was nonzero. Listening, Vulkan, BF16 and audio input remain open.

### YuE2

The six `yue2_infer` 0.1.5 checks cover greedy AR logits/tokens, KV prefix, acoustic velocity,
32-step midpoint solve, Oobleck VAE and logits processor. Default budget 9,000 tokens
(360 s), maximum 900 s at 25 Hz. A 479.9 s run crossed an acoustic chunk boundary.
Duration is capped by the budget and depends on lyrics and score.

- `--cover` uses GPU SheetSage2. `--keep-harmony` retains chords.
  `--score-only` skips music loading. Check `transcriptionTruncated` and the ABC
  output. Covers conflict with `--abc` and `--cot off`. The original orchestration
  tests used fake runners. Verify covers with released weights and real recordings.
- `--instrumental` uses a supplied, transcribed or planned score. Lyrics are discarded
  with a warning. Planning fails on an empty or truncated score.
- `--save-stages` writes score IDs, semantic tokens and acoustic latents with hashes.
  `--from-stages FILE` resumes at `semantic`, `acoustic` or `decode`. Changing placement
  changes tile size. Low-VRAM decode versus resident on a 3060 (INT8, 60 s) reached
  73 dB SNR and peak sample difference 8.2e-4. Compare INT8 generation with BF16.
  LoRA requests are refused.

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

### MiniMax Music 3

The 44.1 kHz stereo path conditions on LM hidden states, not just RVQ codes.
Forced noise and reference frame states gave stitched audio correlation 0.9999963
over two windows. The 24 GB comparison used Q8 engine versus BF16 upstream.
See [stage evidence](Parity/Audio.md) and [audio measurements](../../benchmarks/scoreboards/AUDIO.md).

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
[Parity/Audio.md](Parity/Audio.md).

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

## Signal encoders

| Model | Status | Notes |
|---|---|---|
| **Universal Brain base** (Meta FAIR, `hartsy signal`) | 🔬 EEG only | Research encoder, not a medical device; CC-BY-NC-4.0, non-commercial. Recording in, one 768-wide token per channel and half second out. Filters match MNE; every encoder stage and all 8 windows of one real 61 s recording match the upstream preprocessing and modules at F32 on the CPU; on CUDA (3060) the recording's tokens match the CPU's to 7.2e-4 relative RMS with TF32, 1.6e-6 per stage with exact GEMM, 1.3 GB of device memory ([evidence](Parity/Audio.md#signal-encoders-eeg), [architecture and scope](../Research/UNIVERSAL_BRAIN_ARCHITECTURE.md)). MEG, iEEG, fMRI and fNIRS are refused by name. |

## Remaining work

- Verify codec STOI, missing backend operations and the remaining reference paths for
  GPT-SoVITS `enc_p`, Fish-Speech clone encoding, StyleTTS2 random mode, Qwen3-TTS ICL and Kyutai clone.
- Measure Dia, CosyVoice 2 AR streaming and ZipVoice residency. Investigate AudioGen’s
  duration cap. Confirm per-provider unloading.
- Music gaps include YuE stage 2 and dual-track, ACE-Step editing and cover mode,
  MusicGen continuation and melody, Stable Audio Open 1.0 in SwarmUI.
- Candidates include Parakeet, Canary, FastConformer, SenseVoice, FireRedASR, XTTS-v2,
  ChatTTS, Higgs Audio v2, CosyVoice 1, DiffRhythm, AudioLDM 2 and ACE-Step XL.
