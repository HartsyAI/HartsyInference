# Swarm TTS intelligibility, 2026-10-15

Local AudioLab providers through `ProcessAudio` or `ProcessTTS` for Piper, then `ProcessSTT` with Whisper medium.
Rows 01–05 used “Yes.”, “Okay, see you.”, eight words, twenty words and a paragraph of about 400 UTF-8 bytes.
Mean WER uses Levenshtein distance over English-normalized tokens, equating ok and okay. Seeds 0–3 unless noted.
Historical verdicts compare transcriptions only.

## Verdicts

| provider | model | engine gate WER (n=20) | upstream | verdict |
|---|---|---|---|---|
| CosyVoice 2 | 2-0.5b | 0.000 | not re-run | pass |
| CSM | 1b | 0.084 | HF transformers port, 0.107 | PARITY |
| Fish Audio S2 Pro | s2-pro | 0.000 | not re-run | pass |
| FishSpeech | fish-speech-1.5 | 0.000 | not re-run | pass |
| GPT-SoVITS v2 | default | 0.001 | not re-run | pass |
| IndexTTS-2 | v2_5 | 0.000 | not re-run | pass |
| IndexTTS-2 | v2_0 | 0.000 | not re-run | pass |
| IndexTTS-1.5 | v1_5 | 0.000 | not re-run | pass |
| Kokoro | default | 0.000 | not re-run | pass |
| MeloTTS | english-v3 | 0.000 | not re-run | pass |
| Piper | default | 0.000 | not re-run | pass |
| PocketTTS | default | 0.000 | not re-run | pass |
| Qwen3-TTS | 1.7B-Base | 0.005 | not re-run | pass |
| Qwen3-TTS | 0.6B-Base | 0.005 | not re-run | pass |
| Qwen3-TTS | 1.7B-VoiceDesign | 0.005 | not re-run | pass |
| Qwen3-TTS | 0.6B-CustomVoice | 0.002 | not re-run | pass |
| Qwen3-TTS | 1.7B-CustomVoice | 0.072 | qwen-tts 0.1.1, 0.095 ([follow-up](2026-10-15_tts_audit_followup.md)) | PARITY |
| Spark-TTS | 0.5B | 0.001 | not re-run | pass |
| StyleTTS2 | libritts | 0.000 | not re-run | pass |
| Zonos | transformer | 0.001 | not re-run | pass |
| AuK | base | 0.000 | not re-run | pass |
| AuK | flash | 0.007 | not re-run | FIXED (PR #419) |
| Breeze TTS 2 | breeze-tts-2 | 0.017 | not re-run | pass |
| Kyutai TTS | 1.6b-en-fr | 0.061 (12 seeds) | moshi 0.2.13, 0.118 ([follow-up](2026-10-15_tts_audit_followup.md)) | PARITY |
| Orpheus | 3b | 0.068 | not re-run | pass |
| F5-TTS | v1-base | 0.017 (after PR #419) | upstream F5, same seeds | FIXED (PR #419, #421) |
| NeuTTS | air | 0.018 on 02-05 (after PR #420) | upstream 0.003 on 02-05 | FIXED (PR #420) |
| VibeVoice | 1.5b | 0.073 (after PR #422) | upstream native 0.117 | FIXED (PR #422) |
| Bark | default | 0.240 (12 seeds) | HF `BarkModel` with the hub generation config, 0.228 ([follow-up](2026-10-15_tts_audit_followup.md)) | PARITY (stochastic) |
| Chatterbox | default | 0.200 (all from `Yes.`) | 6/16 exact on `Yes.` for both | PARITY |
| Dia | 1.6b | 0.753 (01-03 fail, 04-05 0.000) | documented 2026-10-01 upstream A/B | PARITY on in-contract text |
| ZipVoice | base | rows 02-05 0.000 (after PR #426) | k2-fsa/ZipVoice 2f7326f, rows 02-05 0.000 | FIXED (PR #426) |
| VibeVoice-Realtime | 0.5B (engine id) | not generating | n/a | known gap |

[Fixes by provider](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-15_tts_whisper_audit.md#L53-L67) and [method limits](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-15_tts_whisper_audit.md#L74-L92) describe the tested build.
VibeVoice segment resets and longer-text boundaries were outside coverage.
See [upstream comparisons](2026-10-15_tts_audit_followup.md) and
[CosyVoice2 long references](2026-10-15_cosyvoice2_long_reference_test.md).
