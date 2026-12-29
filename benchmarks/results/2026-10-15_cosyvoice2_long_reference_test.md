# CosyVoice2 voice cloning with long references, 2026-10-15

Engine: live Swarm, `cosyvoice_tts:2-0.5b`, alpha.369 integration build. Oracle: Whisper medium through Swarm `ProcessSTT`, Whisper English normalizer, word-level alignment. Upstream: FunAudioLLM/CosyVoice at 074ca6d, `CosyVoice2.inference_zero_shot`, CPU, the engine's repacked weights loaded through safetensors. Cells show output seconds / word error rate.

Both engines lost words with 30-second prompts. Python cross-lingual mode removed LM prompt text and speech
and produced zero word errors on the four failed information/narration cases. This comparison does not isolate
one causal input. [Original reference length, sample-rate, text and transcript controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-15_cosyvoice2_long_reference_test.md#L5-L67).

### Official Python against the engine, same references, texts and seed 0

| reference | text | engine s / WER / words dropped | official Python s / WER / words dropped |
|---|---|---|---|
| conversational_a | dial | 6.0 / 0.00 / 0 | 5.2 / 0.04 / 1 |
| conversational_a | emot | 5.2 / 0.04 / 0 | 5.6 / 0.00 / 0 |
| conversational_a | info | 3.6 / 0.97 / 26 | 3.9 / 1.00 / 29 |
| conversational_a | narr | 4.0 / 1.00 / 34 | 3.8 / 1.00 / 28 |
| conversational_b | dial | 2.8 / 0.59 / 13 | 2.9 / 0.59 / 13 |
| conversational_b | emot | 3.5 / 0.39 / 10 | 3.8 / 0.39 / 10 |
| conversational_b | info | 4.3 / 1.00 / 29 | 3.5 / 0.97 / 28 |
| conversational_b | narr | 4.2 / 1.00 / 31 | 3.4 / 0.95 / 29 |
| conv_a_20.8s | info | 8.4 / 0.14 / 5 | 7.8 / 0.26 / 8 |
| conv_a_20.8s | narr | 8.2 / 0.00 / 0 | 8.2 / 0.00 / 0 |
| conv_a_24.1s | info | 7.6 / 0.51 / 18 | 7.6 / 0.57 / 16 |
| conv_a_24.1s | narr | 8.7 / 0.00 / 0 | 9.1 / 0.19 / 0 |

### Official Python cross-lingual mode on the failing 30 s clips (no prompt text or prompt speech in the LM)

| reference | text | zero-shot s / WER | cross-lingual s / WER |
|---|---|---|---|
| conversational_a | info | 3.9 / 1.00 | 14.7 / 0.00 |
| conversational_a | narr | 3.8 / 1.00 | 13.8 / 0.00 |
| conversational_b | info | 3.5 / 0.97 | 14.7 / 0.00 |
| conversational_b | narr | 3.4 / 0.95 | 13.8 / 0.00 |
