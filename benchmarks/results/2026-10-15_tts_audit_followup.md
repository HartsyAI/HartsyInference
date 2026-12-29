# TTS upstream comparison, 2026-10-15

Same Whisper-medium word error rate (WER) oracle as the [Swarm audit](2026-10-15_tts_whisper_audit.md).
Verdicts concern these sentences only. They do not establish numerical or waveform identity.

## Verdicts

| provider | model | engine gate WER | upstream gate WER | verdict |
|---|---|---|---|---|
| Kyutai TTS | 1.6b-en-fr | 0.061 (12 seeds, n=60) | 0.118 (moshi 0.2.13, n=60) | PARITY, engine at or below upstream |
| Qwen3-TTS | 1.7B-CustomVoice | 0.072 (4 seeds, n=20) | 0.095 (qwen-tts 0.1.1, n=20) | PARITY |
| Bark | default | 0.240 (12 seeds, n=60) | 0.228 (transformers 5.19 `BarkModel`, hub `generation_config.json`, n=60) | PARITY (stochastic) |
| ZipVoice | base | rows 02-05 0.000 on every take (after PR #426) | rows 02-05 0.000 (k2-fsa/ZipVoice 2f7326f, 12 seeds) | FIXED (PR #426) |

## Bark

Use the hub generation config. Transformers applies `min_eos_p` before filtering and temperature if enabled.
Suno applies it after, so matching its literal parameters changes the sampler. The hub config used top-k 50 without
`min_eos_p`. The bootstrap 95% interval for the WER difference was −0.105 to +0.131. Both cut the paragraph at
about 14 seconds. Suno source was read but its checkpoints were unavailable.

See [Kyutai, Qwen and method details](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-15_tts_audit_followup.md#L32-L52) and [ZipVoice row results](2026-10-15_zipvoice_upstream_ab.md).
