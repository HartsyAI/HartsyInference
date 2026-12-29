# Whisper centered log-mel on RTX 3060, 2026-10-01

`92c322af` (A/A2) used uncentered 512-point transforms and 2,997 frames.
`e9e3c376` (B/B2, #211) used centered 400-point STFT and 3,000 frames.
Two warmups and five timed calls per gate case. Linux i7-6900K, driver 595.91.07.
[Run order and host controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_whisper_logmel_3060.md#L11-L21).

## Gate — small.en

| Slice | Variant | baseline median ms (A / A2) | after median ms (B / B2) | after p95 ms (B / B2) | ≤ 350 ms | tokens vs baseline |
|---:|---|---:|---:|---:|---|---|
| 2 s | 16k | 125.2 / 124.5 | 114.3 / 115.5 | 139.7 / 133.9 | met | identical |
| 2 s | narrowband | 97.1 / 114.7 | 111.9 / 95.5 | 125.0 / 107.2 | met | differ at step 2: "And so my fellow Ameri-", the reference's output |
| 5 s | 16k | 112.1 / 110.2 | 118.6 / 105.5 | 130.8 / 111.6 | met | identical |
| 5 s | narrowband | 113.8 / 109.5 | 105.1 / 105.3 | 111.0 / 107.6 | met | identical |
| 10 s | 16k | 193.5 / 186.3 | 177.5 / 173.2 | 181.7 / 182.4 | met | identical |
| 10 s | narrowband | 191.7 / 184.5 | 176.2 / 173.1 | 177.0 / 182.1 | met | identical |

At default TF32 precision the new GPU path matched Hugging Face tokens on 21/21 overlapping
[STT cases](../../docs/Checklists/Parity/Audio.md#stt), versus 19/21 before.
The other correction was distil-large-v3.5 at five seconds. Short rows varied by 10–20 ms between repeats.
See [recall, attribution and regression models](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_whisper_logmel_3060.md#L34-L76).
