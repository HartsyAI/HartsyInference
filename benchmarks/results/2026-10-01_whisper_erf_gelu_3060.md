# Exact GELU on Whisper, RTX 3060, 2026-10-01

Use the [log-mel run](2026-10-01_whisper_logmel_3060.md) for hardware and baseline arms.
The encoder and decoder used erf in place of tanh GELU.

| Arm | Build | Compared with |
|---|---|---|
| E, F | this branch on `origin/main` `92c322af` (old log-mel): gate, then regression models | baseline arms A, C (`92c322af`) |
| G, H | #211 `e9e3c376` plus this branch's four call sites: gate, then regression models | #211 arms B, D |

## Gate — small.en

| Slice | Variant | baseline median ms (A / A2) | this branch alone median (p95) ms | #211 median ms (B / B2) | #211 + erf GELU median (p95) ms | ≤ 350 ms |
|---:|---|---:|---:|---:|---:|---|
| 2 s | 16k | 125.2 / 124.5 | 122.5 (126.2) | 114.3 / 115.5 | 118.8 (143.3) | met |
| 2 s | narrowband | 97.1 / 114.7 | 119.3 (126.0) | 111.9 / 95.5 | 117.1 (121.5) | met |
| 5 s | 16k | 112.1 / 110.2 | 114.5 (121.1) | 118.6 / 105.5 | 109.6 (119.8) | met |
| 5 s | narrowband | 113.8 / 109.5 | 111.7 (116.4) | 105.1 / 105.3 | 106.0 (112.5) | met |
| 10 s | 16k | 193.5 / 186.3 | 186.6 (194.6) | 177.5 / 173.2 | 189.4 (193.1) | met |
| 10 s | narrowband | 191.7 / 184.5 | 188.9 (194.5) | 176.2 / 173.1 | 177.4 (178.6) | met |

All six cases stayed below 350 ms. GPU token matches against Hugging Face were 19/21 with old log-mel and
21/21 with #211, independent of GELU in this subset. On CPU with #211, erf matched 144/144 versus 140 with tanh.
See [STT evidence](../../docs/Checklists/Parity/Audio.md#stt) and [other checkpoint timings](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_whisper_erf_gelu_3060.md#L30-L42).
