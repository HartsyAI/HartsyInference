# Audio performance

RTF here means audio seconds divided by elapsed seconds. Higher is faster. Some original reports invert this,
so keep raw pairs with converted values. Autoregressive rows use ms/frame, lower is faster.
Compare only the same GPU and deployment path. Warm unless stated. The July 25 Swarm sweep includes model load
and predates some engine changes. Self-comparisons have no external baseline.

Source filenames are [historical labels](README.md). Some reports have since been removed.

## One-shot / streaming TTS + STT + Music + VC + Fx

| Model | Type | GPU | RTF (audio÷wall, higher=faster) | Baseline | Ratio | Date | Path | Source |
|---|---|---|---:|---|---:|---|---|---|
| MiniMax Music 3 (Q8) | Music | 4090 | **0.57×** (26.4s gen for 15.0s audio) | diffusers PR #14456 bf16, same card/prompt/steps: 49.4s | **1.87× faster** | 2026-08-14 | CLI | 36.7s → 31.3s (depth KV cache) → 28.3s (CFG batching, bit-exact) → 26.4s (depth Q8). Stages: AR 16.6s vs 34.9s, flow+vocode 9.8s vs 14.6s. Baseline repeatability ±0.1s |
| Piper (VITS) | TTS | 3060 / 4090 | **8.6× / 8.3×** | self-comparison | — | 2026-07-12 | Swarm | `audio_tts_stt_2026-07-12.md` |
| Kokoro-82M (StyleTTS2) | TTS | 3060 / 4090 | **4.5× / 5.2×** | self-comparison | — | 2026-07-12 | Swarm | `audio_tts_stt_2026-07-12.md` |
| StyleTTS2 (LibriTTS) | TTS (clone) | 4090 | **~1.3×** | self-comparison | — | 2026-07-15 | Swarm | `audio_tts_stt_2026-07-12.md` |
| MeloTTS (en-v3) | TTS | 3060 / 4090 | **1.4× / 1.4×** | self-comparison (still host/GPU-flat; no perf pass yet) | — | 2026-07-12 | Swarm | `audio_tts_stt_2026-07-12.md` |
| F5-TTS (v1 base) | TTS (clone) | 3060 | **~0.4×** | self before→after (174.6s → 6.4s host-conv fix); Python ref RTF 0.729 (wall÷audio, not cross-compared — different harness/GPU) | 34× (self) | 2026-07-13 | Swarm | `audio_tts_stt_2026-07-12.md`, `tests/python-reference/CAMPAIGN_SCORECARD.md` |
| Qwen3-TTS (1.7B) | TTS | 3060 / 4090 | **2.01× / 3.77×** (1.87s/3.76s; 1.14s/4.32s) | official `qwen_tts` (PyTorch): 0.42× (3060) / 0.43× (4090) | **4.8× / 8.8×** faster than official | 2026-07-18 | engine-only | `qwen3_tts_perf_2026-07-18.md` |
| VibeVoice-1.5B | TTS | 3060 | **1.28×** (6.47s/8.27s) | self before→after (RTF 0.061× → 1.28×, 20.8× cumulative) | 20.8× (self) | 2026-07-17 | standalone harness | `vibevoice_tts_2026-07-17.md` |
| CosyVoice 2 (0.5B) | TTS (clone) | 4090 | **0.75×** (7.97s/6.0s) | self before→after (RTF 0.217× → 0.75×, 3.4× cumulative; gallery gen 28.9s→5.1s = 5.7×) | 5.7× (self) | 2026-07-17 | standalone harness | `cosyvoice2_tts_2026-07-17.md` |
| Chatterbox | TTS (clone) | 3060 | **1.45×** short / **1.11×** long (3.51s/5.08s; 12.36s/13.80s) | self-comparison (inherited CosyVoice2 S3Gen fix for free; "no perf pass needed") | — | 2026-07-18 | standalone harness | `chatterbox_tts_2026-07-18.md` |
| Bark (Suno) | TTS | 3060 | **0.44×** (12.23s/5.32s) | self before→after (RTF 0.064× → 0.44×, 6.75× cumulative) | 6.75× (self) | 2026-07-18 | standalone harness | `bark_tts_2026-07-18.md` |
| Kyutai TTS (DSM, tts-1.6b) | TTS | 3060 / 4090 | **1.09× / 1.47×** | `moshi` (Python, bf16+CUDA graph): 2.25× (3060) | **0.48×** of moshi (moshi still ~2.1× faster) | 2026-07-18 | engine-only | `kyutai_tts_perf_2026-07-18.md` (supersedes `kyutai_tts_2026-07-16.md`'s 0.51×) |
| NeuTTS Air | TTS (clone) | 3060 | **0.52×** decode (7.52s/3.92s); encode (one-time/ref) **0.67×** | self-comparison, verification only (no perf pass run) | — | 2026-07-18 | standalone harness | `neutts_tts_2026-07-18.md` |
| Fish-Speech 1.5 | TTS | 3060 | **~0.95×** (near real-time; 3.56s/3.44s, 6.86s/6.55s) | self-comparison, verification only (no perf pass needed) | — | 2026-07-18 | standalone harness | `fishspeech_tts_2026-07-18.md` |
| Spark-TTS-0.5B | TTS | 4090 | **0.167×** (22.3s/~3.7s) | none | — | 2026-07-25 | Swarm (Tier 3, incl. cold-load) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| GPT-SoVITS v2 | TTS (clone) | 4090 | **0.146×** (39.54s/~5.76s) | none | — | 2026-07-24 (Tier 2, stale) | Swarm (legacy `ProcessTTS`) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Orpheus | TTS | 4090 | **0.314×** (11.4s/~3.6s) | no comparable baseline published (the only upstream figure is a self-comparison with no absolute numbers) | — | 2026-07-25 | Swarm (Tier 3, incl. cold-load) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| ZipVoice | TTS | 4090 | **0.055×** (99.1s/~5.4s) | none — known-slow, unoptimized (~11 min/10s clip documented elsewhere) | — | 2026-07-25 | Swarm (Tier 3, incl. cold-load) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Dia 1.6B | TTS | 4090 | **0.142×** (44.3s/6.3s, warm, seed=42) | self before→after (350–800s+ / non-terminating → 44.3s) | large (self, not a clean multiplier — old baseline was inconsistent-seed) | 2026-07-26 | Swarm | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) (07-26 SDPA-batching entry; supersedes the 07-12 RTF 0.036× and the Tier-3 "hang") |
| CSM-1B (Sesame) | TTS | 4090 | **0.024×** (173.72s/~4.2s) | none — first-load-dominated, near 180s timeout | — | 2026-07-24 (Tier 2, stale/not a clean number) | Swarm (legacy) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Moonshine-streaming | STT | 4090 | **13.7×** (0.81s/11.1s) | none | — | 2026-07-25 | Swarm (Tier 3) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Moonshine | STT | 3060 / 4090 | **6.5× / 6.5×** | self-comparison (word-perfect on real speech) | — | 2026-07-12/13 | Swarm | `audio_tts_stt_2026-07-12.md` |
| Whisper (base) | STT | 3060 / 4090 | **~10× / 5.4×** — 3060 number is fresher (07-18) than the 4090 one (07-12); not re-measured together, flagged not directly conflicting but not confirmed either | self-comparison | — | 2026-07-18 (3060) / 2026-07-12 (4090) | Swarm | `stt_profiling_2026-07-18.md`, `audio_tts_stt_2026-07-12.md` |
| Whisper Streaming | STT | 4090 | **10.2×** (1.08s/11.0s) | none | — | 2026-07-25 | Swarm (Tier 3) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Distil-Whisper | STT | 3060 / 4090 | **3.28× / 2.79×** | self-comparison | — | 2026-07-18 | Swarm | `stt_profiling_2026-07-18.md` (supersedes the 2.27×-equivalent same-day number in `stt_gaps_2026-07-18.md`) |
| Kyutai STT (1B) | STT | 3060 / 4090 | **6.6× / 10.1×** | self before→after (1.24×/1.37× → 6.6×/10.1×) | 5.3×/7.4× (self) | 2026-07-18 | engine-only | `kyutai_stt_perf_2026-07-18.md` |
| Stable Audio Open Small | Music | 4090 | **2.18×** (4.58s/10.0s) | none | — | 2026-07-25 | Swarm (Tier 3) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Stable Audio Open 1.0 | Music | 3060 | **1.14×** (26.3s/30.0s, warm HTTP request, 100 steps) | stable-audio-tools `3241adba`, fp16, same GPU hold: 0.57× (53.0s/30.0s) | 2.0× | 2026-12-10 | engine HTTP route, not Swarm | [`MODEL_STATUS_AUDIO.md`](../../docs/Checklists/MODEL_STATUS_AUDIO.md#stable-audio-open-10) |
| MusicGen | Music | 4090 | **0.70×** (28.4s/20.0s, warm, seed=42) | self-comparison (cold 273s dominated by load, not steady-state) | — | 2026-07-26 | Swarm | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| AudioGen | SFX | 4090 | **0.64×** (46.7s/30.0s produced) | self-comparison | — | 2026-07-26 | Swarm | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) — duration-cap bug: 45s requested reproducibly yields only 30.0s |
| ACE-Step turbo | Music | 4090 | **6.45×** (3.1s/20.0s) | none | — | 2026-07-26 | Swarm | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) — vocals confirmed unintelligible (by design, 8-step no-CFG distillation) |
| ACE-Step sft | Music | 4090 | **4.44×** (4.5s/20.0s) | none | — | 2026-07-26 | Swarm | same — vocals confirmed intelligible |
| ACE-Step xl-turbo | Music | 4090 | **1.49×** (13.4s/20.0s) | none | — | 2026-07-26 | Swarm | same |
| ACE-Step xl-sft | Music | 4090 | **1.20×** (16.6s/20.0s) | none | — | 2026-07-26 | Swarm | same |
| ACE-Step xl-base | Music | 4090 | **1.47×** (13.6s/20.0s) | none | — | 2026-07-26 | Swarm | same — was a hard timeout pre-fix (case-sensitive dir bug) |
| YuE | Music | 4090 | **0.108×** (92.38s/~10s) | none | — | 2026-07-25 | Swarm (Tier 3) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) — real sung vocals confirmed (Issue #E fixed) |
| YuE2 | Music | 4090 | **2.43×** (97.1s/236.1s) · Swarm warm **2.45×** (96.5s/236.1s) | `yue2_infer` 0.1.5 (PyTorch), **2.25×** (92.4s/207.6s) — a real external reference, measured same-session on the same GPU with the same lyrics and seed | **1.08×** | 2026-09-12 | Swarm + engine | [`yue2-perf`](#yue2-vs-the-reference-implementation) below |
| ACE Music V1 Flash (INT8) | Music | 3060 | **0.80×** (73.8s/59.3s) | official app v0.2.2, warm server, same length, its own tokens, language model INT8 on vLLM and flow stage BF16: 1.08× (54.7s/59s) | 0.74× | 2026-12-16 | engine CLI, one run, loading not counted (other warm runs: 62 to 76 s); our stages run one after the other, the app overlaps them | [`MODEL_STATUS_AUDIO.md`](../../docs/Checklists/MODEL_STATUS_AUDIO.md#ace-music-v1-flash) |
| HeartMuLa (3b-base) | Music | 4090 | **0.059×** full Swarm e2e (169.98s/~10s, includes load) | see AR-decode table below for the clean steady-state number | — | 2026-07-25 | Swarm (Tier 3, incl. cold-load) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| OpenVoice V2 | VC | 4090 | **2.75×** (3.99s/~11s) | none | — | 2026-07-25 | Swarm (legacy `ProcessAudio`) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Demucs (stem separation) | Fx | 4090 | n/a (225.3s wall, not a duration ratio) | none | — | 2026-07-25 | Swarm (legacy, CPU-forced backend) | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| RVC v2 | VC | — | n/a — no trained voice checkpoint exists on this box (not a bug) | — | — | — | — | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |
| Resemble-Enhance | Fx | — | n/a — blocked, weight file 404s / architecture mismatch (Issue #G, open) | — | — | — | — | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) |

---


## YuE2 vs the reference implementation

One of the few audio rows with a **real external Python baseline** rather than self-comparison: `m-a-p`'s
`yue2_infer` 0.1.5, run on the same 4090, same lyrics, same seed, in the same session (a stale earlier reading of
the reference at 98.3s was 6% slow — always re-measure the baseline alongside the candidate).

Both sides generate a full-length song from the same prompt; the model picks its own ending, so the two runs
produce different durations (236.1s vs 207.6s) and the honest comparison is the rate, not the wall clock.

| stage | ours (alpha.73) | reference | per-unit |
|---|---|---|---|
| total | 97.1 s → 236.1 s audio | 92.4 s → 207.6 s audio | **2.43× vs 2.25× RTF** (+8.2%; equivalently 7.6% less time per second of audio) |
| ABC plan | 19.3 s / 2369 tok | ~28.9 s (not separately reported; residual) | ahead |
| semantic AR | 54.3 s / 5904 tok | 41.0 s / 5192 tok | 9.20 vs 7.90 ms/token — **behind** |
| acoustic NAR | 22.4 s (incl. the chunk's AR prefill) | 16.3 s | **behind** |
| VAE | 1.1 s | 6.2 s (incl. 4.4 s decoder load) | ahead |

So the end-to-end lead is real but comes from the score planner and the VAE; **both transformers are still slower
per unit than the reference's.** Through SwarmUI the warm number matches the engine harness (2.45×); a cold first
request reads 2.29× (103.1s) because it includes the model load.

Reproduce: `BENCH_SECONDS=360 BENCH_COT=full BENCH_LYRICS=<lyrics> dotnet run -c Release` against the engine, and
`python ref_bench.py 360` in a `yue2_infer` venv. Run them serially — concurrent GPU work invalidates both.

**The 97.1 s above was an optimistic reading.** Re-measured on an unmodified alpha.73 tree in a later session the
same request is **98.6 / 99.0 s**, against 98.7 / 98.8 / 98.9 s for alpha.74 — i.e. run-to-run spread within a
session is ±0.2 s but between sessions it is ~2%. Compare candidates only against a baseline measured in the same
session; the cross-session number is not precise enough to attribute a 1-2 s change to code.

### YuE2 long form (alpha.74)

Nothing here has an external baseline — `yue2_infer` exposes no duration knob, only a 9,000-token cap — so these
are our own numbers for the lengths the 360 s ceiling used to forbid. Same 4090, `cot=full`.

| requested | audio | wall | RTF | semantic AR | peak VRAM |
|---|---|---|---|---|---|
| 360 s | 236.1 s | 99.1 s | 2.38× | 106.8 tok/s | 18.4 GB |
| 900 s (extended lyrics) | 479.9 s | 254.2 s | 1.89× | 75.3 tok/s | 21.9 GB |
| 900 s (forced to the budget) | 843.1 s | 419.5 s | 2.01× | 70.1 tok/s | 22.1 GB |

RTF falls with length because the semantic AR's decode attention slows over a longer KV cache — 106.8 → 70.1
tok/s — which is latency over the cache rather than bandwidth (an F16 KV cache moved this 0.8%). The acoustic
stage and the VAE do **not** degrade: both are chunked, so peak VRAM is flat past ~480 s.

Two traps worth keeping:

- **A long song is not a long-`MaxDuration` song.** Forcing the budget with a high `min_tokens` on lyrics that
  only support four minutes yields four minutes of music and then silence to the budget. Use lyrics long enough to
  need the length, or the measurement is of silence.
- **The VAE decode is not `frames × 1920`.** YuE2's hop includes a stride of 5, whose transpose conv emits
  `5L − 1`, and the 64× of upsampling above it makes every decode exactly 64 samples short. Tiling that assumes a
  round multiple overruns the last tile.

## Autoregressive decode

| Model | GPU | Config | ms/frame | Ratio vs baseline | Date | Source |
|---|---|---|---:|---:|---|---|
| HeartMuLa-oss-3B | RTX 3060 | bf16 eager (baseline) | 91.5 | 1.0× | — | `PERFORMANCE.md` (retired) |
| HeartMuLa-oss-3B | RTX 3060 | + CUDA-graph decode (default on) | ~85–90 | ~1.05× | — | `PERFORMANCE.md` (retired) |
| HeartMuLa-oss-3B | RTX 3060 | Q8_0 disk-quant | **64.8** | **1.41×** | — | `PERFORMANCE.md` (retired) |
| HeartMuLa-oss-3B | RTX 4090 | dual-stream B=2 graph decode (round 3, marginal) | **~17.6** (0.220 s/audio-s) | **5.2×** vs Python `heartlib` (1.14 s/audio-s marginal); d=60 e2e 34.1s vs 82.2s = 2.4× | 2026-07-25 | [`AUDIO_THROUGHPUT_BENCHMARK.md`](../../docs/Checklists/ROADMAP.md) round-3 entry (freshest — supersedes both `heartmula_music_e2e_2026-07-11.md` and `PERFORMANCE.md` (retired) own 3060 table on this exact number; different GPU, not a direct conflict) |
| Zonos-v0.1 (transformer) | RTX 4090 | host-glue decode (baseline) | 203 | 1.0× | 2026-07-17 | `zonos_tts_2026-07-17.md`, `PERFORMANCE.md` (retired) |
| Zonos-v0.1 (transformer) | RTX 4090 | GPU-resident decode (`FixedKvCache` + GQA FlashAttention) | **32** | **~6.3×**; still ~2.9× *slower* than real-time (real-time = 11.6 ms/frame) | 2026-07-17 | same |

---

## Comparison limits

- Kyutai TTS measured 1.09–1.47× against moshi 2.25×. There was no Python STT control.
- NeuTTS Air and GPT-SoVITS v2 lacked fresh Swarm timings after registration fixes.
- F5-TTS used different hardware and harnesses. HeartMuLa rows span two GPUs.
- Demucs and source-driven Resemble-Enhance report elapsed time only.
