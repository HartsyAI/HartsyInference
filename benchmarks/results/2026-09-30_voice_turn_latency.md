# In-process voice latency, 2026-09-30 and 2026-10-01

[Swarm HTTP and WebSocket timings](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-09-30_voice_turn_latency.md#L26-L99) include transport, different placements and deployment versions.
Only the in-process runs below supplied gate data. [Original hardware and prompts](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-09-30_voice_turn_latency.md#L8-L25).

## Audio on RTX 3060

Use the [alpha.229 rerun](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-09-30_voice_turn_latency.md#L136-L216) after Whisper's token-layout correction and the Kokoro changes.
The first Whisper measurements were invalid and Kokoro overlapped a build.

| Probe | Observation | Gate |
|---|---|---|
| Whisper small.en | Warm medians 93.7–185.9 ms, worst p95 191.5 ms | ≤350 ms |
| Narrowband recall | 100% against 100% at 16 kHz, one clean 11 s clip | ≤10 percentage points lost |
| Kokoro 15 words | Warm median 156.6 ms, p95 170.5 ms, one first synthesis 238.2 ms | ≤250 ms |
| Kokoro recall | 100/90/95% at 5/15/30 words | ≥80% |

## Qwen3-4B Q4_K_M on RTX 4090

[Greedy, thinking off, 64-token cap](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-09-30_voice_turn_latency.md#L272-L291) with tools enabled and graph/speculation off.
At 631 prompt tokens TTFT median was 152.0 ms (p95 160.3), **2 ms above** the 150 ms target.
The owner accepted that result within noise. Median decode reached 151.1 tok/s against 60 required.
These probes do not measure a complete call or establish the RNNoise front-end decision.
