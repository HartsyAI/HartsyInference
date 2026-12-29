# Kokoro first synthesis on RTX 3060, 2026-10-01

At alpha.232, selecting the cuDNN convolution engine once per power-of-two length bucket reduced plan queries.
Previously a new length rebuilt about 39 plans, with heuristic selection consuming roughly 97% of build time.
[Setup and counters](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_kokoro_first_synthesis_3060.md#L14-L70) used 20 distinct 15-word sentences followed by repeats.
G2P was timed and activation release excluded. Baseline p50/p95 was 212.9/255.6 ms back to back
and 245.4/296.1 ms with 2–5 s gaps.

## Validation (build `3f63901b`; the buckets-off control ran on `7f514cb3`, whose per-length path is the same code)

| Arm | New text p50 / p95 ms | Same text again | Conv plans per new sentence | Against main's audio |
|---|---|---|---|---|
| fix, back to back | **180.1 / 220.3** | 176.3 / 202.2 | 33, all from buckets (6.2 ms) | 0/20 identical, floor below |
| fix, reverse order | 179.9 / 200.4 | 178.3 / 205.8 | 33 (6.4 ms) | 20/20 identical to the forward fix run |
| fix, 2-5 s gaps | **195.3 / 227.9** | 203.4 / 213.8 | 33 (6.9 ms) | 0/20 identical, same floor |
| fix with buckets off | 219.0 / 251.7 | 173.6 / 187.6 | 33 (62.3 ms, heuristic) | 20/20 identical to main |

Log-spectral correlation remained ≥0.99995. The fixed output repeated across sentence orders but differed from main.
[Per-sentence measurements and Piper controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_kokoro_first_synthesis_3060.md#L80-L139) and [other vocoder checks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_kokoro_first_synthesis_3060.md#L140-L202)
bound this result to the measured hardware and checkpoints.
