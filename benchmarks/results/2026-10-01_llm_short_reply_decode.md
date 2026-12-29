# Qwen3-4B short replies on RTX 4090, 2026-10-01

Q4_K_M, seeded prompts, quiet GPU. [Original probes](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_llm_short_reply_decode.md#L19-L85) separated generation startup, sampler and
stream transport. The decode thread and consumer gaps agreed to about 0.1 ms. Sampling dominated short stochastic replies.

Tier 1 reused request-local scratch and switched to primitive sorting. Tier 2 narrowed the top-p candidate sort with a
full-sort fallback. Reply text and token IDs matched in all measured scenarios. [Algorithm and prompt details](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_llm_short_reply_decode.md#L86-L164).

## Stream consumer rate

| run | before (consumer tok/s) | Tier 1 | Tier 2 |
|---|---:|---:|---:|
| 1 | 27.4 | 37.5 | 94.1 |
| 2 | 38.2 | 52.7 | 105.4 |
| 3 | 37.0 | 51.8 | 106.2 |

## Rounding and coverage

Top-p candidate probability sums in index order can differ by ~1e-6 from sorted-order sums.
Fall back to full sorting when the sorted walk exhausts candidates before reaching p.
All 24 sampling and template controls passed. Tools passed 95/95. LLM passed 548/549, missing a GLM fixture.
Before three extra boundary tests, the full CPU lane had 7,399 passes and 60 failures.
[Original regression evidence](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-01_llm_short_reply_decode.md#L177-L232) lists failures and limitations.
