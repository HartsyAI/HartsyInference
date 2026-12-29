# Reproducing the RTX 4090 attention audit

Historical production and Kitchen pins for [PR 905](https://github.com/HartsyAI/HartsyInference/pull/905)
and [PR 910](https://github.com/HartsyAI/HartsyInference/pull/910). Read the
[review](reports/pr01-4090-review.md) before interpreting results. This records past experiments and grants no hardware access.

| Build | Immutable production commit | Purpose |
|---|---|---|
| B0 | `a6c465bc8aa9121aadcb9d088ddc72e815ae4288` | Pristine initial baseline |
| P1 | `3ee783e769b102234cfc7be1ed65f94ac9d984d7` | PR 01 observation-only production |
| P2 | `57b143f004050d484dc1b667ae8d5f91fc82ac22` | PR 02 correctness candidate with review fixes |

Use corrected harness `fe12180ee389ab8aeb5720ddf44b041ca9998217` separately against each production root.
Keep tool and production hashes distinct. Never pool harness versions. The C# dense oracle cannot certify specialized
merge, Sol, Sage or decode cells. A mislabeled passing result remains unvalidated.

## Reproduction

Use [the protocol](README.md) for isolation and evidence rules. The original instructions give exact commands for these pins.

- [Preflight, build and serial regression suites](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/gpu-agent-handoff.md#L51-L135)
- [Qwen prompt and route proof](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/gpu-agent-handoff.md#L136-L188) and [Krea assets and quality](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/gpu-agent-handoff.md#L189-L212)
- [Telemetry and operation pairing](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/gpu-agent-handoff.md#L213-L265) and [Kitchen environment](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/gpu-agent-handoff.md#L266-L303)

Return source and artifact hashes, cohort, executed paths, failures, skips, quality and all trials.
Keep CUDA and Vulkan separate. Use the [Qwen-only Bfix decision](reports/pr12-qwen-primary.md) for later comparisons.
