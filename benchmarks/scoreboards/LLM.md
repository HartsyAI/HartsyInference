# LLM decode throughput

Historical RTX 3060 12 GB comparison, CUDA, warm resident weights, batch 1, greedy, identical GGUF and quantization.
Throughput = `(tokens - 1) / (last - first)`. A HartsyInference / llama.cpp ratio above one favors Hartsy.
Most rows use a same-window `llama-cpp-python` baseline. Raw `llama-bench` ran 8–13% faster for Llama-3.2-1B
and Gemma-3-1B. Swarm HTTP latency, time to first token and pp512 prefill are separate metrics.

## Results — tg128 decode, tokens/sec (higher is better)

| Model | Quant | GPU | Metric | HartsyInference (tok/s) | llama.cpp (tok/s) | Ratio | Date | Source |
|---|---|---|---|---:|---:|---:|---|---|
| qwen2.5-0.5b-instruct | Q4_K_M | RTX 3060 | tg128 | **435.6** | 328.9 | 1.32× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| gemma-3-1b-it | Q4_K_M | RTX 3060 | tg128 | **251.3** | 196.8 | 1.28× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| DeepSeek-R1-Distill-Qwen-1.5B | Q4_K_M | RTX 3060 | tg128 | **224.5** | 183.4 | 1.22× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| stablelm-2-1.6b-chat | Q4_K_M | RTX 3060 | tg128 | **232.27** | 202.26 | 1.15× faster | 2026-07-23 | the historical LLM throughput campaign round 12 |
| gemma-2-2b-it | Q4_K_M | RTX 3060 | tg128 | **141.8** | 123.8 | 1.15× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| Qwen3-4B | Q4_K_M | RTX 3060 | tg128 | **100.7** | 89.0 | 1.13× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| granite-3.0-2b-instruct | Q4_K_M | RTX 3060 | tg128 | **131.54** | 117.36 | 1.12× faster | 2026-07-23 | the historical LLM throughput campaign round 12 |
| Llama-3.2-1B-Instruct | Q8_0 | RTX 3060 | tg128 | **213.7** | 192.0 | 1.11× faster | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| gemma-4-E2B-it | Q4_K_M | RTX 3060 | tg128 | **137.8** | 124.7 | 1.11× faster | 2026-07-24 | [LLM_DECODE_PERF_GRIND.md](../../docs/Checklists/ROADMAP.md) rounds 12-13 (graph bring-up) |
| gemma-3-4b-it | Q4_K_M | RTX 3060 | tg128 | **96.16** | 87.54 | 1.10× faster | 2026-07-23 | the historical LLM throughput campaign round 12 |
| SmolVLM2-2.2B-Instruct | Q4_K_M | RTX 3060 | tg128 | **216.21** | 197.19 | 1.10× faster | 2026-07-23 | the historical LLM throughput campaign round 12 |
| Qwen3.5-0.8B (Gated DeltaNet / SSM) | Q4_K_M | RTX 3060 | tg128 | **254.5** | 232.8 | 1.09× faster | 2026-07-24 | [LLM_DECODE_PERF_GRIND.md](../../docs/Checklists/ROADMAP.md) "FINAL 2026-07-24" (Qwen3.5 SSM campaign) |
| Mistral-7B-Instruct-v0.3 | Q4_K_M | RTX 3060 | tg128 | **57.61** | 53.15 | 1.08× faster | 2026-07-23 | the historical LLM throughput campaign round 12 |
| GLM-4-9B-0414 | Q4_K_M | RTX 3060 | tg128 | 47.07 | **48.13** | 0.98× — effective parity | 2026-07-24 | the historical LLM throughput campaign rounds 12-13 close-out |
| Phi-3-mini-4k-instruct | Q4_K_M | RTX 3060 | tg128 | 76.80 (graph-off; not graph-eligible) | **93.93** | 0.82× — 18% slower | 2026-07-23 | the historical LLM throughput campaign round 12 |
| Qwen3-0.6B | Q4_K_M | RTX 3060 | tg128 | 190.8 | **337.6** | 0.57× — 1.77× slower | 2026-07-10 | [README.md](../../README.md) "LLM decode vs llama.cpp" (pre-dp4a, oldest number still in use — not re-benchmarked since) |

Row count: 16, sorted by Ratio descending.

## Limits

- The original OLMoE and Granite MoE runs had excessive host synchronization. See the [A40 server comparison](../results/2026-10-11_moe_perf_a40.md).
- Qwen2.5-VL-7B lacked a viable llama.cpp baseline. The harness crashed on LLaVA 1.5, GPT-2 medium and StarCoder2.
  Mamba and Llama 3.2 Vision also lacked comparable runs.
- GLM-4-9B at 0.98× trails the reference slightly. The historical first-token delay was 2–30× depending on model.
  [Campaign caveats](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/LLM.md#L77-L105) cover graph eligibility and timing boundaries.
