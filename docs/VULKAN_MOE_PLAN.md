# Vulkan MoE and LLM decode

Start with [model coverage](Checklists/VULKAN_STATUS.md) and [MoE execution](MOE_ARCHITECTURE.md).
The [original experiments](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/docs/VULKAN_MOE_PLAN.md)
include full ranges, memory use and rejected approaches. The measurements below describe those builds.

## Which path runs

- [Packed GEMV](../src/HartsyInference.Vulkan/VulkanBackend.QuantGemv.cs) handles 1–16 activation rows.
  The Vulkan path can keep GGUF Q8_0, Q4_0, Q5_0, Q4_K, Q5_K and Q6_K packed. Check device features
  for larger prefills that need F16 dequantization.
- [Indexed expert dispatch](../src/HartsyInference.Vulkan/VulkanBackend.MoeExpert.cs) needs each group
  resident in a single allocation. Replacing a member breaks that assumption. Check `MoeExpertsResident`
  as well as dtype support. [Grouped prefill](../src/HartsyInference.Vulkan/VulkanBackend.MoeGrouped.cs)
  builds expert offsets and combines routed pairs. A host-routed layer prevents graph capture.
- [LLM replay](../src/HartsyInference.Vulkan/VulkanBackend.cs) defaults on for eligible greedy requests
  of at least 128 **new** tokens with push descriptors and `numerics.vkLlmGraph` enabled. Check
  `LlmGraphDecodeSupported` separately from general `GraphDecodeSupported`. Sampled decode stays eager.
  Window or softcap models use eager decode by default and reject an explicit unsupported graph request.
- Warm up weights and scratch before [capture](../src/HartsyInference.Vulkan/VulkanStepGraph.cs).
  Record copies with the step. Replay uses a device position and token ID. Untied quantized embeddings
  stage one host row in mapped coherent memory per step. Tied weights can reuse device storage.
  For regressions, check full-width versus per-head Q/K norm and derive the output projection's K
  from its weight when the input is head-major.
- [Causal prefill](../src/HartsyInference.Vulkan/FlashCm2PrefillPolicy.cs) can use
  `VK_NV_cooperative_matrix2` for F32 Q/K/V, batch 1, head width 64 or 128, at least 64 queries,
  no softcap, sinks or ALiBi, and `4 × queries × keys ≤ 256 MiB`. The shader computes causal
  and window masks. The bound limits shapes. Decode, smaller chunks and square prompts above 8K
  use the scalar path. Set `numerics.vkFlashCm2Prefill=false` for the control run.

## RTX 3060 results

About 750 prompt tokens, 128 greedy tokens requested, five interleaved fresh processes per arm.
Medians compare the same build with replay disabled and enabled by default. Text matched the
historical baseline `30841cb8`. Granite stopped early. Faster decode barely changed total time on
Llama and Granite.

| Model | Eager s | Default s | Eager tok/s | Default tok/s |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q8_0 | 4.50 | 4.51 | 78.1 | 100.0 |
| Qwen2.5-0.5B Q4_K_M | 3.93 | 3.35 | 76.7 | 102.3 |
| granite-3.0-1b-a400m Q4_K_M | 3.33 | 3.35 | 93.5 | 111.7 |
| OLMoE-1B-7B Q4_K_M | 5.59 | 5.05 | 66.8 | 79.5 |
| Qwen3-4B Q4_K_M | 9.53 | 8.94 | 26.6 | 31.0 |

At 4K, [#411](https://github.com/HartsyAI/HartsyInference/pull/411) measured Granite prefill
at 1.341 → 0.643 s and OLMoE at 1.275 → 1.326 s. Foreign CPU load invalidated the 4K Qwen3-4B
sets and all 4090 sets. Those gaps are separate from the shorter runs above.

## Open work

1. Trace allocations and pending bytes at `ReclaimOldestPending` during 4K OLMoE attention.
   The preceding layer's `expertOut` (~268 MB) and `permX` (~134 MB) may still be pending.
   An unmerged pool increased reclaim waits from 25 (675 ms) to 88 (1003 ms). Total host wait
   did not improve. Identify the triggering allocations before changing the allocator.
2. Repeat missing 4K sets. Check numerics at 16K before lifting the cooperative prefill bound.
   Measure first-capture cost on embedding formats that still need an F32 copy.
3. Sampled replay would need device RNG state and a vocabulary-wide sampler with the same filters
   and draw order as eager decoding. Check generated tokens and peak memory before enabling it.

## How to reproduce

```bash
dotnet publish src/HartsyInference.Cli -c Release -f net10.0 -o ./out
dotnet ./out/HartsyInference.Cli.dll text "<prompt>" --model-path ./model.gguf -b vulkan:1 --temperature 0 --max-tokens 128 \
  --set diagnostics.vkProfileGpu=true --set diagnostics.vkProfileFile=profile
```

Use the Vulkan loader's device ordinal. The historical 3060 was device 1. Inspect `profile.gpu.txt`
in a separate profiling run. For wall time, omit profiling and compare the default with
`--set numerics.vkLlmGraph=false`. Interleave all arms in one window. Require foreign CPU use
below two cores on average, each arm's spread within 10% of its median, no competing generation
and a clean watchdog. Report wall time, decode rate, text agreement and peak memory separately.
