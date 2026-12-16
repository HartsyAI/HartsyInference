# Packed INT8 Qwen3-VL decode with a LoRA adjunct: a false alarm, closed

Closed 2026-12-15. Test: `Cuda_DecodeWithAdapterOnAllProjections_AgreesWithTheCpuForOneForcedToken` (`tests/HartsyInference.LLM.Tests/Qwen3VlQuantizedLoadTests.cs`).

## What happened

A test compared the CUDA and CPU decode of a packed INT8 Qwen3-VL with a rank-3 LoRA adjunct on q, k, v and o of all four layers. Prefill agreed (relRMS 1.0e-2). The decode step disagreed by 1.35, about what unrelated vectors give (sqrt 2).

The test helper `Run()` decoded each side's own prefill argmax. On the RTX 3060 they differed (CPU 125, CUDA 434), so the two decode steps were for different tokens and their logits were uncorrelated. Without the adapter the argmaxes agreed, which is why only the full adapter failed.

## Why it looked like a kernel bug

The sweep (one projection kind, subsets, one to three layers) and the per-call trace of output device pointers were run on that unforced comparison. They described where the disagreement showed up, not a fault in the kernels. The temporary-free experiment and the distinct-buffer experiment were run against the same comparison and changed nothing for that reason.

## What the test checks now

- Both sides decode the CPU's argmax, so the decode steps are for the same token.
- The decode agrees: relRMS 1.15e-2 on the RTX 3060, preloaded and not (bound 3e-2).
- Dropping the k adjunct from the whole run (prefill and decode) moves the decode by 6.9e-2, and dropping the v adjunct by 2.0e-1, both above the bound (measured on the RTX 3060 at a61cb471c, the commit that added the check; the test is unchanged since). So an adjunct lost everywhere is noticed. A loss at the decode step alone is not measured.

## Real-world check

The magic prompt runs the real INT8 Qwen3-VL-8B encoder with the real magic-prompt LoRA on the RTX 3060 (2026-12-15): a coherent caption for "a fox reading a newspaper on a park bench in autumn" (text in #1767's description).
