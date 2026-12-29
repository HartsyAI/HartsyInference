# RTX 5090 attention gate, November 2026

**Partial CUDA coverage. No hardware Vulkan result.** Four cards ran passes 1, 2, 3 and 5.
There is no recorded pass 4. [Original deployment details](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/blackwell-5090-gate.md#L22-L44) include device IDs.

| | |
| --- | --- |
| Commit | `f8b9d4b4b` (the `main` tip at the time), checked out detached on the pod, in all four passes |
| Card | NVIDIA GeForce RTX 5090, 32,607 MiB, compute capability 12.0, driver 595.112.07, secure cloud, $1.39/hr (recorded for passes 1 and 2) |
| Image | `kalebbroo/hartsy-gpu-runner:cuda13.0-ssh`, .NET SDK 10.0.404, cuBLAS present (4 files), cuDNN absent as shipped (0 files) |
| Stages | probe (LLM `GpuIntegration`), whole Core, Audio, Diffusion, Vision, LLM and ThreeD projects, Engine PSA tests, then the LLM `GpuBenchmark` timing tests (recorded for passes 1 and 2) |

## Results

Counts for passes 1 and 2 are from the TRX files. The RTX 3060 column is the whole-project run on Windows at the
earlier commit `4b5f9d02c`; no failure was recorded there.

| Project | Listed | RTX 3060 passed / failed | Passes 1 and 2: ran | Passes 1 and 2: passed / failed | Pass 3: failed | Pass 5: passed / failed |
| --- | --- | --- | --- | --- | --- | --- |
| Core | 472 | 472 / 0 | 472 | 471 / 1 | 2 | 471 / 1 |
| Audio | 155 | 153 / 0 | 153 | 153 / 0 | 6 | 153 / 0 |
| Diffusion | 406 | 396 / 0 | 396 | 396 / 0 | 2 | 396 / 0 |
| Vision | 74 | 70 / 0 | 70 | 70 / 0 | not recorded | 70 / 0 |
| LLM (whole) | 849 | 815 / 0 | 815 | 782 / 33 | 81 | 793 / 22 |
| ThreeD | 1,466 ran of 1,457 listed | 1,435 / 0 | 1,425 | 1,417 / 8 | 25 | 1,417 / 8 |
| Engine PSA attention | 2 | not run | 2 | 2 / 0 | 1 | 2 / 0 |
| LLM GPU lane | not recorded | not recorded | not recorded | 24 failed | 40 | not recorded |

- Passes 1 and 2 had 42 project failures by count, originally reported as 45. The ThreeD totals also differ.
  GPU-lane and timing failures are separate. Trellis2 reached 14,748 tokens.
- With cuDNN in pass 5, the 11 formerly failing cuDNN cases passed. The other 31 failures included 21 software Vulkan,
  eight missing weights, Core preload OOM and an unexplained Kimi packed-expert CUDA mismatch.
- Pass 3 reported `CUDA_ERROR_ILLEGAL_ADDRESS` first in Sol attention. Later CUDA calls in a faulted process are unreliable.
  No memory-checker result distinguishes hardware from a kernel defect. [Failures and runtime details](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/blackwell-5090-gate.md#L67-L109).

## Vulkan

On the tested pods the ICD could not return `vkCreateInstance` before any device open. Loader versions 1.3.275 and 1.4.341,
exported symbols and explicit NVIDIA visibility/capabilities did not resolve it. The underlying driver cause is unknown.
[Diagnostic details and missing provenance](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/blackwell-5090-gate.md#L110-L148).

## Remaining gates

The [original rental plan](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/blackwell-rental-campaign.md)
required stopping after a failed Vulkan probe. Execution continued beyond that point and the probe budget.
The frozen Kitchen corpus and Qwen/Krea primaries never ran. [Cost records](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/blackwell-5090-gate.md#L164-L182) disagree and exclude
some diagnostics. One lost pod identifier delayed shutdown. Reconcile provider state and active charges independently.
