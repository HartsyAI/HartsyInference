# Memory campaign on GPU, December 2026

[Original records](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md) include checkpoint and build hashes. Treat each host separately. The initial Windows
RTX 3060 (12 GiB, driver 610.88) shared an i7-9700K and 48 GiB RAM with other jobs. A cold CLI retained the OS file cache.
Sampling can miss allocation peaks. [CPU runs](VERIFICATION.md) and [placement limits](AUTO_PLACEMENT.md) are separate.

## Placement and reuse

- [Windows RTX 3060 vs 639a1ceb6, Qwen3.5, Granite, SD 1.5 and video output hashes](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L1-L64)
- [Linux 4090 + 3060, Llama and Granite, device splits and cache diagnosis](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L65-L101)
- [Conversion strategies, capped slots and expert placement](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L102-L166)
- [CPU expansion, KV budgets and warm CUDA limits](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L167-L183)
- [DA3 Small on Windows 3060](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L230-L244)

## SDXL and depth on the Linux GPU host

At `a9b5b74b3`, the Linux host used NVIDIA driver 595.112.07, cuBLAS 13.1 and cuDNN 9.24.
The main control used a byte-equivalent runtime for `d86e44b8c`. DA3 Small and Base each produced
identical cold and warm hashes on each GPU. The RTX 4090 outputs matched the main controls. The 3060
and 4090 hashes differed. Cross-card numerical tolerances were not checked.

SDXL base 1.0 used the local all-in-one `sd_xl_base_1.0.safetensors`, SHA-256
`e6bb9ea85bbf7bf6478a7c6d18b71246f22e95d41bcdd80ed40aa212c33cfeff`. The checkpoint has 2,515
F16 tensors and is 6,938,078,334 bytes on disk. The run used 512 by 512 pixels, two Euler steps,
CFG 5, seed 42 and F32 denoising activations with TF32 enabled.

The 4090 matched main at 12,392 MiB process VRAM. The old 3060 forecast allowed only 6,225,446,408 bytes.
With conversion accounted for, `5e619d27d` projected 10,269,854,736 bytes for the UNet plus 1,090,519,040 workspace.
Keep adds retained UNet weights during VAE decode. Both CPU checks refused a 1 MiB limit at 17,901,883,620 bytes.
[3060 retest and measured peak still needed](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L196-L228).

## December 28 transport and integration

- [A40 setup and Kimi rank loading](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L245-L276). Communicator creation alone missed a first-exchange hang.
- [Nine synthetic transport checks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L277-L303) passed. Direct probe timeouts fell back to host staging
  after rank aborts. `NCCL_P2P_DISABLE=1` was a per-process shared-memory control.
- [Core at `2bb807c13`](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L305-L313) reported 136 passes, 26 failures and 42 skips on two A40s.
  CUDA 13 with cuDNN 9.21.0.82 passed all 29 convolution and prefix cases on one A40. That retry covered two classes only.

Release .NET 10, one project at a time, `Category=GpuIntegration`. The Windows Core run used the sources at `513a4d5b5`. Vision, ThreeD, Audio and the Linux projects used `98833146f`. Engine used `b35a130bc`. The local RTX 3060 had both CUDA and Vulkan enabled except where indicated. The Linux RTX A5000 used driver 595.112.13, CUDA 13 and cuDNN 9.21.0.82. Its bundle contained public binaries and committed fixtures only, SHA-256 `cc23a7ab33903ab6a29804286fc3663861d8fa3edbe2570dbfa9ae93e99c3d82`. Model downloads were disabled. The Linux worker had no usable Vulkan ICD or RAID files.

| Suite | Device | Runner passes | Guard returns within passes | Runner skips | Failures | Minimum free MiB |
|---|---|---:|---:|---:|---:|---:|
| Core | RTX 3060 | 218 | 0 | 6 | 0 | 7,387 |
| Vision | RTX 3060 | 14 | 0 | 0 | 0 | 10,282 |
| ThreeD | RTX 3060 | 33 | 11 | 6 | 0 | 7,116 |
| Engine | RTX 3060 | 60 | 0 | 87 | 0 | 10,323 |
| Audio, Vulkan only | RTX 3060 | 28 | 7 | 39 | 0 | 10,355 |
| Audio | RTX A5000 | 38 | 7 | 29 | 0 | 23,654 |
| Diffusion | RTX A5000 | 161 | 4 | 91 | 1 | 9,852 |

Samples measure free memory across the card. Short peaks can fall between samples. All eleven Linux guard returns reported Vulkan unavailable. ThreeD returned early for missing external inputs. The seven guard returns in the Windows Audio run required CUDA. The Vulkan MusicCoCa test ran the installed encoder and reported matching noise bytes. The Core skips include two profile checks run separately with `numerics.tileFromDevice=true` and four multi-rank tests. Earlier workers exercised two and four ranks. Eight ranks remain unverified.

MovieRoll had zero readbacks but exceeded 0.0025 max absolute frame error on the A5000 (0.002916).
The A40 controls isolated TF32 convolution rounding. Disabling attention TF32 alone left the mismatch.

| Profile change | Maximum absolute frame error | Within 0.0025 |
|---|---:|---|
| Default | 0.002557 | No |
| `numerics.noTf32=true` | 0.000006199 | Yes |
| `numerics.sdpaNoTf32=true` | 0.002557 | No |
| `numerics.convCudnnF32=false` | 0.000004172 | Yes |
| `numerics.highPrecisionGemm=true` | 0.000006199 | Yes |

[Diffusion and LLM retries, including guards and skips](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L347-L359) distinguish actual executions from runner totals.
The A5000 stalled. The L4 Diffusion retry reported 164 passes including four guards and 89 skips.
The RTX 3060 LLM run reported 707 passes out of 745.

## MovieRoll released decoder comparison

A fresh `f0f702850` build alternated with `b35a130bc`. Both used the same 257 PTX files on a Windows RTX 3060, driver 610.88, CUDA 13 and cuDNN 9.21.0.82. This is the released HunyuanVideo 1.5 VAE decoder, 5,042,560,980 bytes on disk, run directly by `MovieRollDecodeLatentsTests`. It bypasses the video recipe and its denoiser. A preliminary main attempt at a 17 × 30 grid was stopped when free VRAM fell to 635 MiB. No output or comparison is claimed at that size.

The paired runs decode the same three F32 latent frames from `TorchCompatibleNoise`, seed 7, at 8 × 12 with one latent per chunk. Each produces nine 192 × 128 RGB frames. The input file SHA-256 is `29d72076afbb1382cfda52deb96cf6c18dc83eb127abe909eafc22dd529c8dc2`. Wall time covers the test run as timed by VSTest. The decoder timer includes device synchronization. Milliseconds per frame divide decode time by nine. The pre-run card reading was 10,639 MiB free. Samples roughly 0.5 seconds apart include the whole card and can miss short peaks.

| Arm | Wall s | Decode s | ms/frame | Minimum free MiB | Mean SSIM vs main |
|---|---:|---:|---:|---:|---:|
| Main 1 | 11.108 | 4.8 | 533 | 5,716 | — |
| Branch 1 | 12.000 | 5.5 | 611 | 6,004 | 0.99999609 |
| Main 2 | 10.764 | 4.7 | 522 | 5,844 | — |
| Branch 2 | 10.868 | 4.9 | 544 | 6,004 | 0.99999609 |

The lowest individual frame SSIM was 0.99999381 using a 7 × 7 uniform window, sample covariance, and a mean across color channels. The maximum difference was one code value. Each arm repeated its own pixels exactly. The branch took 0.7 and 0.2 seconds longer to decode. The corrected F32 convolution path met the predeclared 0.999 floor. On the tiny full pipeline, the RTX 3060 maximum absolute error fell to 0.000008672 with zero readbacks and default settings.

[Streamed tail lifetime](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/CUDA.md#L376-L391) at `bad9d1849` matched all nine `b35a130bc` RGB frames in both runs
(SHA-256 `7917e543e1275ffffdb12283bb023194b7d010b52ba4c3e398351615209efbf0`). Mean SSIM against `f0f702850` was
0.99999609 each time. This isolated the released VAE decoder.

## December 29 NCCL on two H100s

The [two-device probe](../NcclProbe/README.md) at `7b3a4b285` passed all six cases on Linux x64 with
two H100 80 GB GPUs (NV18), driver 595.112.07 and NCCL 2.27.3+cuda12.9. Each process logged both
directions over P2P in the direct run and SHM with `NCCL_P2P_DISABLE=1`. Hartsy selected NCCL in both runs.

An independent rerun of the expanded probe passed eight cases with the same hardware and software versions.
CUDA ordinals 0 and 1 mapped to PCI buses 18 and 3A. Both in-place and out-of-place native AllReduce
returned the expected values for 1 and 16 floats in both modes. Hartsy passed AllGather, AllReduce
and variable-length AllToAll. Synthetic sharded Kimi BF16/MXFP4 logits matched the CPU within 0.001.
The earlier A40 PCIe timeout remains unexplained. Eight ranks and production-scale checkpoints remain unverified.
