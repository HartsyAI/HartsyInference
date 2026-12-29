# Attention semantics and Krea identity

The [4090 audit](pr01-4090-review.md) found P2 Krea CUDA output drift while Vulkan stayed identical.
Keep P2 separate from the corrected build. It became a [Qwen-only baseline](pr12-qwen-primary.md).

## Changes and reproduced defects

Tests covered fully excluded rows, NaN propagation, sinks, softcap before ALiBi, large biases and 516-key reduction tails.
The [defect inventory](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr02-semantic-progress.md#L10-L40) gives exact failures and controls. Analytic cases alone cannot validate model output.

## Krea CUDA identity failure

Qwen3-VL-4B text encoding used strict F32 attention with a finite `-1e30` mask. The replacement softmax used `rcp.rn`
instead of legacy `rcp.approx`. Restoring the latter matched 37×1031 masked and unmasked finite rows on RTX 3060.
The DiT used a separate cuDNN F16 path.

### Local real-generation check (RTX 3060)

`krea2:turbo` (`krea2_turbo_fp8_scaled.safetensors`, local SwarmUI models root with `qwen3vl_4b_fp8_scaled` and
`qwen_image_vae`), prompt "a red fox sitting in fresh snow at dawn, detailed fur, soft light", seed 42, CFG 1,
CUDA, default VRAM policy. Pixel digest is SHA-256 of the decoded RGB array.

| Size, steps | Arm | Wall clock | Peak VRAM (whole card) | Pixel SHA-256 (16) |
|---|---|---:|---:|---|
| 512², 2 | main | 67.3 s (cold load) | 7,126 MiB | `380d4d2d16f3a3ab` |
| 512², 2 | stack | 35.1 s | 7,231 MiB | `380d4d2d16f3a3ab` |
| 1024², 8 | main r1 | 143.6 s | 7,231 MiB | `4471d4a05fd18f3b` |
| 1024², 8 | stack r1 | 175.7 s | 7,422 MiB | `4471d4a05fd18f3b` |
| 1024², 8 | main r2 | 227.0 s | 7,432 MiB | `4471d4a05fd18f3b` |
| 1024², 8 | stack r2 | 215.5 s | 7,234 MiB | `4471d4a05fd18f3b` |

Decoded pixels matched in every pair. Restoring only pre-fix PTX changed 82.8% of pixels (max 136/255).
DiT streaming and desktop load preclude speed conclusions. This 3060 check does not certify the frozen 4090 workload.

## Local validation

The new GPU semantic class covers 45 cases: softcap/ALiBi ordering, empty local windows with non-finite sinks,
mixed excluded/visible rows, large F32 biases, NaN/+infinity, and multiple batches/heads with a 516-key reduction
tail. Existing dtype tolerances are preserved; these analytic controls do not establish model quality.

Full affected GPU categories run sequentially on Windows 11, RTX 3060 (SM86), driver 610.88:

| Project | Reported passes | Failures | Resource skips |
|---|---:|---:|---:|
| Core | 19 | 0 | 0 |
| LLM | 101 | 0 | 19 |
| Diffusion | 18 | 0 | 2 |
| Engine | 12 | 0 | 10 |

See [guards, CPU results and timing](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr02-semantic-progress.md#L102-L155). Mixed smoke ratios include slower Vulkan cells.
[Kernel provenance](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr02-semantic-progress.md#L156-L178) records CUDA 13.0.88, PTX ISA 9.0 and build hashes. Only SM86 executed locally.
