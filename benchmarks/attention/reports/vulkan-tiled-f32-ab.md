# Vulkan dense F32 attention

## The default flip

The measured comparison was `off` versus forced tiling (now `all`) with identical buffers.
In the resulting `auto` policy, the eligible F32 route tiles through head dimension 128.
At 129–256, `naive` was faster on the 3060 and comparable on the 4090. Keep it except with a bias and more than
1 GiB of scores, where it would retain two full buffers. The unmasked path can tile its queries independently.
See [workload selection and real runs](vulkan-tiled-default-workloads.md).

## RTX 3060

`VulkanTiledAttentionAbTests`, three runs, median of seven synchronized calls after two warmups.
Here “Default” means `off` at measurement time. The 12 GB card shared the desktop.

8 heads unless stated. Times in milliseconds.

| Call | Default row | Default | Tiled | Default over tiled |
| --- | --- | --- | --- | --- |
| Self, 64 tokens, D 64 | `flash.scalar` | 0.29 to 0.34 | 0.11 to 0.17 | 2.0 to 2.6 |
| Self, 256 tokens, D 128 | `flash.scalar` | 5.4 to 5.7 | 0.44 to 0.50 | 10.8 to 12.8 |
| Self, 1,024 tokens, D 64 | `flash.scalar` | 43.6 to 46.8 | 1.42 to 1.50 | 30.1 to 31.2 |
| Self, 1,024 tokens, D 128 | `flash.scalar` | 78.5 to 81.8 | 4.14 to 4.17 | 18.8 to 19.8 |
| Self, 1,024 tokens, D 128, 2 key/value heads | `flash.scalar` | 79.0 to 81.2 | 4.03 to 4.08 | 19.6 to 19.9 |
| Self, 1,024 tokens, D 128, additive bias | `flash.scalar` | 82.4 to 91.4 | 4.14 to 6.07 | 15.1 to 19.9 |
| Self, 512 tokens, D 128, batch 2 | `flash.scalar` | 42.3 to 44.4 | 2.26 to 3.83 | 11.6 to 19.1 |
| Self, 4,096 tokens, D 64, 16 heads | `flash.scalar` | 1,407 to 1,422 | 38.1 to 38.8 | 36.7 to 37.0 |
| Cross, 4,096 by 77, D 128 | `flash.scalar` | 27.8 to 28.4 | 1.38 to 1.46 | 19.3 to 20.3 |
| Cross, 4,096 by 512, D 128 | `flash.scalar` | 158.3 to 160.7 | 7.42 to 7.92 | 20.1 to 21.6 |
| One row over 4,096 keys, D 128 | `flash.scalar` | 2.48 to 2.50 | 2.04 to 2.07 | 1.2 |
| **Self, 1,024 tokens, D 256** | **`naive`** | **6.7 to 6.9** | **14.3 to 14.7** | **0.45 to 0.48** |

Numerics, largest absolute difference over the whole output:

- From the host reference (taken for every call but the 4,096-token self-attention, which is too large for it here):
  the default row is at most 1.2e-7 away, the tiled kernel at most 1.6e-7. Both are far inside 2e-5.
- Between the two arms: at most 1.7e-7 on every call, including the one without a host reference.

[Contended reruns](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-f32-ab.md#L106-L157) missed multiple expectations. One single-query case reversed the ordering.
The dimension-256 default stayed on `naive` with identical output. Calls above 1 GiB were unmeasured.

### A second card: RTX 4090

Reported at `304f3447b` from external `queued/t-1033/ab-lines-all-runs.txt`. Three runs, 13/13 passed each.

`VulkanTiledAttentionAbTests` three times, 13 of 13 passed each time. Ranges over the three runs' medians, 8 heads
unless stated, milliseconds:

| Call | Row with `off` | `off` | `all` (tiled) | `off` over tiled |
| --- | --- | --- | --- | --- |
| Self, 64 tokens, D 64 | `flash.scalar` | 0.11 to 0.12 | 0.10 to 0.11 | 1.09 to 1.19 |
| Self, 256 tokens, D 128 | `flash.scalar` | 0.97 to 1.02 | 0.16 to 0.23 | 4.41 to 6.11 |
| Self, 1,024 tokens, D 64 | `flash.scalar` | 7.51 to 7.88 | 0.32 to 0.39 | 19.3 to 24.4 |
| Self, 1,024 tokens, D 128 | `flash.scalar` | 14.37 to 14.48 | 0.83 to 0.90 | 16.0 to 17.4 |
| Self, 1,024 tokens, D 128, 2 key/value heads | `flash.scalar` | 12.57 to 13.60 | 0.79 to 0.84 | 15.9 to 16.6 |
| Self, 1,024 tokens, D 128, additive bias | `flash.scalar` | 13.75 to 14.78 | 0.77 to 0.87 | 17.0 to 18.0 |
| Self, 512 tokens, D 128, batch 2 | `flash.scalar` | 6.81 to 7.57 | 0.43 to 0.54 | 14.0 to 16.0 |
| Self, 4,096 tokens, D 64, 16 heads | `flash.scalar` | 221 to 233 | 6.35 to 6.58 | 34.9 to 35.8 |
| Cross, 4,096 by 77, D 128 | `flash.scalar` | 4.48 to 4.72 | 0.29 to 0.36 | 13.1 to 15.5 |
| Cross, 4,096 by 512, D 128 | `flash.scalar` | 27.5 to 28.8 | 1.51 to 1.59 | 18.1 to 18.4 |
| One row over 4,096 keys, D 128 | `flash.scalar` | 1.69 to 1.86 | 1.47 to 1.52 | 1.15 to 1.22 |
| **Self, 1,024 tokens, D 256** | **`naive`** | **1.97 to 2.13** | **2.08 to 2.13** | **0.93 to 1.01** |

[LLM lane](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-f32-ab.md#L188-L200) reported 352 passes, one CUDA failure and 19 missing-weight cases among 372.

### Routes and parity

- `VulkanTiledAttentionRouteTests` plans 448 dense head-major calls (head dims 32, 64, 96, 128, 192, 256, 320; F32, F16,
  BF16 and F32-over-F16-keys operands; with and without the F16 permission, a bias, grouped heads, batch 2) under each
  knob value against rows written out in the test. On this card 48 move under the default, every one an all-F32 call
  leaving `flash.scalar` at head dim 128 or below. The cooperative-matrix row keeps F32 calls that carry the F16
  permission at head dims 64 and 128, so on a device without that kernel those move too.
- `VulkanTiledAttentionParityTests` runs the tiled row against the host reference in the GPU lane, which nothing did
  before (this A/B is a benchmark, outside both lanes): 15 head-major cases across the three buckets with token counts
  off the tile heights, grouped heads, batch 2, per-query, per-head and key-only biases and a fully excluded row, at
  most 1.8e-7 relative L2 against the contract's 2e-5. A token-major call, F32 or BF16, reaches the same row through
  the permute.

Only these two NVIDIA cards were measured. No 4090 generation or peak memory result.
