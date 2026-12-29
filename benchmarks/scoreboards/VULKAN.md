# Vulkan and CUDA measurements

Historical data. Consult [current coverage](../../docs/Checklists/VULKAN_STATUS.md) before targeting a model.
GPU ordinals can differ across backends. Confirm hardware and executed kernels on both arms.
The first GEMM and elementwise sweeps used the same RTX 4090, one warmup and five measured iterations.

## Results — GEMM (`MatMulGpuBenchmarks`), mean time (lower is better)

Shapes are real model hot paths (SDXL/Flux/SD3.5/Z-Image/Lumina2/Hunyuan) — see the class source for
the full (M,K,N) grid. Full per-shape numbers in `benchmarks/results/` CSVs from this run; representative
rows below.

| Shape (M,K,N) | Method | CUDA | Vulkan | Ratio (Vulkan÷CUDA) | Date |
|---|---|---:|---:|---:|---|
| (4096,1280,1280) SDXL UNet QKV | MatMul_F16 | 187.3 μs | 6,018 μs | **32×** | 2026-07-28 |
| (4096,1280,1280) SDXL UNet QKV | MatMul_F32 | 363.9 μs | 32,090 μs | **88×** | 2026-07-28 |
| (1024,3072,9216) Flux DiT QKV | MatMul_F16 | 463.7 μs | 72,923 μs | **157×** | 2026-07-28 |
| (1024,3072,12288) Flux DiT FFN | MatMul_F16 | 655.1 μs | 93,605 μs | **143×** | 2026-07-28 |
| (1024,1536,4608) SD3.5 joint-attn | MatMul_F16 | 219.2 μs | 6,680 μs | **30×** | 2026-07-28 |
| (1024,3072,9216) Hunyuan Image 2.1 | MatMul_F16 | 528.9 μs | 69,142 μs | **131×** | 2026-07-28 |

**Ratio range across all 10 shapes × {F32, F16, Linear+bias, FP8-cast} = 40 combinations: ~30×–160×.**

## Results — Norm/elementwise, mean time (lower is better)

| Op | Size | CUDA | Vulkan | Ratio | Date |
|---|---|---:|---:|---:|---|
| RmsNorm | [2,2,4096] (small) | 73.7 μs | 1,011 μs | 14× | 2026-07-28 (pre-fix) |
| RmsNorm | largest shape in grid | 100.1 μs | 20,924 μs | 209× | 2026-07-28 (pre-fix) |
| LayerNorm | [2,2,4096] (small) | 119.3 μs | 26,303 μs | 220× | 2026-07-28 (pre-fix) |
| Silu | [1,4096,1,1280] (5.24M elem) | 145.3 μs | 29,652 μs → **4,420 μs** | 204× → **30×** | 2026-07-28 (post-fix) |
| Silu | [1,320,128,128] (5.24M elem) | 128.6 μs | 26,846 μs → **3,733 μs** | 209× → **29×** | 2026-07-28 (post-fix) |
| Silu | [1,1280,32,32] (1.31M elem) | 28.2 μs | 956 μs → 1,328 μs | 34× → 47× | 2026-07-28 (post-fix) |
| Silu | [1,64,1,1] (64 elem, launch floor) | 33.7 μs | 160.8 μs → 72.3 μs | 5× → 2× | 2026-07-28 (post-fix) |
| BroadcastAdd | all sizes | 44–71 μs | 58–170 μs (unaffected — no fresh allocation) | 1.3–3.8× | 2026-07-28 |

See [elementwise synchronization caveats](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L64-L75). Do not extrapolate the original GEMM gap across revisions.

## Text and embeddings

On 2026-09-18, Llama-3.2-1B-Instruct Q8_0 on RTX 4090 generated 40 tokens in 40.0 s on Vulkan against 10.6 s
on CUDA. All 520 Linear calls used the tiled fallback with host-widened F32 weights. Earlier text comparisons before
alpha.85 could route both requests to CUDA. Confirm with `diagnostics.vkProfile`.
[Original trace](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L76-L106).

## Results — synthetic LLM decode-step, GPU-residency closure (Vulkan-only, no CUDA baseline run)

`VulkanLinearProfileMeasurement.Measure_LlmDecodeStep_ResidencyVsDispatchOverhead` drives one synthetic
decode step (RmsNorm → QKV Linear → RoPE → KV-cache append → attention → out-proj → residual → RmsNorm →
gate-up Linear → SwiGLU → down-proj → residual) and reports wall-clock plus `GetD2hSyncCount()` /
transfer-cache hit-miss deltas around it.

| Stage | ms/step | D2H syncs/step | H2D misses/step | Date |
|---|---:|---:|---:|---|
| Baseline (audit) | 2.581 | 5.0 | 10.0 | 2026-07-28 |
| + `SliceLastDim`/`ApplyRope`/`KvCacheAppend` wired to real GPU dispatches | 1.461 | 1.0 | 5.0 | 2026-07-29 |
| + `CopyTo` device-to-device fast path (`TryGetCached`) | **1.382** | **0.0** | 4.0 | 2026-07-29 |

The last run avoided host readback on this synthetic step. It had no CUDA control.

## Flash attention, RTX 4090

The original `Sdpa_F32` benchmark measured the fused row. See the [newer tiled comparison](../attention/reports/vulkan-tiled-f32-ab.md)
and [harness](../attention/README.md) before rerunning.

| Shape | CUDA (cuDNN-fused) | Vulkan (`sdpa_flash`) | Ratio | Date |
|---|---:|---:|---:|---|
| (H=16,S=1024,D=80) SDXL self-attn | 323.9 μs | 18.9 ms | 58× | 2026-07-29 |
| (H=16,S=4096,D=80) SDXL self-attn 64×64 | 6,115.7 μs | 220.4 ms | 36× | 2026-07-29 |
| (H=24,D=64) SD3.5 joint-attn | 250.8 μs | 42.4 ms | 169× | 2026-07-29 |
| (H=24,D=128) Flux joint-attn | 375.7 μs | 68.4 ms | 182× | 2026-07-29 |
| **(H=24,S=16384,D=128) video-DiT scale** | 22.8 ms | **9.80 s** | 430× | 2026-07-29 |

[Shape and parity caveats](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L143-L162) include the oversized materialized score buffer.
The [3060 INT8 comparison](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L163-L191) covered correctness. Decode graph state had [separate checks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L192-L212)
on 3060 and llvmpipe.

## Results — Krea2 e2e and per-op profile, RTX 4090, 2026-09-20 (alpha.148)

Same command both backends, cold single-shot CLI, 1024², 8 steps, seed 42:
`hartsy image "a red apple on a wooden table" -m krea2 --steps 8 --width 1024 --height 1024 --seed 42`.

| backend | wall | ratio |
|---|--:|--:|
| CUDA | **11 s** | 1× |
| Vulkan | **297 s** | **27×** |

Per-op host timing, `diagnostics.vkProfile=1`, 9,733 ops and 261.6 s accounted.

| op | calls | total | avg | share |
|---|--:|--:|--:|--:|
| `ScaledDotProductAttention` | 264 | 167.6 s | 635 ms | **64.1%** |
| `RepeatKvHeads` | 518 | 35.8 s | 69 ms | 13.7% |
| `Permute0213` | 1,052 | 30.9 s | 29 ms | 11.8% |
| `Linear` | 2,112 | 14.7 s | 7 ms | 5.6% |
| `RmsNorm` | 1,061 | 5.7 s | 5 ms | 2.2% |
| everything else (15 ops) | 4,726 | 6.9 s | — | 2.6% |

Three non-attention operations each include a stall near 5.1 s. Treat their shares as upper bounds.
For rank-four Q/K/V projections derive output width from the weight. [Krea2 stage data](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L244-L386)
record the shape defect, graph pressure and decoder measurements.

## Cooperative matrices, RTX 4090, 2026-07-31

The first cross-session Krea2 regression claim was superseded. Compare whole Linear calls because the internal
timers covered different buffer preparation. Four alternating two-step runs per setting gave these times.

| | n | mean | stdev |
|---|---:|---:|---:|
| coopmat2 ON | 4 | 59,793.5 ms | 973.1 ms |
| coopmat2 OFF (baseline) | 4 | 62,296.8 ms | 1,440.6 ms |

At eight steps, Linear took 244,683 ms with cooperative matrix 2 and 272,603 ms without. Output matched byte for byte.
Both arms recovered from graph-capture OOM. See [register blocking and profiling](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L387-L504),
[isolated vs integrated calls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L505-L662) and [controlled rerun](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VULKAN.md#L663-L709).

## Reproduction

Raw BenchmarkDotNet files were local. Run each backend separately on the same device.

```
dotnet build benchmarks/HartsyInference.GpuBenchmarks -c Release
dotnet run --project benchmarks/HartsyInference.GpuBenchmarks -c Release --no-build -- --filter "*MatMulGpuBenchmarks*"
HARTSYINFERENCE_BENCH_BACKEND=vulkan dotnet run --project benchmarks/HartsyInference.GpuBenchmarks -c Release --no-build -- --filter "*MatMulGpuBenchmarks*"
```
