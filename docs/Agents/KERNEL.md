# Kernels and performance

<checks>

Profile first. Compare each operation with a scalar or upstream reference at the agreed dtype tolerance.
Accumulate reduced precision in FP32 unless validated otherwise. Test tail sizes, partial tiles, all
supported dtypes, wide index products and multi-row gated splits on the last axis.

- **CUDA** — Follow [build and packaging](../../src/HartsyInference.Cuda/Kernels/README.md).
  Match PTX ISA to the driver. Use [stable launch arguments and cache ownership](ENGINE_PATTERNS.md#cuda-launch-pattern).
- **Vulkan** — Query supported features and subgroup sizes. Check barriers and buffer visibility.
  Register GLSL variants, rebuild with [build.sh](../../src/HartsyInference.Vulkan/Shaders/build.sh)
  and commit the corresponding SPIR-V. Run `bash src/HartsyInference.Vulkan/Shaders/build.sh --check`.
  Inspect the diff. Report missing compiler support as a gap.
- **SIMD** — Exercise scalar, tail and every supported width. Measure wider vectors.

</checks>

## Measurement

Pin the GPU identity (`CUDA_DEVICE_ORDER=PCI_BUS_ID` when using ordinals). Record settings, warmup, driver,
toolchain and quality threshold. Include host transfers in end-to-end latency, throughput and memory.
Follow the [generation A/B](AGENTS.md#generation-ab) and [benchmark guide](../../benchmarks/README.md).
