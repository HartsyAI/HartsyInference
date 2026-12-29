# Workloads affected by Vulkan tiled F32 attention

The [A/B](vulkan-tiled-f32-ab.md) explains the `auto` rule. At `6f9ee3d72` eligible dense head-major F32 calls
through head dimension 128 moved unless the cooperative-matrix row won first. Use the historical
[all-device inventory](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-default-workloads.md#L14-L76), [conditional calls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-default-workloads.md#L77-L85) and [large biased cases](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-default-workloads.md#L86-L108)
to choose tests. Recheck actual dispatch on the target GPU.

## Real runs

RTX 3060 12 GB, `231c84346`, 2026-11-21. [Commands, expectations and raw numbers](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/vulkan-tiled-default-workloads.md#L109-L160).

- **BiRefNet** reached `tiled.f32` on all eight Swin shape classes versus `flash.scalar` with the knob off.
  Three alternating pairs took 24.26/22.72/23.29 s at default and 26.19/25.93/25.78 s off, including load.
  Each arm repeated its own matte. Only 180 of 196,608 8-bit values differed, by one.
  Whole-card samples were too coarse to compare peaks.
- **FLUX.2 Klein 4B** reached the same route change in its Qwen3-4B encoder. Embedding statistics agreed at printed precision.
  Four of five runs shared the device. All five images were black. Each run logged a 36 MiB allocation failure and
  graph fallback on both settings. Neither speed nor image quality was established. Close stdin for unattended runs.
