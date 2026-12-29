# Image to mesh on RTX 4090

Warm results, 2026-07-15. Ratio = reference / HartsyInference time. TripoSR uses Python `tsr` F32 neural time only.
Hunyuan3D-2 uses `hy3dgen` FP16. See the historical source labels for the recorded scope.

| Model | GPU | HartsyInference | Python reference | Ratio | Date | Source |
|---|---|---|---|---|---|---|
| TripoSR (256³ density grid) | RTX 4090 | 2.1 s | 0.58 s (neural) | 0.28× (reference faster; gap = host marching-cubes + small-GEMM occupancy) | 2026-07-15 | threed_genperf_2026-07-15.md |
| Hunyuan3D-2 Shape (30 steps, grid 128, fp16) | RTX 4090 | 9.2 s | 5.76 s | 0.63× (reference faster; DiT per-forward 113 ms vs ref 96 ms) | 2026-07-15 | threed_genperf_2026-07-15.md |
