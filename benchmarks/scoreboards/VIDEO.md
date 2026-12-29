# Video generation and restoration

Historical RTX 4090 comparison through SwarmUI. Unless noted, generation uses warm resident models, 25 frames,
512×320, H.264 MP4 and `videoresolution=Image`. Randomized seeds avoid result-cache hits. A time ratio above one
favors ComfyUI. Read [measurement limits](#measurement-limits) before comparing rows.

## Results — warm generation (model resident)

| Model | GPU | HartsyInference | ComfyUI | Ratio | Date | Source |
|---|---|---:|---:|---:|---|---|
| Wan 2.1 T2V 14B (fp8, 15 steps) | RTX 4090 | 30.58 s | 30.62 s | 1.00× — tied (parity) | 2026-07-11 | video_comfy-vs-hartsy_2026-07-11.md |
| Wan 2.1 T2V 1.3B (fp16, 20 steps) | RTX 4090 | 11.22 s | **6.28 s** | 1.79× slower | 2026-07-11 | video_comfy-vs-hartsy_2026-07-11.md |
| LTX-0.9 2B (fp16, 20 steps) | RTX 4090 | 4.59 s | **2.84 s** | 1.62× slower | 2026-07-11 | video_comfy-vs-hartsy_2026-07-11.md |
| Wan 2.2 TI2V-5B (fp16, 20 steps) | RTX 4090 | 6.6 s | **4.52 s** | 1.46× slower | 2026-09-28 | SwarmUI warm, repeat prompt; ComfyUI side from video_comfy-vs-hartsy_2026-07-11.md |
| LTX-2.3 22B (video+audio, 20 steps) | RTX 4090 | 42.3 s | n/a — no comparable Comfy workflow | n/a | 2026-07-11 | video_comfy-vs-hartsy_2026-07-11.md |
| LTX-2.5 22B dev (video+audio, int8-convrot, 30 steps) | RTX 4090 | 47.40 s | **42.48 s** | **1.12× slower** | 2026-08-14 | bench_ltx25.py |
| LTX-2.5 22B dev, recommended profile (1280×736×145f, conv decoder, 20 steps, cfg 4.0, 24fps) | RTX 4090 | 153.18 s | **142.86 s** | **1.07× slower** | 2026-08-15 | ltx25_ab.sh |
| HunyuanVideo 13B T2V (fp8, 20 steps) | RTX 4090 | 1m26s e2e (~2.15 s/step) | n/a — no Comfy Hunyuan T2V workflow benched yet | n/a | 2026-07-02 | hunyuanvideo_e2e_2026-07-02.md |
| Kandinsky-5.0 T2V Lite (2B, 30 steps) | RTX 4090 | 102.0 s e2e (~2.9 s/step) | n/a — no SwarmUI result at measurement (in-engine text encoders pending) | n/a | 2026-07-02 | kandinsky5_t2v_e2e_2026-07-02.md |

The 47.40 s LTX-2.5 row used the convolutional decoder. Compare schedules and decoder identity before reusing
the time or judging quality. The sigma terminal stretch changed at `715ee947`.

## Wan-Animate-2

| config | hardware | wall | peak VRAM | date |
|---|---|---|---|---|
| distill int8_convrot, 480x800, 61f, 6 steps, cfg 1 | RTX 4090 | **142.1 s** | 22093 MiB | 2026-08-22 |
| distill int8_convrot, 720x1200, 77f chunked 4x21f, 6 steps, cfg 1 | RTX 4090 | **436.3 s** | 24019 MiB | 2026-08-22 |
| base int8_convrot + lightx2v LoRA merge, 480x800, 61f, 6 steps, cfg 1 | RTX 4090 | **208.6 s** (61 s of it LoRA merge, cold) | 23286 MiB | 2026-08-22 |

Auto BF16 driving cache (`9db28bf5`). Colour-drift correction (`70d2c251`) was byte-identical for one chunk.
The corrected 77-frame run took 433.9 s and 23,822 MiB. Use chunks at 720×1200. Preflight suggested 57 frames
but `EncodeDriving` ran 2,669 MB short. The August base + LightX2V output was hazier than matched ComfyUI
output. Treat that row as timing evidence only.

## Measurement limits

- Identical builds and seeds varied by about 25 ms per step. Separate cold from warm measurements.
  [Rejected optimizations, measured ceilings and noise controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VIDEO.md#L64-L124) record the original tests.
- Confirm the decoder and geometry on each arm using [the LTX-2.5 guide](../swarm_video_bench/DIFFUSION_VAE_HEADTOHEAD.md).
  Some historical ComfyUI times came from earlier sweeps. [Per-row provenance and opt-in results](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/VIDEO.md#L183-L218)
  distinguish missing baselines, alternate step counts and cache modes.

## SeedVR2-3B restoration — bring-up baseline vs Python reference (2026-08-01)

The `hartsy restore` run used a 9-frame Big Buck Bunny clip at 640×360 on the 4090.
Five runs, 95% Student-t intervals (df=4). Injected noises gave SSIM 0.99950 in a separate parity check.

| Impl | Shape | Wall (9 frames) | s/frame | Peak VRAM |
|---|---|---|---|---|
| Python reference | **warm in-process**, bf16, causal slicing, dit-offload | 1.45 s ± 0.09 | 0.161 | 17.6 GiB |
| HartsyInference (bring-up) | **cold CLI e2e** (process + 13.6 GB fp32 mmap load + ffmpeg decode/mux), fp32, host-math DiT | 44.00 s ± 0.27 | 4.89 | ~16 GiB |

Avoid a speed ratio across cold CLI and warm process runs. Precision and CPU work also differ.
The parity run took ~52.7 s for the pipeline including first CUDA touch. Seven 25-frame clips at
960×540-area passed at ~14 s/frame, 17.1 GB peak. See [SeedVR2 status](../../docs/Checklists/MODEL_STATUS_VIDEO.md#seedvr2).

## MiniMax-H3 fl2va — DiT quantization builds (2026-08-12)

Comfy-Org precision variants on the same engine. The `benchmarks/minimax_h3/h3_bench.sh` baseline
averaged steps 4 onward at 141 frames, 512×288, seed 1, RTX 4090 (index 1) with SwarmUI stopped.

| DiT build | File | Step time | Residency | Date |
|---|---|---:|---|---|
| `pruned_int8_convrot` | 20.97 GB | **5.807 s** (n=27, 5.781–5.868) | fully resident, 20.96 GB weights + 1.78 GB reserve vs 24.22 GB free | 2026-08-12 |
| `pruned_fp8_scaled` | 20.96 GB | 8.6 s | fully resident, 22.5 GB | 2026-08-05 |
| `fl2va_bf16` | 66.28 GB | ~90 s | streams per call | 2026-08-05 |

**Caveat on the fp8 row:** it is carried forward from its own bring-up session, not re-measured beside the
int8 run. Both used the same script and gold workload, but not the same day or the same driver/VRAM state,
so read the int8-vs-fp8 gap as indicative until the two are run back to back.

The int8 build is INT8 tensor-core (IMMA) work — activation ConvRot, per-row dynamic int8 quant, cuBLASLt
IMMA, dequant epilogue — against a weight that never leaves int8. Correctness is settled separately: the
GEMM chain matches comfy-kitchen's eager reference at relL2 5.1e-8–2.7e-7 with F32 activations
(`Int8ConvRotCudaParityTests`), and the generation's frames were inspected. Note that step time is
**insensitive to the row-chunk size** the path picks from free VRAM: int32 accumulation is exact and
order-independent, so chunking changes neither the result nor the arithmetic, only the transient footprint.
