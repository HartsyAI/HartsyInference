# Image generation and editing

Historical same-GPU SwarmUI comparison with ComfyUI. One cold and three warm requests, reporting warm median.
Ratio = HartsyInference time / baseline time. Lower is faster. Checked GPU and configuration vary by row.
F-Lite uses diffusers with sequential CPU offload because the 29 GB workload exceeded 24 GB.
ChromaRadiance uses ComfyUI FP8 with fast matrix multiplication.

## Scoreboard

| Model | GPU | HartsyInference | ComfyUI / Python | Ratio | Date | Source |
|---|---|---:|---:|---:|---|---|
| Flux-Schnell (4 st) | 4090 | **2.4 s** | 3.8 s | **0.63×** | 2026-07-26 | 2026-07-26 sweep |
| Flux.2 Klein 4B (4 st) | 4090 | 2.36 s | **1.85 s** | 1.28× | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| Krea2-Turbo (8 st) | 4090 | **4.5 s** | 6.5 s | **0.69×** | 2026-07-26 | 2026-07-26 sweep |
| Z-Image-Turbo (8 st) | 4090 | 4.2 s | **3.1 s** | 1.35× | 2026-07-26 | 2026-07-26 sweep¹ |
| Boogu-Turbo (4 st) | 4090 | 3.26 s | **2.54 s** | 1.28× | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| AuraFlow-0.3 (20 st) | 4090 | **13.93 s** | 14.0 s | ~1.0× (tied) | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| ERNIE-Image (20 st) | 4090 | **20.0 s** | 23.9 s | **0.84×** | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| Lance-3B (30 st) | 4090 | 9.6 s | unsupported (no ComfyUI arch) | — | 2026-07-26 | 2026-07-26 sweep |
| Chroma1-Radiance (fp8, 20 st) | 4090 | 21.46 s | **21.07 s** (fp8) | 1.02× | 2026-07-18 | python baselines |
| Krea2-Base (28 st) | 4090 | **30.3 s** | 41.5 s | **0.73×** | 2026-07-26 | 2026-07-26 sweep |
| Flux2-Dev 32B (Q4_K_S GGUF, 20 st) | 4090 | **39.6 s** | 54.0 s | **0.73×** | 2026-07-26 | 2026-07-26 sweep |
| Qwen-Image (20 st) | 4090 | **40.6 s** | 58.2 s | **0.70×** | 2026-07-26 | 2026-07-26 sweep |
| HiDream-i1 17B (25 st, cfg 5) | 4090 | 44.0 s | **35.2 s** | 1.25× | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| Chroma1-HD (30 st, cfg 7)² | 4090 | **24.6 s** | 32.6 s | **0.75×** | 2026-07-26 | 2026-07-26 sweep |
| Boogu-Base (20 st) | 4090 | 26.5 s | **17.8 s** | 1.49× | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| Ideogram4 (20 st) | 4090 | 19.5 s | **18.0 s** | 1.08× | 2026-07-26 | 2026-07-26 sweep |
| OmniGen2 (20 st) | 4090 | 15.1 s | **13.0 s** | 1.16× | 2026-07-26 | 2026-07-26 sweep |
| Flux-Dev (20 st) | 4090 | **9.5 s** | 12.5 s | **0.76×** | 2026-07-26 | 2026-07-26 sweep |
| SDXL (20 st)³ | 4090 | 10.9 s | **7.5 s** | 1.45× | 2026-07-26 | 2026-07-26 sweep |
| HunyuanImage 2.1 17B (Q4_K_M GGUF, 2048², 20 st) | 4090 | 48.3 s | **47.1 s** | 1.03× (matched) | 2026-07-26 | 2026-07-26 sweep |
| Qwen-Image 2.1 (25 st, 1024²) | 4090 | 691 ms/step | **493 ms/step** | 1.40× | 2026-09-20 | qwen-image-2.1 bring-up (PR #116) |
| Qwen-Image-Edit 2511 (20 st + ref, edit) | 4090 | 93 s | **87.8 s** | 1.06× | 2026-07-11 | PERFORMANCE.md §5 (retired) |
| Lumina-Image 2.0 (25 st, cfg 4)⁴ | 4090 | 17.7 s | **10.05 s** | 1.76× | 2026-07-18 | python baselines |
| F-Lite 10B (30 st, cfg 6)⁵ | 4090 | **61.5 s** | 122.98 s (Python/diffusers) | **0.50×** | 2026-07-18 | python baselines |
| Anima (Cosmos-Predict2 2B, 20 st)⁶ | 4090 | 160.0 s | **2.4 s** | 66.7× | 2026-07-26 | 2026-07-26 sweep |
| Anima (Cosmos-Predict2 2B, 20 st)⁶ | 3060 | 168.1 s | **8.3 s** | 20.3× | 2026-07-26 | 2026-07-26 sweep |
| Ideogram4 (20 st, low-VRAM stream)⁷ | 3060 | 205.2 s (Debug build) | 156.0 s (Release) | — (not same build) | 2026-07-27 | lowvram fix §5f / 2026-07-26 sweep |
| Qwen-Image (20 st, low-VRAM stream)⁷ | 3060 | 231.4 s (Debug build) | 242.9 s (Release) | — (not same build) | 2026-07-27 | lowvram fix §5g / 2026-07-26 sweep |

## Interpretation

- ¹ Z-Image-Turbo took 4.2 s on July 26 versus 2.74 s three days earlier. ComfyUI remained at 3.1 s. Recheck the 3.2 s regression threshold.
- ² Chroma1-HD used compositional and negative prompts with CFG 7 and 30 steps. The previous run used CFG 4 and 20 steps.
- ³ SDXL changed checkpoint and baseline between sweeps. ComfyUI moved from 3.7 to 7.5 s.
- ⁴ Lumina output correctness was in question on July 27.
- ⁵ F-Lite reflects memory pressure.
- ⁶ Anima predates the July 27 device port (29× per step).
- ⁷ The July 27 stream tests replaced prior OOMs. Different build types preclude a ratio.
- Review [Lumina, Anima, Lens, Kandinsky and capacity exclusions](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/scoreboards/IMAGE.md#L97-L128)
  before citing those rows. Do not project July 3060 failures onto newer builds.
- Optional calibrated step-cache used SSIM ≥0.95. At the recorded settings Z-Image-Turbo had no profile.
  Early CFG skipping on Qwen-Image changed style at SSIM 0.35. Late-only `0.15,1` saved 3–5%.
- Qwen-Image 2.1 time per step uses the slope from 25 to 50 steps to exclude fixed cold vs resident costs.
  Same 4090, BF16 weights and GEMMs, Euler/simple, CFG 1, prefix caching. Hartsy used F32 activations and
  ComfyUI `3dd559d8` used BF16.
