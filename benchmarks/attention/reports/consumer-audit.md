# Attention outside shared backend calls

Historical audit at `f9a0cedeb`, migration status at `d5492a019`.
[Source inventory and migration evidence](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/consumer-audit.md#L8-L116) distinguish ordinary attention from specialized algorithms
and non-attention softmax loops. Recheck current callers before changing any path.

| Site | Finding |
|---|---|
| GPT-OSS encoder, Wan Animate | Migrated sinks and frame-local attention. RTX 4090 Lens image 32.0 dB from base, five Wan frames 25.2 dB. |
| IndexTTS | Perceiver and conformer migrated. Key-only positions make `q·(k+p) + u·k + v·p` a standard call with bias. CUDA 1.5 outputs 56.35 and 56.79 dB from base. 2.5 matched exactly. |
| GPT-SoVITS, ControlFoley | Cross-attention 53.73 dB. Style encoder exact with reference clip. Swin shift plus relative bias 28.2 dB against base. |
| Breeze T5Gemma2 | Two-sided mask, CPU/CUDA/Vulkan loop comparison only. |
| YOLO11n PSA | Pad Q/K to V width and retain the original scale. Eight detections matched at printed precision on one image across CPU, CUDA and Vulkan. |
| Fish DAC | Fixed windows 128/512 are linear in sequence length. A dense mask is quadratic. Check F16 narrowing and real codec output. |
| Cosmos, Clef, Idol | Deterministic F32, existing parallelism or tiny fixed groups justified keeping host paths at audit time. |

## Package tests

Whole test projects at `main` `f28b0f384` on the RTX 3060 box, every backend the box has, on 2026-11-21, in two
sittings (Audio and Diffusion, then the other four). That commit has the merged #1026 and #1028, so the Audio and
Diffusion totals include `T5Gemma2AttentionTests` and `WanS2VAudioInjectorTests`.

| Project | Listed | Ran | Passed | Failed | Skipped | Passed after printing `SKIPPED` |
|---|---|---|---|---|---|---|
| `HartsyInference.Audio.Tests` | 137 | 137 | 135 | 0 | 2 | 0 |
| `HartsyInference.Diffusion.Tests` | 383 | 383 | 373 | 0 | 10 | 1 |
| `HartsyInference.Core.Tests` | 466 | 466 | 466 | 0 | 0 | 2 |
| `HartsyInference.Vision.Tests` | 69 | 69 | 65 | 0 | 4 | 0 |
| `HartsyInference.ThreeD.Tests` | 1,434 | 1,443 | 1,412 | 0 | 31 | 55 |
| `HartsyInference.LLM.Tests` (whole project, not only the GPU lane) | 749 | 749 | 715 | 0 | 34 | 2 |

ThreeD theories expanded nine extra cases. Resource skips and printed `SKIPPED` guards supply no evidence.
These package runs covered synthetic checks. See [timing smoke and full caveats](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/consumer-audit.md#L117-L174).
