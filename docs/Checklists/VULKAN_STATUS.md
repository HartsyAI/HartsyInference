# Vulkan evidence

[Parity index](PARITY_VERIFICATION.md)

Only NVIDIA hardware is represented. A completed command establishes output availability.
A host fallback can make an unsupported operation work slowly. Compare
[measurements](../../benchmarks/scoreboards/VULKAN.md) and [LLM details](../VULKAN_MOE_PLAN.md)
before claiming performance or equivalence.

| Path | Observed scope and limits |
|---|---|
| Image | SD1.5 512², SDXL 768² batch-2 CFG, Krea2 Turbo FP8 1024² completed four steps. SDXL diverges from CUDA as steps increase. |
| Text | Llama-3.2-1B Q8_0 and Qwen2.5-0.5B Q4_K_M matched CPU for 128 greedy tokens. Qwen3-4B and gpt2-medium Q4_K_M matched CUDA for 128. |
| MoE | Granite-3.0-1B-A400M Q4_K_M matched CPU over 128 greedy tokens. OLMoE-1B-7B Q4_K_M matched about 100 words. RTX 3060 graph replay ran on both. |
| [MOSS-VL](MODEL_STATUS_LLM.md) | Vulkan runs. Catalog validation pending. |
| [MovieRoll](Parity/MovieRoll.md) | 4090, 2026-12-05. F16 copy generated output but missed the CUDA bound. Released F32 exceeds 24 GB and is refused. |
| [FastFrames S](Parity/FastFrames.md) | 3060, 2026-11-27. Passed 0.04 latent and 0.10 pixel limits on a two-latent-frame reference of unknown provenance. |
| [LongCat Avatar 1.6](Parity/LongCat.md) | Block 0 only, 3060, relative RMS 4.3e-4 against CPU. Full runs need more memory or streaming. |
| Other video | Wan 2.2 5B lacked the text encoder in the smoke run. LTX-2 had no local weights. |
| [Vision](Parity/Vision.md) | RT-DETR detected objects. Depth Pro 2 S/B/L/H+ image, joint views and 24-frame video were compared with CPU. See also BiRefNet. |
| [Audio](Parity/Audio.md) | Whisper transcribed a clip. Stable Audio Open 1.0 reached 2.6e-5 relative L2 on stages only. Kim_Vocal_2 and Inworld isolation have real-weight fixture runs. |

## Limits

- SDXL’s reported cross-backend SSIM gap was ~44% at 20 steps. Batched convolution, normalization,
  activation, linear, attention and Euler isolation checks did not reproduce it. CUDA TF32 toggling
  changed SSIM by only 0.0001. Full attention and GEMM precision paths still need isolation.
- DeepSeek-V4.1 shader comparisons with CPU on a 3060 establish primitive coverage only.
  Check [MoE evidence](Parity/MoE.md) for the model path.
- Greedy text graph replay has narrower coverage than eager decode. Check capture eligibility,
  sliding windows, soft-cap, KV dtype and head width before benchmarking. No graph evidence here
  for SSM, CSM or MusicGen.
- No AMD, Intel or Apple/MoltenVK conclusion follows from NVIDIA or llvmpipe tests.
  The cooperative-matrix-1 path without cooperative-matrix-2 also needs a device run.
