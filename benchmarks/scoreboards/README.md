# Historical scoreboards

Use the dated GPU, workload, measurement unit and baseline in each row. Missing results say nothing about
[model support](../../docs/Checklists/MODEL_STATUS.md). The [community runner](../README.md) uses separate suites.

| File | Modality | Baseline compared | GPUs measured |
|---|---|---|---|
| [`IMAGE.md`](IMAGE.md) | Image generation (T2I / edit) | ComfyUI (via SwarmUI API); Python `diffusers` for F-Lite | RTX 4090, RTX 3060 |
| [`VIDEO.md`](VIDEO.md) | Video generation (T2V) | ComfyUI (via SwarmUI API) | RTX 4090 |
| [`AUDIO.md`](AUDIO.md) | TTS / STT / Music / VC / Fx | Model-specific Python reference (`moshi`, `qwen_tts`, etc.) or self-comparison — no shared engine exists for audio | RTX 3060, RTX 4090, some CPU |
| [`LLM.md`](LLM.md) | LLM decode throughput | `llama.cpp` / `llama-cpp-python`, same GGUF quant both sides | RTX 3060 |
| [`VULKAN.md`](VULKAN.md) | Backend comparisons | CUDA / reference, per row | See dated measurements |
| [`ATTENTION.md`](ATTENTION.md) | Attention kernels, per model shape | PyTorch SDPA backends, Comfy Kitchen `int8_attention` | RTX 4090, RTX 3060 |
| [`THREED.md`](THREED.md) | Image → 3D mesh | Python reference (`tsr` for TripoSR, `hy3dgen` for Hunyuan3D-2) | RTX 4090 |

Older source filenames identify the original reports. Some are no longer in this checkout.
Use the linked evidence or search Git history for the filename before citing a result.

Keep new measurements with their date and reproducible source. Distinguish opt-in settings, internal comparisons,
quality checks and same-device external baselines. Update the owning scoreboard and link to it elsewhere.
