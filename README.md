# HartsyInference

[![.NET 10 SDK](https://img.shields.io/badge/SDK-.NET_10-512BD4?logo=dotnet)](https://dotnet.microsoft.com/)
[![C#](https://img.shields.io/badge/engine-C%23-239120)](https://github.com/HartsyAI/HartsyInference/tree/main/src/)
[![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia)](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Cuda/Kernels/README.md)
[![Vulkan](https://img.shields.io/badge/GPU-Vulkan-AC162C?logo=vulkan)](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/VULKAN_STATUS.md)
[![FFmpeg](https://img.shields.io/badge/media-FFmpeg-007808?logo=ffmpeg)](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md#video-tools)
[![NuGet](https://img.shields.io/nuget/vpre/HartsyInference)](https://www.nuget.org/packages/HartsyInference)
[![MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE)

## Why I built this

I'm a C# developer. I started building HartsyInference because the Python inference engines I was using took too long to start and were awkward to integrate into my C# applications. The C++ alternatives didn't cover all the models I wanted, and support for new releases could take longer than I wanted to wait.

At first, I was just vibe coding something for myself. Then it started working well enough that I thought it might be useful to other people. That changed the goal. I'm now working through the rough edges, removing the slop and turning a personal experiment into a project people can understand, test and build on.

That work is ongoing. HartsyInference is still **alpha**, with a broad model catalog and uneven validation across models and devices. This README distinguishes working integrations, catalog entries and verification evidence so you can judge whether it fits your application.

## What it does

HartsyInference loads and runs AI models through C# services, a command line, an HTTP API and SwarmUI. The engine owns model resolution, loading, caching, device placement and generation.

The current GPU backends are **CUDA and Vulkan**. A CPU backend also provides execution and reference implementations. More GPU backends are planned. Backend coverage varies by model and operation.

- **Many kinds of models in one engine.** Images, video, language and vision-language, speech, music, transcription, voice conversion, audio effects, vision, restoration, 3D, interactive worlds, embeddings, decision models and neural signals.
- **An attention system built for different model architectures.** A shared contract describes masks, positions, layouts, precision and cache semantics. Backend planners select compatible implementations, including dense, fused, grouped-query and model-specific sparse paths. See the [attention contract](https://github.com/HartsyAI/HartsyInference/blob/main/docs/ATTENTION_CONTRACT.md), [coverage requirements](https://github.com/HartsyAI/HartsyInference/blob/main/docs/ATTENTION_SUPPORT.md) and [compatibility guide](https://github.com/HartsyAI/HartsyInference/blob/main/docs/ATTENTION_COMPATIBILITY.md).
- **Custom GPU kernels and vendor acceleration.** The repository contains CUDA kernels and Vulkan shaders for tensor operations, attention, quantized matrix operations, image processing and model-specific workloads. CUDA also uses NVIDIA libraries such as cuBLAS and cuDNN. [CUDA packaging](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Cuda/Kernels/README.md) and [backend operations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/BACKEND_OPS.md) describe the boundary.
- **Checkpoint and adapter tools.** Load supported safetensors, GGUF and selected PyTorch checkpoint layouts. ModelAssets supplies quantization codecs, checkpoint conversion, tokenizers and LoRA handling. Supported formats and adapter combinations depend on the model path. See [host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) and [model guidance](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md).
- **Control over memory and execution.** Weight residency, streaming, quantized formats, KV caches, CUDA graphs and multiple GPU placement are available on compatible paths. See [memory and settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md), [multiple GPUs](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md) and [LLM execution](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HETEROGENEOUS_EXECUTION.md).
- **One service contract for applications and hosts.** Native and OpenAI-compatible HTTP routes sit on the engine services. Model recipes expose defaults without loading weights. Hosts can query `GET /v1/native/recipes` and `POST /v1/native/recipes/describe`.
- **Inference without a Python runtime.** Model execution lives in C#. Native GPU libraries and optional media tools still have their own requirements. Python is used in source build tooling and offline reference tests.

The project aims to reduce integration friction and startup overhead. Performance depends on the checkpoint, precision, hardware, memory and workload. Use the [reviewed benchmarks](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) and [parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md) for measured comparisons.

## Get started

### Use it from .NET

Install the package and supply a local SDXL checkpoint. Libraries target .NET 8 and .NET 10. Use the .NET 10 SDK to build this repository, and keep the package version you have tested for your application.

```bash
dotnet add package HartsyInference --prerelease
```

```csharp
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

using InferenceEngine engine = new("cuda");
ImageResult image = await engine.Images.GenerateAsync(
    new ModelSpec
    {
        Requested = "sdxl",
        Modality = Modality.Image,
        LocalPath = "sdxl.safetensors"
    },
    new ImageRequest { Prompt = "a castle on a mountain at sunset", Steps = 25 });
// image.Rgb contains image.Width * image.Height * 3 RGB24 bytes.
```

See [host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) for services, model folders and memory policy.

### Run from source

Use the .NET 10 SDK from the repository root. Choose a backend for your hardware.
The first command generates an image. The second starts the HTTP server.

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- \
  image "a castle on a mountain at sunset" --model-path sdxl.safetensors -b cuda

dotnet run -c Release -f net10.0 --project src/HartsyInference.API
```

The API serves [native and OpenAI-compatible endpoints](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.API/Endpoints).
See [deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md) before hosting.

### Generate in SwarmUI

[Install the backend extension](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/main/docs/guides/01-Install.md)
and restart SwarmUI. Under **Server â†’ Backends**, enable **Show Advanced** and add **HartsyInference (Pure C# Inference)**.
Place a supported checkpoint in its model folder and refresh the list.
[Generate your first image](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/main/docs/guides/02-First-Generation.md).

![SwarmUI generation controls with the HartsyInference backend](https://raw.githubusercontent.com/HartsyAI/SwarmUI-HartsyInference-Backend/main/Assets/readme/dany-generating.png)

## Model catalog

The tables below were read from the executable [model catalog](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Engine/Registry/ModelCatalog.cs), including its split catalogs, for this README revision. They contain **308 catalog entries across 16 model types**. Entries include families, individual variants and structural work in progress. This is not a count of independently verified checkpoints.

**Verified** means the catalog records end-to-end reference verification for a listed path. **Pending** means validation remains open. **Structural** means the interfaces exist and implementation may be incomplete. None of these labels promises every checkpoint, feature or backend works. **CLI** indicates whether the catalog marks the entry as drivable from the command line.

Use [model status and evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md), [per-model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) and [Vulkan status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/VULKAN_STATUS.md) before selecting a deployment. To get the catalog for the version you actually run, use `hartsy list`, `hartsy list image --verified`, the .NET `ModelCatalog.All` API or `GET /admin/catalog`. Refresh this snapshot from that API when models change.

### Image generation and editing

<details>
<summary>58 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_IMAGE.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Stable Diffusion 1.5 | `sd15` | Verified | Yes |
| SDXL | `sdxl` | Verified | Yes |
| Flux.1-dev | `flux1` | Verified | Yes |
| Flux.1 Fill [dev] | `flux1-fill` | Pending | No |
| OneReward Fill | `onereward-fill` | Pending | No |
| OneReward Fill (fp8) | `onereward-fill-fp8` | Pending | No |
| Flux.2 | `flux2` | Verified | Yes |
| Flux.2 Klein 4B | `flux2-klein-4b` | Pending | No |
| Flux.2 Klein 9B | `flux2-klein-9b` | Pending | Yes |
| Flux.2 Klein Base 9B | `flux2-klein-base-9b` | Pending | Yes |
| Iris-Z-small | `iris-z-small` | Pending | No |
| Iris-Z-big | `iris-z-big` | Structural | No |
| Open Vision Banana 4B | `open-vision-banana-4b` | Pending | Yes |
| Open Vision Banana 9B | `open-vision-banana-9b` | Pending | No |
| FLUX.3 Klein | `flux3` | Pending | Yes |
| FLUX.3 Klein Base | `flux3-klein-base` | Pending | Yes |
| MiniMax-H3-Image (bf16, LoRA base) | `minimax-h3-image-bf16` | Pending | Yes |
| MiniMax-H3-Image (int8 ConvRot) | `minimax-h3-image` | Pending | Yes |
| MiniMax-H3-Image (w4a8) | `minimax-h3-image-w4a8` | Pending | Yes |
| Fibo 2.0 | `fibo2-dev` | Pending | Yes |
| Fibo 2.0 (int8 ConvRot) | `fibo2-dev-int8` | Pending | Yes |
| Fibo 2.0 Edit Turbo (int8 ConvRot) | `fibo2-edit-turbo-int8` | Pending | Yes |
| DreamLite2 Base | `dreamlite2-base` | Pending | Yes |
| DreamLite2 Mobile | `dreamlite2-mobile` | Pending | Yes |
| MOSS-Image | `moss-image` | Pending | Yes |
| MOSS-Image SFT | `moss-image-sft` | Pending | Yes |
| MOSS-Image (int8 ConvRot) | `moss-image-int8` | Pending | Yes |
| MOSS-Image SFT (int8 ConvRot) | `moss-image-sft-int8` | Pending | Yes |
| Ovis-Image (T2I) | `ovis-image` | Pending | Yes |
| Chroma | `chroma` | Verified | Yes |
| Chroma Radiance | `chroma-radiance` | Verified | No |
| Stable Diffusion 3 | `sd3` | Verified | Yes |
| Qwen-Image 2.1 | `qwen-image-2.1` | Verified | Yes |
| Qwen-Image 2.1 Turbo | `qwen-image-2.1-turbo` | Pending | No |
| Qwen-Image | `qwen-image` | Verified | Yes |
| Qwen-Image-Layered | `qwen-image-layered` | Pending | No |
| Hunyuan Image 2.1 | `hunyuan-image` | Verified | Yes |
| HiDream i1 | `hidream` | Verified | Yes |
| AuraFlow | `auraflow` | Verified | Yes |
| Lumina 2.0 | `lumina2` | Verified | Yes |
| ERNIE-Image | `ernie-image` | Verified | Yes |
| Kandinsky 5 | `kandinsky5` | Verified | Yes |
| OmniGen 2 | `omnigen2` | Verified | Yes |
| Ideogram 4 | `ideogram4` | Verified | Yes |
| Ideogram 4.6 dev | `ideogram4.6-dev` | Pending | Yes |
| F-Lite | `f-lite` | Verified | Yes |
| Lance (Image) | `lance-image` | Verified | Yes |
| Ming-Image 0.2 Design | `ming-image` | Structural | No |
| Z-Image Turbo | `zimage` | Verified | Yes |
| Anima | `anima` | Verified | Yes |
| Zeta-Chroma | `zeta-chroma` | Verified | Yes |
| Boogu Image | `boogu` | Verified | Yes |
| Lens · Lens-Turbo | `lens` | Verified | Yes |
| Krea 2 Turbo | `krea2` | Verified | Yes |
| Mage-Flow (T2I) | `mage-flow` | Pending | Yes |
| LongCat-Image (T2I) | `longcat-image` | Pending | Yes |
| LongCat-Image-Edit | `longcat-image-edit` | Pending | Yes |
| LongCat-Image-Edit-Turbo | `longcat-image-edit-turbo` | Pending | Yes |

</details>

### Video generation and editing

<details>
<summary>30 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VIDEO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| LTX-Video | `ltx-video` | Pending | Yes |
| Wan 2.2 (T2V + I2V) | `wan` | Pending | Yes |
| Wan 2.2 T2V A14B | `wan-22-t2v-a14b` | Pending | No |
| Wan 2.2 I2V A14B | `wan-22-i2v-a14b` | Pending | No |
| Bernini-R 1.3B (video generation and editing) | `bernini-r-1.3b` | Pending | Yes |
| Bernini-R A14B (video generation and editing) | `bernini-r-a14b` | Pending | Yes |
| Lance (Video, T2V) | `lance-video` | Pending | Yes |
| Kandinsky 5 Video | `kandinsky5-video` | Pending | Yes |
| MovieRoll (distilled T2V) | `movieroll` | Pending | Yes |
| HunyuanVideo 13B (T2V) | `hunyuan-video` | Pending | Yes |
| FastFrames S (1.3B, text-to-video) | `fastframes-s` | Pending | Yes |
| PixVid 1.3B 480p (text-to-video) | `pixvid-t2v-1p3b-480p` | Pending | Yes |
| PixVid 14B 480p (text-to-video) | `pixvid-t2v-14b-480p` | Pending | Yes |
| PixVid 14B 960p (text-to-video) | `pixvid-t2v-14b-960p` | Pending | Yes |
| FastFrames L (14B, text-to-video) | `fastframes-l` | Pending | Yes |
| LongCat-Video (text and image to video) | `longcat-video` | Pending | Yes |
| LongCat-Video distilled (text and image to video, 16 steps) | `longcat-video-distilled` | Pending | Yes |
| LongCat-Video-Avatar 1.5 (speech and image to video, consent required) | `longcat-avatar` | Pending | Yes |
| LongCat-Video-Avatar 1.5 INT8 (speech and image to video, consent required) | `longcat-avatar-int8` | Pending | Yes |
| LongCat-Video-Avatar 1.6 INT8 (speech and image to video, consent required) | `longcat-avatar-1.6` | Pending | Yes |
| LongCat-Video-Avatar 1.6 BF16 (speech and image to video, consent required) | `longcat-avatar-1.6-bf16` | Pending | Yes |
| LTX-2.3 (22B, video + audio) | `ltx-2` | Pending | Yes |
| LTX-2.5 (22B dev, video + audio) | `ltx-2.5` | Pending | Yes |
| LTX-2.5 (22B distilled: 8-step + x2 upsample + 3-step refine) | `ltx-2.5-distilled` | Pending | Yes |
| Cosmos-Predict1 5B Video2World | `cosmos-predict1-5b-v2w` | Pending | No |
| Cosmos-Predict1 13B Video2World | `cosmos-predict1-13b-v2w` | Pending | No |
| MiniMax-H3 (omni, video + stereo audio) | `minimax-h3` | Pending | Yes |
| Duo 1.0 distill (full-duplex audio-video, 4 steps) | `duo-v1-distill` | Pending | Yes |
| Duo 1.0 causal base (full-duplex audio-video, 50 steps) | `duo-v1-causal` | Pending | Yes |
| Duo 1.2 causal base (full-duplex audio-video, 50 steps) | `duo-v1-2-causal` | Pending | Yes |

</details>

### Language and vision-language

<details>
<summary>59 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_LLM.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Qwen2.5 (0.5B → 7B) | `qwen2` | Verified | Yes |
| Qwen3 (0.6B → 7B) | `qwen3` | Verified | Yes |
| Nemotron Dory 1.0 (4B looped) | `dory` | Pending | Yes |
| Kolibri-1 (78B MoE) | `kolibri1` | Pending | Yes |
| Llama-3.x | `llama3` | Verified | Yes |
| Mistral (dense) | `mistral` | Verified | Yes |
| Quantized GGUF (Q4/Q8) | `gguf` | Verified | Yes |
| LFM3 (1.7B, conv + attention hybrid) | `lfm3` | Pending | No |
| Nanbeige4.3 (33B, dense Llama) | `nanbeige43` | Pending | Yes |
| Nanbeige4.3 (3B, looped Llama stack) | `nanbeige43-3b` | Pending | Yes |
| Nanbeige4.3 (3B, looped Llama stack, Q4_K_M) | `nanbeige43-3b-q4km` | Pending | Yes |
| Nanbeige4.3 (3B, looped Llama stack, safetensors) | `nanbeige43-3b-safetensors` | Pending | No |
| Spark-X2.6 (4B, gated attention) | `spark-x2.6` | Pending | No |
| Flint (40B-A2.5B, coding MoE) | `flint` | Pending | No |
| FLUX.3 Klein prompt upsampler | `flux3-klein-upsampler` | Pending | No |
| Qwen3.5-VL (0.8B, dense hybrid) | `qwen35` | Verified | Yes |
| Qwen3.5-VL-MoE (35B-A3B) | `qwen35moe` | Pending | Yes |
| Qwen4-35B-A3B (Q4_K_M) | `qwen4exp` | Pending | Yes |
| Cloudflare Clef | `clef` | Pending | Yes |
| SenseNova-Loop-9B (looped Qwen3.5 + mHC, text and image) | `sensenova-loop-9b` | Pending | Yes |
| Gemma 2 / Gemma 3 (text) | `gemma` | Verified | Yes |
| Phi-3 / Phi-3.5-mini / Phi-4-mini | `phi` | Verified | Yes |
| StableLM-2 (1.6B) | `stablelm2` | Verified | Yes |
| Granite-3 | `granite3` | Verified | Yes |
| Cohere Command-R | `command-r` | Structural | Yes |
| OLMoE (1B-7B-0924) | `olmoe` | Verified | Yes |
| Granite-MoE | `granite-moe` | Verified | Yes |
| Gemma-4 (E2B/E4B mobile) | `gemma4` | Verified | Yes |
| Mixtral 8x7B | `mixtral` | Structural | Yes |
| Qwen3-MoE (30B-A3B / 235B) | `qwen3-moe` | Structural | Yes |
| DeepSeek-V2-Lite | `deepseek-v2-lite` | Structural | Yes |
| DeepSeek-V3 (671B) / Kimi-K2 (1T) | `deepseek-v3` | Structural | Yes |
| GPT-OSS (20B / 120B) | `gpt-oss` | Structural | Yes |
| Gemma-4 (31B-dense / 26B-A4B-MoE) | `gemma4-moe` | Structural | Yes |
| Llama-3.2-Vision-11B (mllama) | `llama32-vision` | Structural | Yes |
| Gemma-3-4B-vision | `gemma3-vision` | Structural | Yes |
| SmolVLM2-2.2B | `smolvlm2` | Verified | Yes |
| LLaVA-1.5-7B | `llava15` | Verified | Yes |
| LLaVA-NeXT (1.6) Vicuna-7B | `llava16` | Verified | Yes |
| Qwen2.5-VL (3B / 7B) | `qwen25-vl` | Verified | Yes |
| Mamba-1 / Mamba-2, Falcon-Mamba | `mamba` | Verified | Yes |
| RWKV-6 / RWKV-7 | `rwkv` | Structural | Yes |
| T5 / FLAN-T5 | `t5` | Structural | No |
| GLM-4 | `glm4` | Structural | Yes |
| GPT-2 / BLOOM / GPT-NeoX | `gpt2` | Verified | Yes |
| StarCoder2 | `starcoder2` | Verified | Yes |
| DeepSeek-V4.1-Flash | `deepseek-v4.1-flash` | Structural | No |
| ERNIE-5.5-Flash-Base | `ernie-5.5-flash-base` | Structural | No |
| Hy4 Flash | `hy4-flash` | Structural | No |
| Hy4 Flash FP8 | `hy4-flash-fp8` | Structural | No |
| Hy4 Flash Base | `hy4-flash-base` | Structural | No |
| Hy4.1 Flash | `hy4.1-flash` | Structural | No |
| Hy4.1 Flash INT4 | `hy4.1-flash-int4` | Structural | No |
| Maxwell-V1.0-Flash | `maxwell-v1-flash` | Pending | Yes |
| Kimi K3.1 Pro | `kimi-k3.1-pro` | Structural | No |
| Ergo (MXFP4) | `ergo` | Structural | No |
| Sage S2.1 Flash | `sage-s2.1-flash` | Structural | No |
| MOSS-VL-Realtime (11B) | `moss-vl-realtime` | Pending | Yes |
| Unlimited-SVG (3B, image to SVG) | `unlimited-svg` | Pending | Yes |

</details>

### Speech synthesis

<details>
<summary>30 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Piper (en_US-lessac-medium, …) | `piper` | Verified | Yes |
| Kokoro-82M | `kokoro` | Verified | Yes |
| Bark | `bark` | Verified | Yes |
| StyleTTS2 | `styletts2` | Verified | Yes |
| Spark-TTS | `sparktts` | Verified | Yes |
| CosyVoice 2 | `cosyvoice` | Verified | Yes |
| VibeVoice | `vibevoice` | Verified | Yes |
| VibeVoice-Realtime-0.5B | `vibevoice:realtime` | Verified | Yes |
| Fish-Speech 1.5 | `fishspeech` | Verified | Yes |
| Fish Audio S2 Pro | `fishaudio` | Pending | Yes |
| Fish Audio Drama 3 | `fishaudio-drama3` | Pending | Yes |
| Haru-4B | `haru` | Pending | Yes |
| Haru-122B A10B Preview | `haru-122b` | Pending | Yes |
| Breeze TTS 2 | `breeze` | Structural | Yes |
| F5-TTS | `f5` | Verified | Yes |
| AuK / AuK-Flash | `auk` | Structural | Yes |
| IndexTTS-1.5 | `indextts` | Structural | Yes |
| IndexTTS-2.5 / IndexTTS-2.0 | `indextts2` | Structural | Yes |
| Dia-1.6B (0626) | `dia` | Verified | Yes |
| Orpheus | `orpheus` | Verified | Yes |
| CSM-1B (Sesame) | `csm` | Verified | Yes |
| NeuTTS Air | `neutts` | Verified | Yes |
| Qwen3-TTS | `qwen3tts` | Verified | Yes |
| Chatterbox | `chatterbox` | Verified | Yes |
| Kyutai TTS (1.6B en/fr) | `kyutaitts` | Verified | Yes |
| MeloTTS (English-v3) | `melotts` | Verified | Yes |
| PocketTTS | `pockettts` | Verified | Yes |
| Zonos-v0.1 | `zonos` | Verified | Yes |
| GPT-SoVITS v2 | `gptsovits` | Verified | Yes |
| ZipVoice | `zipvoice` | Verified | Yes |

</details>

### Speech recognition and transcription

<details>
<summary>9 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Whisper (tiny → large-v3) | `whisper` | Verified | Yes |
| SheetSage2 (audio → score) | `sheetsage2` | Verified | Yes |
| Moonshine | `moonshine` | Verified | Yes |
| Cohere Transcribe 2 (2B) | `coheretranscribe` | Verified | Yes |
| Cohere Transcribe 2 nano | `coheretranscribenano` | Pending | Yes |
| distil-whisper | `distilwhisper` | Verified | Yes |
| Moonshine (2nd-gen streaming) | `moonshinestreaming` | Verified | Yes |
| Kyutai STT (1B / 2.6B) | `kyutaistt` | Verified | Yes |
| Whisper Streaming (LocalAgreement-2) | `whisperstreaming` | Verified | Yes |

</details>

### Music generation

<details>
<summary>13 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| MusicGen | `musicgen` | Verified | Yes |
| AudioGen | `audiogen` | Verified | Yes |
| ACE-Step | `acestep` | Verified | Yes |
| YuE | `yue` | Verified | Yes |
| Stable Audio Open Small | `stableaudio` | Pending | Yes |
| Stable Audio Open 1.0 | `stable-audio-open-1.0` | Verified | Yes |
| ControlFoley (text-to-audio) | `controlfoley` | Structural | Yes |
| HeartMuLa (oss-3B) | `heartmula` | Verified | Yes |
| MiniMax Music 3 | `minimaxmusic3` | Verified | Yes |
| GroovaMusic Producer (academic research only) | `groovamusic` | Pending | Yes |
| YuE2 | `yue2` | Verified | Yes |
| YuE2 legacy VAE decoder (CC BY-NC 4.0) | `yue2-vae-legacy` | Verified | No |
| ACE Music V1 Flash | `acemusicflash` | Verified | Yes |

</details>

### Live music

<details>
<summary>1 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Magenta RealTime 3 (live text-to-music with style changes while it plays; CC-BY-4.0, credit Google) | `magenta-rt3` | Pending | Yes |

</details>

### Voice conversion

<details>
<summary>2 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| OpenVoice V2 | `openvoice` | Verified | Yes |
| RVC v2 | `rvc` | Verified | Yes |

</details>

### Audio effects and separation

<details>
<summary>6 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Resemble-Enhance | `resemble-enhance` | Pending | No |
| DeFormer (12 stems) | `deformer` | Verified | Yes |
| Demucs (htdemucs) | `demucs` | Verified | Yes |
| Kim_Vocal_2 (vocal separator) | `kim-vocal-2` | Verified | Yes |
| Inworld Voice Isolator (offline) | `voice-isolator` | Pending | Yes |
| Inworld Voice Isolator (realtime) | `voice-isolator-realtime` | Pending | Yes |

</details>

### Vision, detection, segmentation and depth

<details>
<summary>52 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VISION.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| CLIP ViT-L/14 | `clip` | Verified | Yes |
| SigLIP (base, patch16-224) | `siglip` | Verified | Yes |
| DINOv2 (small) | `dinov2` | Verified | Yes |
| DINOv3 ViT-L/16 (pretrain) | `dinov3-vitl16` | Pending | Yes |
| YOLO8 (n → xl) | `yolo8` | Pending | No |
| YOLO11 (n → xl) | `yolo11` | Pending | No |
| RT-DETR (r18vd) | `rtdetr` | Verified | Yes |
| Grounding DINO (tiny) | `grounding-dino` | Verified | Yes |
| ClipSeg (rd64-refined) | `clipseg` | Verified | Yes |
| SAM 2 (hiera-tiny) | `sam` | Verified | Yes |
| SAM 3 (text-grounded) | `sam3` | Structural | Yes |
| YOLOv8-Face + landmarks | `yolov8-face` | Pending | No |
| ArcFace (IR-50, w600k_r50) | `arcface` | Pending | No |
| Depth-Anything-V2 (small) | `depth-anything` | Verified | Yes |
| Depth Pro 2 S (metric depth, research-only weights) | `depthpro2-s` | Verified | Yes |
| Depth Pro 2 B (metric depth, research-only weights) | `depthpro2-b` | Verified | Yes |
| Depth Pro 2 L (metric depth, research-only weights) | `depthpro2-l` | Verified | Yes |
| Depth Pro 2 H+ (metric depth, research-only weights) | `depthpro2-h` | Verified | Yes |
| Depth Anything 3 S (any-view relative depth and camera pose) | `da3-s` | Verified | Yes |
| Depth Anything 3 B (any-view relative depth and camera pose) | `da3-b` | Pending | Yes |
| Depth Anything 3 Mono Large (single-image relative depth and sky mask) | `da3-mono-l` | Verified | Yes |
| Depth Anything 3 Metric Large (single-image metric depth with a focal length, and sky mask) | `da3-metric-l` | Verified | Yes |
| HED (ControlNetHED soft-edge) | `hed` | Verified | Yes |
| Lineart (sk_model realistic + sk_model2 coarse) | `lineart` | Verified | Yes |
| NormalBAE (scannet NNET surface normals) | `normalbae` | Verified | Yes |
| UperNet-Seg (ADE20K, ConvNeXt-Small) | `upernet-seg` | Verified | Yes |
| RMBG-1.4 (BriaRMBG / ISNet background removal) | `rmbg` | Verified | Yes |
| BiRefNet-matting (general foreground matting), Swin-L | `birefnet-matting` | Verified | Yes |
| BiRefNet (general background removal), Swin-L | `birefnet` | Verified | Yes |
| BiRefNet Lucida (camouflage, glass, text and illustration cutouts), Swin-L | `birefnet-lucida` | Verified | Yes |
| BiRefNet portrait (people), Swin-L | `birefnet-portrait` | Pending | Yes |
| BiRefNet COD (camouflaged objects), Swin-L | `birefnet-cod` | Pending | Yes |
| BiRefNet DIS5K (fine structures), Swin-L | `birefnet-dis5k` | Pending | Yes |
| BiRefNet HRSOD (main subject of high-resolution photos), Swin-L | `birefnet-hrsod` | Pending | Yes |
| BiRefNet legacy (general, trained without portraits), Swin-L | `birefnet-legacy` | Pending | Yes |
| BiRefNet 512 (general, faster, lower resolution), Swin-L | `birefnet-512` | Verified | Yes |
| BiRefNet HR (general, 2048 px), Swin-L | `birefnet-hr` | Verified | Yes |
| BiRefNet HR matting (2048 px), Swin-L | `birefnet-hr-matting` | Pending | Yes |
| BiRefNet dynamic (general, at the image's own size), Swin-L | `birefnet-dynamic` | Verified | Yes |
| BiRefNet dynamic matting (at the image's own size), Swin-L | `birefnet-dynamic-matting` | Pending | Yes |
| BiRefNet lite (general, small), Swin-T | `birefnet-lite` | Verified | Yes |
| BiRefNet lite matting (small), Swin-T | `birefnet-lite-matting` | Pending | Yes |
| BiRefNet lite 2K (general, small, 2560 x 1440), Swin-T | `birefnet-lite-2k` | Verified | Yes |
| BiRefNet-v2 DIS5K (general, hair and thin structures), DINOv3 ViT-L/16 | `birefnet-v2-dis5k` | Verified | Yes |
| BiRefNet-v2 lite DIS5K (general, small), DINOv3 ViT-S+/16 | `birefnet-v2-lite-dis5k` | Verified | Yes |
| BiRefNet-v2 COD (camouflaged objects), DINOv3 ViT-L/16 | `birefnet-v2-cod` | Pending | Yes |
| BiRefNet-v2 HRSOD (main subject of high-resolution photos), DINOv3 ViT-L/16 | `birefnet-v2-hrsod` | Pending | Yes |
| Bria RMBG 3.0 (background removal) | `rmbg3` | Pending | Yes |
| Bria RMBG 3.0 (int8 ConvRot) | `rmbg3-int8` | Pending | Yes |
| Real-ESRGAN x4plus (general 4× upscaler) | `real-esrgan-x4plus` | Pending | Yes |
| Real-ESRGAN x2plus (general 2× upscaler) | `real-esrgan-x2plus` | Pending | Yes |
| Real-ESRGAN x4plus anime 6B (4× upscaler for line art / anime) | `real-esrgan-anime6b` | Pending | Yes |

</details>

### Image and video restoration

<details>
<summary>15 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VISION.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| SeedVR2-3B (ByteDance official) | `seedvr2-3b` | Pending | Yes |
| SeedVR2-3B (Comfy-Org fp16 repack) | `seedvr2-3b-comfy` | Pending | Yes |
| SeedVR2-3B (Comfy-Org fp8) | `seedvr2-3b-fp8` | Pending | Yes |
| SeedVR2-3B (Comfy-Org mxfp8) | `seedvr2-3b-mxfp8` | Pending | Yes |
| SeedVR2-3B (Comfy-Org nvfp4) | `seedvr2-3b-nvfp4` | Pending | Yes |
| SeedVR2-3B (numz original fp16) | `seedvr2-3b-numz` | Pending | Yes |
| SeedVR2-7B (Comfy-Org fp16) | `seedvr2-7b` | Pending | Yes |
| SeedVR2-7B (Comfy-Org fp8) | `seedvr2-7b-fp8` | Pending | Yes |
| SeedVR2-7B sharp (Comfy-Org fp16) | `seedvr2-7b-sharp` | Pending | Yes |
| SeedVR2-7B sharp (Comfy-Org fp8) | `seedvr2-7b-sharp-fp8` | Pending | Yes |
| SeedVR2-7B (Comfy-Org mxfp8) | `seedvr2-7b-mxfp8` | Pending | Yes |
| SeedVR2-7B (Comfy-Org nvfp4) | `seedvr2-7b-nvfp4` | Pending | Yes |
| SeedVR2-7B sharp (Comfy-Org mxfp8) | `seedvr2-7b-sharp-mxfp8` | Pending | Yes |
| SeedVR2-7B sharp (Comfy-Org nvfp4) | `seedvr2-7b-sharp-nvfp4` | Pending | Yes |
| SeedVR2-7B (numz original fp16) | `seedvr2-7b-numz` | Pending | Yes |

</details>

### 3D generation, texturing and rigging

<details>
<summary>22 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_3D.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| TripoSR | `triposr` | Structural | Yes |
| Hunyuan3D-2 (Shape) | `hunyuan3d` | Structural | Yes |
| Hunyuan3D-2 Fast | `hunyuan3d-fast` | Structural | Yes |
| Hunyuan3D-2 Turbo + FlashVDM | `hunyuan3d-turbo` | Structural | Yes |
| Hunyuan3D-2mv (multiview) | `hunyuan3d-mv` | Structural | Yes |
| Hunyuan3D-2mini (0.6B) | `hunyuan3d-mini` | Structural | Yes |
| Hunyuan3D-2 Paint (albedo texturing) | `hunyuan3d-paint` | Structural | Yes |
| Hunyuan3D-2.1 Paint (PBR texturing) | `hunyuan3d-paint21` | Structural | Yes |
| Hunyuan3D-Omni (controlled shape generation) | `hunyuan3d-omni` | Structural | Yes |
| Hunyuan3D-Part P3-SAM (part segmentation) | `hunyuan3d-part` | Structural | Yes |
| Hunyuan3D-Part X-Part (part generation) | `hunyuan3d-xpart` | Structural | Yes |
| TRELLIS (image-large) | `trellis` | Structural | Yes |
| CoLa3D (scene decomposition) | `cola3d` | Structural | Yes |
| UniRig (auto-rigging) | `unirig` | Structural | Yes |
| TRELLIS.2 (shape-only image to mesh) | `trellis2` | Structural | Yes |
| Pixal3D (image to mesh, textured with --texture) | `pixal3d` | Structural | Yes |
| Idol (image to Gaussian splats) | `idol` | Structural | Yes |
| Idol-turbo (image to Gaussian splats, 5 steps) | `idol-turbo` | Structural | Yes |
| Budget3D-Idol (image to Gaussian splats at a token budget) | `budget3d-idol` | Structural | Yes |
| Budget3D-Idol-Turbo (image to Gaussian splats, 5 steps at a token budget) | `budget3d-idol-turbo` | Structural | Yes |
| SAM 3D Objects (image + mask to Gaussian splats; SAM License) | `sam3d-objects` | Structural | Yes |
| HairDeck (hair cards from one image) | `hairdeck` | Pending | Yes |

</details>

### Interactive worlds

<details>
<summary>7 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_WORLD.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Hunyuan-GameCraft 1.0 | `hunyuan-gamecraft` | Structural | No |
| Matrix-Game 3.0 | `matrix-game-3` | Structural | No |
| Matrix-Game 2.0 | `matrix-game-2` | Structural | No |
| Oasis-500m | `oasis` | Pending | Yes |
| DIAMOND (Atari-100k) | `diamond` | Pending | Yes |
| SANA-WM (stage 1) | `sana-wm` | Pending | Yes |
| SANA-WM streaming | `sana-wm-streaming` | Pending | Yes |

</details>

### Embeddings

<details>
<summary>1 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_LLM.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Qwen3-Embedding-0.6B | `qwen3-embedding` | Verified | No |

</details>

### Decision models

<details>
<summary>2 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_LLM.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Clef-Flash (typed decisions) | `clef-flash` | Structural | No |
| Nemotron 3.5 Decision 8B NVFP4 (typed decisions; on the CPU it needs about 30 GB of free RAM) | `nemotron-decision-8b` | Structural | No |

</details>

### Neural signals

<details>
<summary>1 catalog entries</summary>

[Status and limitations](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md)

| Model | Catalog ID | Status | CLI |
|---|---|---|---|
| Universal Brain base (EEG encoder; research use, CC-BY-NC-4.0 non-commercial, not a medical device) | `universal-brain-base` | Pending | Yes |

</details>

## Built with HartsyInference

These projects integrate the engine or provide the infrastructure around it. Host features and available models depend on the installed engine version and configuration. Repository links marked private require access.

| Project | How it fits |
|---|---|
| [Hartsy.ai](https://hartsy.ai/) · [HartsyWeb](https://github.com/HartsyAI/HartsyWeb) (private) | The creator marketplace and generation site uses SwarmUI for generation, including the HartsyInference backend. |
| [SwarmUI HartsyInference Backend](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend) | Loads the engine in SwarmUI for supported image and video generation paths. |
| [SwarmUI LLM Assistant](https://github.com/HartsyAI/SwarmUI-LLMAssistant) | Local language models through HartsyInference, alongside other providers. |
| [SwarmUI AudioLab](https://github.com/HartsyAI/SwarmUI-AudioLab) | Speech, music and audio processing through the engine inside SwarmUI. |
| [SwarmUI ThreeD](https://github.com/HartsyAI/SwarmUI-ThreeD) (private) | 3D generation, texturing and rigging through engine services. |
| [SwarmUI Worker Base](https://github.com/HartsyAI/SwarmUI-Worker-Base) | Provider-neutral GPU worker images, including a HartsyInference backend image. |
| [RunPod Worker for SwarmUI](https://github.com/HartsyAI/RunPod-Worker-SwarmUI) | RunPod serverless and pod workers, with a HartsyInference image variant. |
| [Vast Worker for SwarmUI](https://github.com/HartsyAI/Vast-Worker-SwarmUI) | The corresponding worker integration for Vast.ai. |
| [SwarmUI Cloud Backends](https://github.com/HartsyAI/SwarmUI-CloudBackends) | Routes SwarmUI requests to RunPod and Vast.ai cloud workers. |

Other Hartsy SwarmUI extensions cover the surrounding workflow. Each repository documents its own engines and requirements.

[HartsyCore](https://github.com/HartsyAI/SwarmUI-HartsyCore) ·
[Model Browser](https://github.com/HartsyAI/SwarmUI-ModelBrowser) ·
[Workspaces](https://github.com/HartsyAI/SwarmUI-Workspaces) ·
[Comic Book Generator](https://github.com/HartsyAI/SwarmUI-ComicBookGenerator) ·
[Magic Prompt](https://github.com/HartsyAI/SwarmUI-MagicPromptExtension) ·
[Universal Tab](https://github.com/HartsyAI/SwarmUI-UniversalTabExtension) ·
[API Backends](https://github.com/HartsyAI/SwarmUI-API-Backends) ·
[RunPod Serverless Backend](https://github.com/HartsyAI/SwarmUI-Runpod-Serverless-Backend) ·
[Vast.ai Serverless Backend](https://github.com/HartsyAI/SwarmUI-Vast.AI-Serverless-Backend) (private) ·
[SD.cpp Backend](https://github.com/HartsyAI/SwarmUI-SD.cpp-Backend) ·
[Discord Bot Template](https://github.com/HartsyAI/SwarmUI-DiscordBot-Template) (private).

Using HartsyInference in your own project? [Contact us through a GitHub issue](https://github.com/HartsyAI/HartsyInference/issues/new) with a link and a short description to be considered for this list.

## Requirements and dependencies

Use the .NET 10 SDK for source builds. Published libraries target .NET 8 and .NET 10. CUDA needs a compatible NVIDIA GPU, driver and userspace libraries. Package users receive precompiled PTX and do not need a CUDA compiler. Source builds use Python to verify pinned kernel artifacts. Rebuilding kernels has additional [Linux toolchain requirements](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Cuda/Kernels/README.md).

Vulkan needs a compatible driver and device support for the operations your model uses. See [Vulkan coverage](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/VULKAN_STATUS.md). CPU execution is also available, with its own model and format limits.

### External runtime components

| Component | Where it is used |
|---|---|
| .NET and ASP.NET Core | Managed execution and the optional HTTP host. |
| NVIDIA CUDA driver, cuBLAS and cuDNN | CUDA device access, matrix multiplication, convolution and supported fused attention paths. Library discovery and optional downloads are configurable in [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md). |
| NVIDIA NCCL | Optional CUDA collective communication for supported multi-GPU paths. See [multi-GPU setup](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md). |
| NVIDIA NVML and NVTX | GPU memory reporting on supported paths and optional profiling markers. |
| Vulkan loader and GPU driver | Vulkan compute execution. The project supplies its own bindings and shaders. |
| FFmpeg and ffprobe | Optional media probing, decoding and encoding through external executables. See [media setup](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md#video-tools). The optional Windows download is a GPLv3-enabled build with its own license. |
| tar and xz | Required when using custom native-library tar.xz archives. |

### Managed packages and development tools

Exact versions are maintained in [Directory.Packages.props](https://github.com/HartsyAI/HartsyInference/blob/main/Directory.Packages.props). These packages are used by the projects that reference them.

| Package or tool | Purpose |
|---|---|
| [Hartsy.ModelSpec](https://www.nuget.org/packages/Hartsy.ModelSpec) | Hartsy's separate shared model specification package, used by ModelAssets. |
| [Microsoft.ML.Tokenizers](https://www.nuget.org/packages/Microsoft.ML.Tokenizers) | Tokenization utilities used by selected model tokenizers. |
| [Spectre.Console and Spectre.Console.Cli](https://spectreconsole.net/) | CLI rendering, progress and command parsing. |
| Microsoft.AspNetCore.OpenApi and Microsoft.OpenApi | HTTP API schema generation and OpenAPI support. |
| [OpenTelemetry](https://opentelemetry.io/) hosting, ASP.NET instrumentation and Prometheus exporter | Optional HTTP host observability. |
| [Avalonia and Avalonia.Desktop](https://avaloniaui.net/) | The optional interactive world viewer window. |
| Microsoft.NET.Test.Sdk, xUnit, xunit.runner.visualstudio, coverlet.collector and Microsoft.AspNetCore.Mvc.Testing | Test execution, coverage and API integration tests. |
| Microsoft.CodeAnalysis.CSharp and Avalonia.Headless.XUnit | Source analysis tests and headless viewer tests. |
| [BenchmarkDotNet](https://benchmarkdotnet.org/) | Performance measurement in benchmark projects. |
| Microsoft.SourceLink.GitHub | Source links in published build artifacts. |
| Python and upstream reference frameworks | Kernel artifact verification, conversion and offline numerical comparisons. Individual tools declare their additional requirements. |

### Upstream code, algorithms and data

The C# engine includes adaptations of upstream implementations and data. Attribution and licenses live beside the affected files.

- [OpenCV and SciPy](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Core/Imaging/NOTICE) for selected image processing algorithms.
- [MNE-Python and scikit-learn](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Audio/Dsp/Filtering/NOTICE) for selected signal filtering, resampling and scaling routines.
- [Open Vision Banana and Pillow](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Engine/Vision/OpenVisionBanana/NOTICE) for model-specific evaluation data and image handling.
- [NVIDIA FlexiCubes](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.ThreeD/Models/Sam3dObjects/NOTICE) for mesh extraction lookup tables.
- [Cosmos](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Video/Models/Cosmos/NOTICE) has additional model notices.

Model architectures, tokenizer assets and checkpoints also come from their respective publishers. The catalog and [model research](https://github.com/HartsyAI/HartsyInference/tree/main/docs/Research/) identify upstream sources and release-specific requirements. The engine's MIT license does not replace third-party or model licenses.

## Benchmarks, documentation and contributing

[![Reviewed community benchmark results](https://raw.githubusercontent.com/HartsyAI/HartsyInference/main/benchmarks/generated/overview.svg)](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md)

Use the [benchmark guide](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) to submit reproducible measurements and the [explorer](https://hartsyai.github.io/HartsyInference/) to compare accepted runs on matching workloads.

[Documentation map](https://github.com/HartsyAI/HartsyInference/blob/main/docs/README.md) · [Host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) · [Deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md) · [Troubleshooting](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/TROUBLESHOOTING.md) · [Contributing](https://github.com/HartsyAI/HartsyInference/blob/main/CONTRIBUTING.md) · [Open an issue](https://github.com/HartsyAI/HartsyInference/issues/new)

Contributions that improve model coverage, correctness, performance, documentation and real hardware evidence are welcome. Check the model status documents for work still awaiting validation.

## License

HartsyInference code and packages are [MIT licensed](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE), subject to the notices for included third-party material. Model weights retain their publishers' licenses. Check each checkpoint's terms for commercial use, hosting, redistribution and attribution.
