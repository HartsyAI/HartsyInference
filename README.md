# HartsyInference

### AI inference in C#, from a quick experiment to a full engine.

Run image, text, video, audio, vision, 3D and other AI models from .NET, a command line, an HTTP API or SwarmUI. Its C# model implementations, custom attention system and GPU backends bring model loading and generation into one engine—without a Python runtime.

[Get started](https://github.com/HartsyAI/HartsyInference#get-started) · [Supported models](https://github.com/HartsyAI/HartsyInference#what-can-it-run) · [Requirements](https://github.com/HartsyAI/HartsyInference#requirements) · [Documentation](https://github.com/HartsyAI/HartsyInference#documentation)

> **Alpha:** Pin an exact package version. Model and backend support vary, and implementation alone does not mean a model has been verified with real weights. Check the [model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) before relying on a particular path.

## How it started

I wanted diffusion and inference to start quickly, especially on cloud GPUs. The Python tools I tried did not start fast enough for what I wanted, while the C++ diffusion apps were slower to update and did not support as many of the models I wanted to play with.

So I started vibe coding an engine for myself. As it began to take shape into something real and usable, I wanted to share it. That meant going back through the generated code by hand: fixing it, cleaning it up, and bringing it to a standard other people could work with.

What started as a diffusion experiment has grown into an engine spanning many kinds of AI models. There is still plenty to build and verify, but you can already use it as a library, from the command line, through an API, or inside SwarmUI.

## Why HartsyInference?

| | |
| --- | --- |
| **One engine, many modalities** | Work with images, text, video, speech, music, vision, 3D and more through typed services. |
| **Native .NET inference** | Run supported checkpoints without managing a Python environment or a separate Python server. |
| **Choose your interface** | Embed the engine in a .NET app, use the CLI or HTTP server, or generate in SwarmUI. |
| **Choose your hardware** | Use CPU, CUDA or Vulkan, subject to the model and backend's supported paths. |
| **Bring your checkpoints** | Load supported safetensors, GGUF and PyTorch checkpoints. |

## Built for inference, from the inside out

HartsyInference is an inference engine as well as a way to run models. The project implements model pipelines and the infrastructure beneath them, so applications can use a single .NET service layer across different kinds of models.

- **Models implemented in C#.** The engine includes model-specific pipelines, preprocessing and generation logic rather than requiring the original Python implementation at runtime. Examples range from [Bernini-R video editing](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Research/BERNINI_R_ARCHITECTURE.md) to [Unlimited-SVG image-to-SVG](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Research/UNLIMITED_SVG_ARCHITECTURE.md) and the [Universal Brain EEG encoder](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Research/UNIVERSAL_BRAIN_ARCHITECTURE.md). Each has its own supported scope and verification record.
- **A custom attention system.** A shared attention contract describes layouts, masking, precision and cache semantics. The planner selects among backend implementations based on the call and each implementation's capabilities. The engine includes specialized CUDA and Vulkan paths alongside a host reference; available features and numerical behavior depend on the path. See the [attention contract](https://github.com/HartsyAI/HartsyInference/blob/main/docs/ATTENTION_CONTRACT.md) and [support and gaps](https://github.com/HartsyAI/HartsyInference/blob/main/docs/ATTENTION_SUPPORT.md).
- **Backends built around shared operations.** Model code targets `IBackend`; CPU, CUDA and Vulkan implement the compute paths. CUDA loads PTX and Vulkan loads SPIR-V, with native driver and vendor-library calls where appropriate. Shared tensor operations and diffusion schedulers give model implementations common building blocks.
- **An engine that manages the whole request.** Model resolution, loading, caching, placement and generation live in the engine rather than being reimplemented in every consumer. Supported placement options include splitting work across GPUs; availability varies by model and configuration. See [multi-GPU configuration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md).

<details>
<summary><strong>How do we check the work?</strong></summary>

The project records model status separately from numerical evidence: running a model, comparing a component with a reference, and verifying an end-to-end result are different milestones. Explore [model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md), [parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md), and the [attention evidence program](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/attention/README.md) for the details and limits of each claim.

</details>
## Get started

### Generate in SwarmUI

Want a graphical interface? The [SwarmUI backend extension](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend) runs the engine inside SwarmUI, with its familiar model picker, prompts, previews and history.

1. [Install the extension](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/main/docs/guides/01-Install.md) and restart SwarmUI.
2. Open **Server → Backends**, enable **Show Advanced**, and add **HartsyInference (Pure C# Inference)**.
3. Add a supported checkpoint to its model folder, refresh the model list, and generate.

![SwarmUI generation controls with the HartsyInference backend](https://raw.githubusercontent.com/HartsyAI/SwarmUI-HartsyInference-Backend/main/Assets/readme/dany-generating.png)

*SwarmUI's generation controls. See the [first-generation tutorial](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/main/docs/guides/02-First-Generation.md) for the complete walkthrough.*

### Use it from .NET

Install the meta-package in a .NET project:

```bash
dotnet add package HartsyInference --prerelease
```

Then provide a local SDXL checkpoint and generate an image:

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

Replace the checkpoint path with your own. See [host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) for the engine's other services.

<details>
<summary><strong>Run an image from the command line</strong></summary>

With the .NET 10 SDK and a local SDXL checkpoint, run this from the repository root:

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- \
  image "a castle on a mountain at sunset" --model-path sdxl.safetensors -b cuda
```

Replace the checkpoint path and choose the backend for your machine. Run the CLI with `--help` to explore commands and options.

</details>

<details>
<summary><strong>Start the HTTP server</strong></summary>

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.API
```

The server offers native and OpenAI-compatible endpoints. See [deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md), [server options](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.API/HartsyInferenceServerOptions.cs), and the [endpoint implementations](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.API/Endpoints). The HTTP text path does not currently expose the LLM package's continuous-batching scheduler.

</details>

## What can it run?

| Area | Examples of tasks |
| --- | --- |
| **Images and video** | Image generation and editing, video generation and editing |
| **Text and vision** | Text generation, vision-language models, detection, segmentation and embeddings |
| **Speech and audio** | Speech, transcription, voice conversion, music and effects |
| **3D and beyond** | Meshes, world models, signals and live music |

Support differs by model, checkpoint and backend. Start with the [supported model catalog](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md), then check [model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) and [parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md) for the path you plan to use.

<details>
<summary><strong>Model defaults and recipes</strong></summary>

Image and video recipes provide model-specific defaults. The API exposes them through `GET /v1/native/recipes` and `POST /v1/native/recipes/describe` without loading weights. See the [recipe registries](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.Engine/Recipes).

</details>

## Requirements

| Component | What you need |
| --- | --- |
| **.NET** | Libraries target .NET 8 and .NET 10. Building and testing uses the .NET 10 SDK. |
| **CPU** | No GPU dependency. |
| **CUDA** | An NVIDIA GPU, compatible driver and CUDA userspace libraries. The shipped baseline targets sm_80; use Ampere or newer for CUDA runs. The CUDA Toolkit is not required. |
| **Vulkan** | A compatible runtime and the features queried by the backend. AMD and Intel hardware validation remains open. |
| **Video** | [FFmpeg tools](docs/SETTINGS.md#video-tools) for video input and output. Windows x64 hosts can opt in to automatic installation. |

The CUDA backend can download cuBLAS and cuDNN redistributables when needed. Configure their locations and automatic downloads in [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md). For multiple devices, see [multi-GPU configuration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md).

On Linux x86-64, bake driver-compatible libraries into ephemeral GPU images to avoid downloading them on every cold start. The default CUDA 12 and 13 builds can use NVIDIA's SHA-256 pinned wheels from files.pythonhosted.org when tar cannot unpack XZ. .NET extracts the libraries directly without installing Python. For custom tar.xz archives, install tar and xz-utils or configure a preinstalled library directory.

## Community benchmarks

[![Reviewed community benchmark results](https://raw.githubusercontent.com/HartsyAI/HartsyInference/main/benchmarks/generated/overview.svg)](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md)

The [benchmark guide](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) explains how to run and submit frozen workloads. The [explorer](https://hartsyai.github.io/HartsyInference/) compares accepted runs on matching workloads.

## Documentation

| Looking for | Start here |
| --- | --- |
| **Using the engine** | [Host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) · [Settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md) · [Deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md) |
| **Models and evidence** | [Supported models](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md) · [Model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) · [Parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md) |
| **Help and contributing** | [Troubleshooting](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/TROUBLESHOOTING.md) · [Contributing](https://github.com/HartsyAI/HartsyInference/blob/main/CONTRIBUTING.md) · [Documentation map](https://github.com/HartsyAI/HartsyInference/blob/main/docs/README.md) |

## License

The code and packages are [MIT licensed](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE). Model weights retain their publishers' licenses, which may restrict commercial use, hosting or redistribution and may require attribution. Check the license for each checkpoint before use.
