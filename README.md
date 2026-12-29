# HartsyInference

Run models from .NET, the CLI, HTTP or SwarmUI. The C# engine handles loading, placement,
caching and generation on CPU, CUDA and Vulkan. Inference runs without Python.

**Alpha.** Pin the package version you test. Check the
[model catalog](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md) for availability and
[model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) for checkpoint and backend limits.

## Get started

### Use it from .NET

Install the package and supply a local SDXL checkpoint.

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
and restart SwarmUI. Under **Server → Backends**, enable **Show Advanced** and add **HartsyInference (Pure C# Inference)**.
Place a supported checkpoint in its model folder and refresh the list.
[Generate your first image](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/main/docs/guides/02-First-Generation.md).

![SwarmUI generation controls with the HartsyInference backend](https://raw.githubusercontent.com/HartsyAI/SwarmUI-HartsyInference-Backend/main/Assets/readme/dany-generating.png)

## What can it run?

Image and video generation and editing, text and vision-language models, detection, segmentation,
speech, music, 3D and interactive worlds. Supported formats include safetensors, GGUF and selected PyTorch checkpoints.
Use `GET /v1/native/recipes` or `POST /v1/native/recipes/describe` for model defaults without loading weights.
[Parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md) distinguishes component comparisons from full runs.

## Requirements

- Libraries target .NET 8 and .NET 10. CPU inference needs no GPU.
- CUDA needs a compatible NVIDIA GPU, driver and userspace libraries. Use Ampere or newer for the full baseline.
  Package users need no CUDA compiler. For source builds, see [kernel setup](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.Cuda/Kernels/README.md).
- Vulkan requires runtime and device support for the selected operations. Check [tested paths](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/VULKAN_STATUS.md).
- Video I/O uses [FFmpeg](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md#video-tools).

Configure library downloads in [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md).
On ephemeral Linux x64 hosts, preinstall compatible cuBLAS and cuDNN to avoid repeated downloads.
Custom tar.xz archives require tar and xz. See [multiple GPUs](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md) for placement.

## Community benchmarks

[![Reviewed community benchmark results](https://raw.githubusercontent.com/HartsyAI/HartsyInference/main/benchmarks/generated/overview.svg)](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md)

The [benchmark guide](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) explains how to run and submit frozen workloads. The [explorer](https://hartsyai.github.io/HartsyInference/) compares accepted runs on matching workloads.

## Documentation

[Documentation map](https://github.com/HartsyAI/HartsyInference/blob/main/docs/README.md) · [Troubleshooting](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/TROUBLESHOOTING.md) · [Contributing](https://github.com/HartsyAI/HartsyInference/blob/main/CONTRIBUTING.md)

## License

The code and packages are [MIT licensed](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE). Model weights retain their publishers' licenses, which may restrict commercial use, hosting or redistribution and may require attribution. Check the license for each checkpoint before use.
