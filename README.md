# HartsyInference

**Run generative and multimodal models from .NET.**

HartsyInference is a C# inference engine for text, images, video, audio, vision, 3D and world models. It loads supported safetensors, GGUF and PyTorch checkpoints and runs them on CPU, CUDA or Vulkan. Inference does not require Python.

[Get started](#get-started) · [Models and support](#models-and-support) · [Backends](#requirements-and-backends) · [Documentation](#documentation)

> **Alpha software:** pin an exact package version. Support varies by model, checkpoint and backend; an implementation is not necessarily verified with real weights. Check [model status](docs/Checklists/MODEL_STATUS.md) before choosing a model.

## Get started

Choose the interface that fits your project:

- **.NET application:** install the `HartsyInference` meta-package and use the engine services.
- **Command line:** run a model directly or manage catalog assets.
- **HTTP:** host native and OpenAI-compatible endpoints.
- **SwarmUI:** use the [HartsyInference backend extension](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend).

### Use the engine

```bash
dotnet add package HartsyInference --prerelease
```

```csharp
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

using InferenceEngine engine = new("cuda");
ImageResult image = await engine.Images.GenerateAsync(
    new ModelSpec { Requested = "sdxl", Modality = Modality.Image, LocalPath = "sdxl.safetensors" },
    new ImageRequest { Prompt = "a castle on a mountain at sunset", Steps = 25 });
// image.Rgb contains image.Width * image.Height * 3 RGB24 bytes.
```

Replace the checkpoint path with a local file. The engine manages model loading, caching, placement and generation. See [host integration](docs/HOST_INTEGRATION.md) for the public entry points.

### Run from source

With the .NET 10 SDK and an SDXL checkpoint available locally:

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- \
  image "a castle on a mountain at sunset" --model-path sdxl.safetensors -b cuda
```

Use `--help` to explore commands and options. Start the HTTP server with:

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.API
```

See [deployment](deploy/README.md), [server options](src/HartsyInference.API/HartsyInferenceServerOptions.cs) and the [endpoint implementations](src/HartsyInference.API/Endpoints). The HTTP text path does not currently expose the LLM package's continuous-batching scheduler.

## Models and support

The engine exposes services for images, text, video, speech, transcription, music, vision, meshes, world models, restoration, voice conversion, effects, embeddings, decisions, signals and live music. Model capabilities and verification vary within each service.

| Find | Reference |
| --- | --- |
| Available model families | [Supported models](docs/SUPPORTED_MODELS.md) |
| Coverage, limitations and real-weight runs | [Model status](docs/Checklists/MODEL_STATUS.md) |
| Numerical comparisons and their scope | [Parity evidence](docs/Checklists/PARITY_VERIFICATION.md) |
| Configuration and defaults | [Settings](docs/SETTINGS.md) · [Recipe registries](src/HartsyInference.Engine/Recipes) |

Image and video recipes provide model-specific defaults. The API exposes them through `GET /v1/native/recipes` and `POST /v1/native/recipes/describe` without loading weights.

## Requirements and backends

Libraries target .NET 8 and .NET 10; building and testing uses the .NET 10 SDK.

- **CPU:** no GPU dependency.
- **CUDA:** an NVIDIA GPU, compatible driver and CUDA userspace libraries. The shipped baseline targets sm_80; use Ampere or newer for CUDA runs. The CUDA Toolkit is not required.
- **Vulkan:** a compatible runtime and the features queried by the backend. AMD and Intel hardware validation remains open.

When needed, the CUDA backend can download cuBLAS and cuDNN redistributables. Their locations and automatic downloads are configurable in [settings](docs/SETTINGS.md). Video input and output require ffmpeg and ffprobe. See [multi-GPU configuration](docs/MULTI_GPU.md) for device placement.

## Community benchmarks

[![Reviewed community benchmark results](benchmarks/generated/overview.svg)](benchmarks/README.md)

The [benchmark guide](benchmarks/README.md) explains how to run and submit frozen workloads. The [explorer](https://hartsyai.github.io/HartsyInference/) compares accepted runs on matching workloads.

## Documentation

- [Documentation map](docs/README.md) and [troubleshooting](docs/Checklists/TROUBLESHOOTING.md)
- [Host integration](docs/HOST_INTEGRATION.md), [settings](docs/SETTINGS.md) and [deployment](deploy/README.md)
- [Open work](docs/Checklists/ROADMAP.md), [contributing](CONTRIBUTING.md) and [agent instructions](AGENTS.md)

## License

The code and packages are [MIT licensed](LICENSE). Model weights retain their publishers' licenses, which may restrict commercial use, hosting or redistribution and may require attribution. Check the license for each checkpoint before use.
