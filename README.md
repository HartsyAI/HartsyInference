# HartsyInference

**Run generative and multimodal models from .NET.**

HartsyInference is a C# inference engine for text, images, video, audio, vision, 3D and world models. It loads supported safetensors, GGUF and PyTorch checkpoints and runs them on CPU, CUDA or Vulkan. Inference does not require Python.

[Get started](https://github.com/HartsyAI/HartsyInference#get-started) · [Models and support](https://github.com/HartsyAI/HartsyInference#models-and-support) · [Backends](https://github.com/HartsyAI/HartsyInference#requirements-and-backends) · [Documentation](https://github.com/HartsyAI/HartsyInference#documentation)

> **Alpha software:** pin an exact package version. Support varies by model, checkpoint and backend; an implementation is not necessarily verified with real weights. Check [model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) before choosing a model.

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

Replace the checkpoint path with a local file. The engine manages model loading, caching, placement and generation. See [host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md) for the public entry points.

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

See [deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md), [server options](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.API/HartsyInferenceServerOptions.cs) and the [endpoint implementations](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.API/Endpoints). The HTTP text path does not currently expose the LLM package's continuous-batching scheduler.

## Models and support

The engine exposes services for images, text, video, speech, transcription, music, vision, meshes, world models, restoration, voice conversion, effects, embeddings, decisions, signals and live music. Model capabilities and verification vary within each service.

| Find | Reference |
| --- | --- |
| Available model families | [Supported models](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md) |
| Coverage, limitations and real-weight runs | [Model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) |
| Numerical comparisons and their scope | [Parity evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md) |
| Configuration and defaults | [Settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md) · [Recipe registries](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.Engine/Recipes) |

Image and video recipes provide model-specific defaults. The API exposes them through `GET /v1/native/recipes` and `POST /v1/native/recipes/describe` without loading weights.

## Requirements and backends

Libraries target .NET 8 and .NET 10; building and testing uses the .NET 10 SDK.

- **CPU:** no GPU dependency.
- **CUDA:** an NVIDIA GPU, compatible driver and CUDA userspace libraries. The shipped baseline targets sm_80; use Ampere or newer for CUDA runs. The CUDA Toolkit is not required.
- **Vulkan:** a compatible runtime and the features queried by the backend. AMD and Intel hardware validation remains open.

When needed, the CUDA backend can download cuBLAS and cuDNN redistributables. Their locations and automatic downloads are configurable in [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md). Video input and output require ffmpeg and ffprobe. See [multi-GPU configuration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md) for device placement.

## Community benchmarks

[![Reviewed community benchmark results](https://raw.githubusercontent.com/HartsyAI/HartsyInference/main/benchmarks/generated/overview.svg)](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md)

The [benchmark guide](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) explains how to run and submit frozen workloads. The [explorer](https://hartsyai.github.io/HartsyInference/) compares accepted runs on matching workloads.

## Documentation

- [Documentation map](https://github.com/HartsyAI/HartsyInference/blob/main/docs/README.md) and [troubleshooting](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/TROUBLESHOOTING.md)
- [Host integration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md), [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md) and [deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md)
- [Open work](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/ROADMAP.md), [contributing](https://github.com/HartsyAI/HartsyInference/blob/main/CONTRIBUTING.md) and [agent instructions](https://github.com/HartsyAI/HartsyInference/blob/main/AGENTS.md)

## License

The code and packages are [MIT licensed](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE). Model weights retain their publishers' licenses, which may restrict commercial use, hosting or redistribution and may require attribution. Check the license for each checkpoint before use.
