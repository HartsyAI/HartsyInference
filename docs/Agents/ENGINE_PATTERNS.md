# Engine patterns

The engine's own patterns for tensors, CUDA launches, config and disposal — native, not a dependency on any
external framework. LLM text generation is native too, in `HartsyInference.LLM` (config-driven generic decoder
transformer: Qwen2/Qwen3/Llama/Mistral, GGUF quantized inference, device-resident KV cache, sampler chain, chat
templates). Full P/Invoke and disposal patterns are in [code style](../CODE_STYLE.md); the design rules that
frame these patterns are in [shared architecture](AGENTS.md).

## Tensor Type System

| Type | Owns Memory | Dispose | Use For |
|---|---|---|---|
| `Tensor` | Yes | `Interlocked.Exchange` + `AlignedFree` | Weights, intermediates |
| `TensorView` | No | No-op | Borrowed refs, mmap slices |
| `TensorRef` | No | N/A (value type) | Kernel hot paths |

Creator disposes `Tensor`. `TensorView` never outlives backing memory. `TensorRef` is a non-owning readonly
record struct, not a stack-only `ref struct`; its lifetime must also stay within the storage lifetime.

## CUDA Launch Pattern
```csharp
nint outputArg = output, inputArg = input;
int nArg = n;
float epsArg = eps;
void** args = stackalloc void*[] {&outputArg, &inputArg, &nArg, &epsArg};
CudaDriverApi.cuLaunchKernel(func, grid, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
```
`stackalloc void*[]` over **local variables** for stable addresses; never pass field refs. PTX loads from disk via
`CudaModule.LoadFromFile(path)`, function handles live in `nint` fields, `sm_80` minimum.

## Config, Streaming, Errors
- `ModelConfig` is a class `record` with `required` + `init`; options are three-tier (flat props / explicit
  composition / custom injection); JSON uses source-generated `[JsonSerializable]` contexts, no reflection.
- Streams are `IAsyncEnumerable<GenerationProgress>`, `GenerationProgress` a `readonly record struct`.
- Shape mismatches fail fast with `HartsyInferenceException`; other custom types are `OutOfVramException` and
  `UnsupportedModelException`. Check every CUDA/Vulkan native status, preserving void/handle-returning ABI
  signatures. `Environment.FailFast` is for unrecoverable process corruption, not ordinary request failures.

## Performance Attributes
| Attribute | When |
|---|---|
| `[AggressiveInlining]` | Small hot methods, tensor accessors, SIMD helpers |
| `[SkipLocalsInit]` | Large `stackalloc` paths |
| `[SuppressGCTransition]` | Short CUDA P/Invoke (< 1us) |

## Video Planning Contract
- `VideoService.PlanAsync` plans every video request before pipeline construction or weight loading. Recipe
  declarations supply family defaults; the resulting `VideoPlan` is then the authority for profile defaults,
  locked settings, supported features, component paths/formats, recipe-cache identity, release gates and the
  execution summary. Profile and composition decisions stay in `Engine/Planning`; a recipe consumes the plan and
  must not re-infer task, acceleration, attention or component roles from filenames.
- H3 semantics activate only from an exact full-file SHA-256 in the built-in manifest or an exact-hash-bound
  local profile/converter sidecar; a filename is never profile evidence. The durable hash cache is keyed by
  canonical path, byte length and last-write ticks, under `paths.modelCacheRoot/video-checkpoint-hashes` (or the
  same subdirectory below `~/.cache/hartsyinference`); verified catalog downloads seed it from their streamed
  verification, an arbitrary local file pays one visible exact-hash pass first.
- Planning errors and non-bypassable release gates return before backend probing or model construction, and
  execution rechecks planned artifact stamps, so a replaced checkpoint needs a new plan.
- A recipe may refuse the engine's device for an otherwise valid plan whose checkpoint is on disk
  (`IVideoDeviceCheck`; `video.memory.weights_do_not_fit`), and asking constructs the backend. A backend that does not
  construct, or headers that do not read, add no issue, so such a recipe checks again when it loads.

## Recipe Contract
- A recipe is the only owner of a family's defaults. `Defaults` (and a video recipe's `Constraints`) are abstract
  with `required` non-nullable members, so a missing value fails to compile; `RecipeRegistryValidator` rejects the
  values a type cannot (zero frame rate, off-grid frames, sizes off the multiple of 8, a shadowed name) when the
  registry loads. There is no generic fallback: an unregistered family throws `RecipeNotRegisteredException`.
- Hosts query `IInferenceEngine.Recipes`, never re-declare defaults.
- No pipeline and no host decides an omitted user-configurable parameter. Architecture constants stay in model
  configs; capability limits go in `Constraints`, not defaults.
- A default that differs from SwarmUI's documented one, or comes from upstream where SwarmUI has none, carries a
  one-line comment saying why. Design and the per-family ledger: RECIPE_CONTRACT.md.
- A recipe may declare a `Prompt` (`PromptProfile`) for what shapes its prompt text: `kind`, `encoders`, `format`, `negative`,
  `supports`, a `boxes` form such as `yxyx-1000`, `maxTokens` and a `guide` path. It is never a generation setting. The values
  are plain strings from one closed vocabulary (`PromptVocabulary`, the one the SwarmUI-LLMAssistant extension reads) and the
  registry validator rejects anything outside it. An unset field means the fact was not established, not "no"; `supports`
  lists only what a reviewed prompting guide affirms, weak or limited included, and is not `PromptWeighting`, which says what
  the pipeline applies. Put a difference between variants in `PromptFor`, not in extra families. The descriptor routes return
  it as `prompt`, and `ArtifactMetadata` writes it into the primary weights as `modelspec.prompt_*` when the identity carries
  it (`RecipePrompts.Find` supplies it from the recipe).
- Changing any value in a defaults record bumps its `Revision`. For image and video the revision travels into the
  plan's `RecipeIdentity`, so output made under old and new values stays distinguishable; music results do not carry
  it yet.
- Declare a `Sampler` or `Scheduler` only when the family's pipeline accepts it for every unset request. Solver-owned
  families refuse any name, any declared schedule is refused with img2img and inpaint, and a fixed `SigmaShift`
  overrides a shift the pipeline computes from the resolution. Leave the field null in those cases.
- Music recipes (`IMusicRecipe`) follow the same rules: `MusicRequest` fields are nullable and `MusicService` fills them
  from the recipe before any loader runs. A loader reads a filled field with `Filled()`, which fails by name if the
  recipe was skipped. A placed checkpoint's variant is not trusted for defaults; the loader applies them once it reads the header.
- Every music recipe declares `Constraints.Inputs`, the `MusicInputs` groups its loader really reads (read them off the loader, not the
  request); a recipe that declares none skips the check. Before any backend, download or load, `MusicService.Validate` (the one check
  behind generate, score and budget, which the CLI also runs before fetching a model) refuses an unread source clip, video or LoRA by name,
  reports every other unread setting once, and refuses a duration past `MaxDurationSeconds`. `ConstraintsFor(variant)` gives a variant its
  own limits and inputs; `VariantOf(path)` names a placed file's variant from its header alone, never throwing; `ValidateRequest(request, variant)` is the
  hook for a family's own checks that need neither the source clip nor the loaded model: `ArgumentException` for a bad value,
  `NotSupportedException` for a combination the model cannot do; the loader and the hook share one rule, never a copy. `Refused` lists inputs
  outside `Inputs` that are refused by name instead of reported; `LengthFromSource` lists inputs that set the clip's length themselves, so
  `Duration` is not checked while one is set. `MusicService` resolves the variant once (the selector's, or `VariantOf` for a placed file) and
  uses it for the limits, the inputs and `ValidateRequest`.

## Music Progress
A music family declares its stages as data in `MusicModelDescriptor.Stages` (name and weight; the table may depend on the request, as YuE2's score stage does). Its synth reports through the `StagedProgress` the runner hands it, using an existing step callback or a thin one where the loop has none; the service adds the loading stage, throttles through `ThrottledProgress` and logs through `LoggedProgress` when the caller gave no sink. A new family only fills `Stages` and calls `progress.Report(stage, done, total)`; a total of 0 means unknown.

## GPU Weight Management
- Preload with `backend.PreloadWeights(model.EnumerateWeights())`; dispose CPU weight tensors afterwards only if
  the residency policy guarantees they are not needed for streaming, recaching or fallback.
- `GpuTransferHelper.CopyToDevice` checks its cache by `Tensor` reference equality BEFORE touching
  `DataPointer`, so it works on disposed CPU tensors. Model code never reads `weight.DataPointer` directly.
- At stage transitions (UNet → VAE) call `backend.Sync()` + `backend.FreeWeights(model.EnumerateWeights())`, and
  **pair the two symmetrically** — a component freed at the end of a phase must be preloaded again before its
  next heavy use or the first kernel pays per-op cache-miss H2D transfers. `FluxPipeline` and `Sd3Pipeline` show
  the canonical placement. Check each backend's cache and ownership; do not assume Vulkan has no weight cache.
- Open kernel/perf work is ROADMAP §2; `Research/CUDA_PERFORMANCE*.md` is the historical technique reference.

## Diffusion Pipeline Conventions
- All pipelines inherit `Diffusion.Pipelines.DiffusionPipelineBase` — `Backend` property, idempotent `Dispose` +
  `ThrowIfDisposed`, `DisposeCore()` hook. They do NOT own their components (text encoders, transformers/UNets,
  VAE): those are shared resources passed in, and `Dispose()` releases only pipeline-internal state.
- Public shape is synchronous `GenerateFromTokens` / `GenerateFromEmbeddings` / `InpaintFromTokens` /
  `RefineFromTokens` returning `(byte[] rgbData, int width, int height, int seed)` with
  `Action<GenerationProgress>?` callbacks. No `IDiffusionPipeline` interface, no `IAsyncEnumerable` pipelines.
- There is deliberately no `DenoiseLoopRunner`: the per-step body varies meaningfully (Flux streaming controller,
  Z-Image CFG, Lumina timestep inversion, F-Lite integrator, Anima Cosmos normalization, SDXL refiner step-swap).
  Shared parts already live in the utilities above; see `DiffusionPipelineBase` class docs.

## Model Variants

A family whose builds share one architecture but need different contracts (Qwen-Image base/Edit/Edit-Plus, Z-Image
Base/Turbo, LTX-2.5 dev/distilled, Wan VACE/Animate/S2V/2.2 I2V-14B) declares them once as a `ModelVariantCatalog`
(`Engine/Variants`) and returns it from `IArchitectureRecipe.Variants` / `IVideoRecipe.Variants`. Never sniff a
filename or metadata in a recipe. `ModelVariantResolver` weighs the evidence in a fixed order:

1. **Structure**: `StructuralMarkers` / `StructuralMatch` on the header. This is definitive, and it overrides a
   contradicting hint with a warning. A variant with `StructureRequired` is selectable only this way.
2. **Caller hint**: `ModelSpec.Variant` (the backend sends SwarmUI's model-class id), then a `family:variant` selector
   suffix, then the requested id. A hint that names no variant is ignored.
3. **Metadata**: `modelspec.architecture` against `MetadataClassIds`, `hartsy.model_id` against the id, then `MetadataMatch`.
4. **Filename**: whole-token `FilenameTokenSets` (`!token` excludes), logged as a guess. It is a last resort for families
   that genuinely have nothing else.
5. **Default**: the catalog default, with the evidence "no variant signal found".

A fine-tune its base's weights cannot tell apart declares `FineTuneOf`. When structure matches the base and no hint
picks another variant, the base's children are tried by `ManifestFormats` (the `format` of a `merge_manifest.json`
beside the shards that lists the probed file in its `shards[].name`, `CheckpointProbe.ManifestFormats`), then by
`FilenameTokenSets`. A hint naming a fine-tune of another base still gets this base's fine-tune when one matches. Open Vision Banana's release
folders (`final_models/4B/zeroshot/checkpoint-.../transformer/`) carry no build name, only that manifest.

Each step scans the whole catalog, so every structure rule runs before any metadata rule whatever the catalog order.
A structure rule whose shape a metadata-identified variant also has must exclude that metadata itself: Wan 2.2
I2V-14B's rule excludes Animate-2's config, because a repacked Animate-2 without its image branch has the same shape.

The engine resolves once per construction and passes the result as `RecipeContext.Variant`. The result is part of the
pipeline cache key and feeds `SupportsFor` / `DefaultsFor`. Hosts query the same answer through `IInferenceEngine.Recipes`.
A recipe reached by delegation calls `context.ResolveVariant(itsCatalog)`. A variant with its own registered contract
sets `RoutesToFamily`. `ResolvedModelVariant.IsDefinitive` guards anything a file-name guess must not impose.

## Vision Contracts

- **Requests.** A single image goes in a `VisionRequest`. Several images go in a `VisionBatchRequest`, either `Views`
  (one scene, no time order) or `Frames` (time order, with `TimestampsSeconds` or `Fps`). `VisionRequestValidator`
  holds the per-mode rules, and the service, CLI and API all call it before any model loads:
  - `Track` and `Interpolate` take frames only. `MetricDepth` takes frames too (video depth), as well as one image or
    views.
  - Only `Depth`, `MetricDepth` and `Geometry` take views.
  - Each model then refuses what it cannot do itself, for example a single-view depth model given views.
  - `FocalLengthPx` applies to `MetricDepth` only. The focal length the model used, given or estimated, comes back in
    `VisionResult.Camera`. Depth Pro 2 views run as one unordered set through its cross-frame attention and share one
    focal length; it takes at most 16 views, and a frame window of at most 16.
  - Depth Anything 3 takes `Depth` views and a single image: relative depth (`VisionDepthKind.Relative`, larger is farther, one scale across the
    views), a near-bright `Image` preview, and per view a `Camera` in the source's pixels with the model's own world-to-camera. Views must share
    one size and are at most 8. The depth confidence it also predicts has no field in `VisionResult`.
  - Depth Anything 3 mono (`da3-mono-l`) and metric (`da3-metric-l`) large are single-image models: they refuse views. Mono takes `Depth`: `Relative` depth with the sky filled in as far, the sky as
    `ValidMask` (0 where the sky logit is at least 0.5), no `Camera`. Metric takes `MetricDepth` only and needs `FocalLengthPx` (the model predicts no camera; metres = focal x depth / 300 at the processed
    size): a missing focal length is refused, and `Depth` on it is refused. Both files share every tensor name and shape, so a bare `--model-path` runs as mono; only the catalog row says metric.
  - `FrameWindow`, `FrameOverlap` and `FrameBuffering` apply to `MetricDepth` frames only. Overlap is below the window
    and buffered only. A video without a given focal length keeps the estimate over its first window.
- **Results.** Structured fields on `VisionResult` are init-only and nullable; existing fields keep their meaning.
  - **Depth:** a float map with a `VisionDepthKind` and an optional validity mask.
  - **Point maps and normals:** H×W×3.
  - **Matte:** H×W.
  - **Camera:** intrinsics plus an optional world-to-camera 3×4.
  - **Poses, faces and tracks:** one record each.
  - **Instances:** one 0/255 mask per instance in `Masks`, and index-aligned `Detections` carrying each instance's class
    and box.
  - **Multi-view:** one `VisionResult` per view in `Views`.
- **Streams.** A frame model returns `IAsyncEnumerable<VisionFrameResult>` built with `VisionFrameStream.Run`. The
  producer may run at most `capacity` frames ahead. A model that finishes frames a clip at a time (buffered video
  depth) sets the capacity to at least its window. Breaking out, cancelling or a producer error stops the producer,
  awaits it, and disposes its state (tracker memory, frame buffers) before the enumerator ends. Refusals throw before
  the stream starts. Interpolated frames carry their exact output time.
- **Conventions.** These apply to every structured field:
  - The camera frame is OpenCV's: x right, y down, z forward.
  - Pixel centres are at +0.5.
  - Boxes, keypoints and intrinsics are in pixels; metric depth, points and camera translation are in metres.
  - Arrays are float32, row-major, last dimension fastest.
- **Formats.** One encoding (`VisionArrayCodec`) serves both outputs, so a CLI file and an API response decode to the
  same array bytes.
  - **CLI:** a `.npy` per array, a PNG preview per map, and a `result.json` sidecar. Frame runs also write `frames.json`
    with each frame's time.
  - **API:** each array as `{ dtype: "float32", shape, data: base64 little-endian }`, plus a `conventions` object.
    `/v1/native/vision/sequence` answers views with one JSON result and frames with SSE `frame` events, then `complete`.

## GPU Activation Cache Rules
- Every `CudaBackend` op calls `CacheActivation(output)` to keep results on GPU. No per-op
  `cuStreamSynchronize` — stream ordering guarantees correctness on a single blocking stream.
- `FreeDevice` uses stream-ordered `cuMemFreeAsync`, so memory is not reclaimed immediately;
  `CudaMemory.Allocate` syncs on `CUDA_ERROR_OUT_OF_MEMORY` to flush pending frees, then retries.
- **In-place ops** (BroadcastAdd, …): clear `_gpuSyncCallback` and `_gpuDisposeCallback` to `null` BEFORE
  `CacheActivation`; old callbacks close over the freed GPU pointer.
- **Gated activations (GEGLU/SwiGLU)** split along the last dimension, not at the flat midpoint. See
  TROUBLESHOOTING #16.
