# Engine patterns

## Tensor Type System

The creator disposes a `Tensor`. Keep borrowed views and `TensorRef` inside the storage lifetime.
`TensorRef` is a readonly record struct. The compiler cannot enforce the borrow.

## CUDA Launch Pattern

```csharp
nint outputArg = output, inputArg = input;
int nArg = n;
float epsArg = eps;
void** args = stackalloc void*[] {&outputArg, &inputArg, &nArg, &epsArg};
CudaDriverApi.cuLaunchKernel(func, grid, 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
```

Take addresses of stable locals. Cache function handles in `nint` fields. Use
[packaged PTX](../../src/HartsyInference.Cuda/Kernels/README.md) from disk.

## Config, Streaming, Errors

See [style](../CODE_STYLE.md) for async, JSON and interop. Distinguish `OutOfVramException` and
`UnsupportedModelException` from ordinary shape errors. Preserve the native ABI.

## Video Planning Contract

- Call `VideoService.PlanAsync` before construction or weight loading. `VideoPlan` governs profile defaults,
  locks, capabilities, component paths and formats, cache identity, release gates and execution summary.
  Keep composition in Engine planning. Recipes consume that decision.
- H3 requires a full-file SHA-256 in the manifest or exact-hash-bound local profile or converter sidecar.
  A verified download seeds the hash cache. Local files need an initial hash. Cache under
  `paths.modelCacheRoot/video-checkpoint-hashes` by canonical path, length and write ticks.
- Stop on planning errors or release gates before probing devices. Recheck artifact stamps at execution.
  Replan if replaced. `IVideoDeviceCheck` can construct a backend and refuse with
  `video.memory.weights_do_not_fit`. Missing headers or failed backend construction can leave the check
  inconclusive. Check again on load.

## Recipe Contract

- Recipes own complete `Defaults`. Keep architecture constants in configs, limits and video frame grids in
  `Constraints`. Follow SwarmUI defaults and comment deviations or upstream substitutes. Validate using
  [RecipeRegistryValidator](../../src/HartsyInference.Engine/Recipes/RecipeRegistryValidator.cs).
  Hosts query `IInferenceEngine.Recipes`. An unknown family throws `RecipeNotRegisteredException`.
- Bump `Revision` on a defaults change. Image and video plans carry it in `RecipeIdentity`.
  Declare sampler and scheduler only when accepted for every unset request. Solver-owned families refuse
  overrides. Check img2img and inpaint. A fixed `SigmaShift` overrides resolution-based shift.
- `PromptProfile` describes prompt text. Use reviewed facts and `PromptVocabulary`. Unknown stays unset.
  `supports` includes limited capabilities. `PromptWeighting` controls actual application.
  Vary via `PromptFor`. Descriptors expose `prompt`, artifact identity can carry `modelspec.prompt_*`.
- Music — resolve the selector or nonthrowing header-based `VariantOf` once. Apply
  `ConstraintsFor` and `ValidateRequest` before expensive work. Use `ArgumentException` for invalid values,
  `NotSupportedException` for unsupported combinations. Share validation with loaders.
  Fill nullable fields from recipe defaults before loader reads via `Filled()`. Confirm placed variants by header.
- Declare `MusicInputs` from what the loader reads. Omitting `Inputs` skips that check.
  `MusicService.Validate` refuses unused clips, video, LoRA and `Refused` inputs by name. Report remaining
  ignored inputs once. Enforce `MaxDurationSeconds` unless `LengthFromSource` determines duration.

## Music Progress

Declare stage names and weights in `MusicModelDescriptor.Stages`. Call `StagedProgress.Report(stage, done, total)`
with zero for unknown total. The service handles loading, throttling and fallback logging.

## GPU Weight Management

Preload `model.EnumerateWeights()`. Keep CPU storage for streaming, recaching and fallback.
Resolve through the backend cache before accessing any pointer. A resident tensor may have disposed host data.
At stage transitions, sync and free weights together. Preload again before reuse to avoid per-op uploads.
Check ownership on both CUDA and Vulkan.

## Diffusion Pipeline Conventions

Use `DiffusionPipelineBase`, synchronous token or embedding generation and `Action<GenerationProgress>?`.
Return RGB bytes, width, height and seed. Release pipeline-local state in `DisposeCore()`.
Keep shared encoders, denoisers and VAEs with their owner. Share CFG, schedules and layout helpers while
keeping the model's own denoise loop.

## Model Variants

Declare contracts that share architecture in `ModelVariantCatalog`. Map SwarmUI class IDs and
`modelspec.architecture` before filename tokens. [ModelVariantResolver](../../src/HartsyInference.Engine/Variants/ModelVariantResolver.cs)
checks the entire catalog at each priority.

1. Header structure wins. `StructureRequired` demands that evidence. Exclude overlapping variants in the
   structure rule itself, e.g. Wan Animate-2 sharing the I2V-14B shape.
2. Caller hints include `ModelSpec.Variant`, selector suffix and requested ID.
3. Metadata checks class, `hartsy.model_id` and custom match.
4. Filename token sets are guesses (`!token` excludes). Fall back to the catalog default.

For structurally indistinguishable children, declare `FineTuneOf`. Check sibling `merge_manifest.json` format
and shard membership before filename tokens. Preserve the result in `RecipeContext.Variant` and the cache key.
Use `SupportsFor` and `DefaultsFor`, `context.ResolveVariant` when delegating, `RoutesToFamily` for another
registered contract and `IsDefinitive` before imposing restrictions that require certainty.

## Vision Contracts

- Call [VisionRequestValidator](../../src/HartsyInference.Engine/Services/VisionRequestValidator.cs)
  before loading. Single images use `VisionRequest`. Batches use unordered views (depth, metric depth,
  geometry) or timed frames (tracking, interpolation, metric depth). Respect tighter model limits.
  Focal length applies to metric depth. Frame overlap requires buffering and must be smaller than the window.
- OpenCV camera frame, x right, y down, z forward. Pixel centres at +0.5. Boxes, keypoints and intrinsics
  use pixels. Metric depth, points and translation use metres. Arrays are row-major float32, last axis fastest.
- Keep result fields nullable. Depth includes kind and optional validity. Point maps and normals use H×W×3,
  matte H×W, extrinsics world-to-camera 3×4. Align 0/255 instance masks with detections. One result per view.
- Reject invalid requests before streaming. Bound `VisionFrameStream.Run` capacity to cover a buffered window.
  On break, cancellation or error, stop and await the producer and dispose state. Preserve interpolated times.
- Share `VisionArrayCodec`. CLI writes NPY, PNG previews and JSON sidecars. API arrays carry dtype, shape
  and base64 little-endian data. `/v1/native/vision/sequence` returns JSON for views and SSE
  `frame` then `complete` for frames.

## GPU Activation Cache Rules

Use [GpuResidencyCache](../../src/HartsyInference.Core/Backends/Gpu/GpuResidencyCache.cs) to bind outputs.
When rebinding the same CUDA allocation in place, clear the target's `_gpuSyncCallback` and
`_gpuDisposeCallback` before `GpuTransferHelper.CacheActivation`. Stale callbacks can free the live buffer.
Keep stream order and avoid per-op synchronization. Pair transient async allocations with stream-ordered
frees and persistent allocations with synchronous release.
