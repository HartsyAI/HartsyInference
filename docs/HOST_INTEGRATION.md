# Embedding HartsyInference

Start with [the .NET example](../README.md#use-it-from-net). Keep an `InferenceEngine` alive across requests
to reuse loaded models. Dispose it at shutdown. Use [IInferenceEngine](../src/HartsyInference.Engine/Services/IInferenceEngine.cs)
for modality services. Backend math, expert caches, reference implementations and model classes can change across packages.

## Backend selection

[BackendFactory](../src/HartsyInference.Engine/BackendFactory.cs) accepts `auto`, `cpu`, `cuda[:n]` and
`vulkan[:n]`. Auto prefers CUDA, then Vulkan, then CPU. Use `Resolve` for selection or `ResolveProbed` for
a kernel check. Inspect the CUDA or Vulkan unavailable reason separately from the probe failure reason.
Use `CanonicalDeviceKey` for identity and `KernelDirOverride` for nonstandard PTX or SPIR-V paths.

## Logging

Set `Logs.SetLogger` and `Logs.MinLevel` before startup. Keep local paths in host diagnostics.

## Settings

Set `KnobFile.ExplicitPath` before first use. Use `Reload`, `Save` or `Apply` for file or inline settings,
`KnobStore.Set` for process overrides and `RequestSettings.Resolve()` for request profiles.
Inspect `KnobRegistry` for definitions and `KnobStore.SourceOf` for effective values' origin.
See [precedence and restart rules](SETTINGS.md).

## VRAM policy

Use `VramPolicy.For(tier)` for the base policy. Null `VramOverrides` fields inherit it.
Pair `LowVramPolicy.SetOverride` with `ClearOverride`. Check `VramGraphGuard.CanMoveMemoryFreely`
before moving captured buffers. See [placement and admission](MULTI_GPU.md).

## Model folders

Use `ModelFolders.MapSubdir` or `Spellings` for catalog paths and `Under` for new paths.
Respect [folder overrides and case handling](SETTINGS.md#folders-under-the-models-root).

## Diagnostics

Inspect `IBackend.Capabilities` for operation support. `HostMemoryInfo.AvailableBytes()` estimates available RAM
including Linux cgroup limits. Check device family separately from free memory.

## 3D preflight

All routes below are relative to [`/v1/native/mesh`](../src/HartsyInference.API/Endpoints/MeshEndpoints.cs).

| Host action | API and behaviour |
|---|---|
| Build a model form | `GET /describe` or `/describe/{id}` for defaults, ranges, presets, inputs, output, cost and access terms. Send null for auto or unset. |
| Check files | `GET /assets/{id}` reports missing, gated, manual and uncatalogued files. `POST /prefetch` fetches eligible missing files, primary last. Inspect blockers. |
| Prepare input | `POST /prepare` previews the crop and cutout. Preserve corrected alpha. `Preprocess` defaults to None. TRELLIS.2 and Pixal3D handle their own matte and crop. HairDeck and SAM 3D return the input unchanged here. |
| Plan | `POST /plan` or `MeshPlanning.PlanAsync` checks settings, assets and memory before loading. Blocking issues return 422. A known minimum can rule out a run even if peak memory is unknown. |
| Generate | POST to the base route or `/stream`. Check HTTP status before SSE. Pending reservations can return retryable 503. An SSE `error` is terminal. |
| Release | `GET /loaded`, then `POST /free` by name or for all. Active generations finish first. Allow for this wait in proxy timeouts. |

### Request and result details

- `Quality` High or Max fills zero steps, grid and applicable texture size on models with presets.
  Explicit values win. Check the plan for `ProfileDefault` and actual fit. Max may exceed memory.
- TRELLIS.2 and Pixal3D auto-remesh textured 512 and 1024 grids. Forcing it without texture or at 1536
  fails. A closed outer shell can thicken thin features. Send false to opt out.
- A negative seed requests a draw. Values above `int.MaxValue` fail. `MeshResult.Settings` records the
  resolved seed if applicable, model, engine version and value sources. GLB embeds this in
  `asset.extras.hartsyinference`, PLY in a header comment.
- `Step` counts across stages. `StageIndex` starts at one. Use `OverallFraction` for a weighted progress bar.
  An out-of-memory retry can restart progress from zero after releasing resident mesh and matting models.
  A second failure propagates.
- `Info` includes counts, bounds and mesh quality. `PreviewTriangles` requests a geometry-only preview
  when over budget. `GltfYUpMetres` centres the scene and scales the longest side to one metre.
  Check front-direction warnings and native up axis.

### File operations

Use `GET /formats` and `GET /operations` for valid choices. Respect `MaxMeshFileRequestBodyBytes`.
Inspect returned notes for any loss.

- `POST /convert` reads GLB or OBJ and writes GLB, OBJ, binary PLY or STL. Request an archive for OBJ
  sidecars. PLY input, including Gaussian splats, is unsupported for conversion. Skins and animations
  become a static bind pose. Materials, texture extensions, UVs or colours may be omitted.
- `POST /operate` validates 1–16 ordered steps before execution. Changed primitives can lose UVs,
  vertex colours and textures during decimation, hole filling or remeshing. Check each report.
- `POST /thumbnail` uses CPU rendering for GLB, OBJ and PLY points or splats. Choose view and up axis.
  Output is PNG, 16–2048 px per dimension. JPEG textures fall back to material colour.

## Realtime audio primitives

Use `MonotonicClock.NowNs()` and `SleepUntil(deadlineNs)` for absolute deadlines.
`SpscRing<T>` requires exactly one producer and one consumer.
