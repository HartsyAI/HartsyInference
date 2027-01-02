using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Exceptions;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ThreeD.Document;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Io;
using HartsyInference.ThreeD.Models.CoLa3D;
using HartsyInference.ThreeD.Models.Idol;
using HartsyInference.ThreeD.Models.HairDeck;
using HartsyInference.ThreeD.Models.HairDeck.Preprocessing;
using HartsyInference.ThreeD.Models.Hunyuan3D.Omni;
using HartsyInference.ThreeD.Models.Hunyuan3D.Paint;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>3D service. Image models (TripoSR, Hunyuan3D, TRELLIS, TRELLIS.2, which can also texture, Pixal3D) turn an image into GLB (mesh) or PLY (splat); the scene model
/// (CoLa3D) turns a triangle scene into one GLB mesh per decomposed object, and the rigging model (UniRig) turns a triangle mesh into a
/// rigged GLB. Loaded pipelines are cached per checkpoint for the
/// life of the service, and a model id without a branch here is rejected before anything loads.</summary>
public sealed class MeshService : IMeshService, IMeshLifecycleService, IDisposable
{
    private static readonly string EngineVersion = typeof(MeshService).Assembly.GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
        .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion
        ?? typeof(MeshService).Assembly.GetName().Version?.ToString() ?? "unknown";

    private readonly InferenceEngine _engine;
    private readonly Dictionary<string, LoadedMesh> _pipelines = new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
    private readonly Dictionary<string, CoLa3DPipeline> _scenePipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, UniRigPipeline> _rigPipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, HunyuanPaintLoader> _paintPipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, LoadedPart> _partPipelines = new(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
    private readonly Dictionary<string, XPartPipeline> _xpartPipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, Hunyuan3DOmniPipeline> _omniPipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, HairDeckRuntime> _hairDecks = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, Trellis2Runtime> _trellis2 = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, Pixal3DRuntime> _pixal3d = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _gate = new object();
    private readonly SemaphoreSlim _sam3dGate = new(1, 1);
    private readonly SemaphoreSlim _idolGate = new(1, 1);
    private int _disposals;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal MeshService(InferenceEngine engine) => _engine = engine;

    /// <summary>Apply placement first. A CPU shape or segmentation pipeline has no device allocations
    /// against a GPU-only cap or reserve, but still has to respect every host restriction.</summary>
    internal static MemoryPolicy ForMeshBackend(string id, MemoryPolicy memory, bool cpu) =>
        cpu && (id == MeshModelIds.P3Sam || MeshModelIds.Hunyuan3D.Contains(id) || MeshModelIds.IsIdol(id))
            ? memory with { VramLimit = null, VramReserve = null }
            : memory;

    private MemoryPolicy RunMemory(string id, MeshRequest request) =>
        ForMeshBackend(id, MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory), _engine.Backend.Device.IsCpu);

    /// <inheritdoc/>
    public async Task<MeshResult> GenerateAsync(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        string id = IdOf(spec);
        MeshRequest resolved = MeshQualityPresets.Resolve(id, request);
        MeshSettingsUsed settings = SettingsOf(id, request, resolved);
        MeshRequest effective = settings.Seed is long seed && request.Seed < 0 ? resolved with { Seed = seed } : resolved;
        MeshResult raw = await WithOutOfVramRetry(
            () => GenerateRawAsync(id, spec, effective, progress, cancel),
            () =>
            {
                progress?.Report(MeshProgress.Plain(0, 0, "Retrying after out of memory"));
                FreeAfterOutOfVram();
            }).ConfigureAwait(false);
        return await Task.Run(() => MeshResultFinisher.Finish(id, request, raw, settings, cancel), cancel).ConfigureAwait(false);
    }

    /// <summary>Runs <paramref name="run"/>; when it fails for lack of device memory, calls <paramref name="free"/> and runs it once more. The retry re-resolves its pipeline, which is why it can live here: the failed run's cached pipeline was freed, so nothing believes weights it no longer has are resident. A second failure, any other failure and a cancellation propagate.</summary>
    internal static async Task<MeshResult> WithOutOfVramRetry(Func<Task<MeshResult>> run, Action free)
    {
        try
        {
            return await run().ConfigureAwait(false);
        }
        catch (Exception ex) when (InferenceEngine.NeedsVramCleanup(ex))
        {
            Logs.Warning($"[Mesh] A generation ran out of VRAM; freeing the loaded 3D models and retrying once: {ex.Message}");
            free();
            return await run().ConfigureAwait(false);
        }
    }

    /// <summary>Gives back what the 3D side holds: its resident pipelines and the matting model (<see cref="Free"/> frees both), then the driver pool's cached-but-free blocks. It does not sweep the backend's weight and activation caches, which the engine's cached image and video pipelines still believe are resident (a sweep under them returns garbage, see <c>InferenceEngine.GenerateWithVramCleanup</c>).</summary>
    private void FreeAfterOutOfVram()
    {
        Free();
        try
        {
            _engine.Backend.TrimMemoryPool();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logs.Error("[Mesh] Trimming the device pool after an out-of-memory failure failed; the retry may fail too.", ex);
        }
    }

    /// <summary>The pipelines that have no run gate of their own: a run takes a count under its pipeline's key, and a disposal waits for that pipeline's count to reach zero and holds new runs on it off meanwhile.</summary>
    private static bool HasNoRunGate(string kind) => kind is ImageKind or SceneKind or RigKind or PaintKind or PartKind or OmniKind;

    /// <summary>Whether the model's runtime serialises its own runs (and so waits for one before it is disposed); every other model runs counted.</summary>
    private static bool RunsGated(string id, ModelSpec spec) =>
        id == MeshModelIds.Trellis2 || id == MeshModelIds.Pixal3D || id == MeshModelIds.Sam3dObjects || id == MeshModelIds.HairDeck || IsHairDeck(spec);

    private readonly MeshRunCounter _runs = new();

    /// <summary>Runs one generation counted under <paramref name="key"/> (<see cref="RunKeyOf"/>), so that <see cref="Free"/> of that pipeline cannot dispose it under the run and a free of another one does not wait for it. While a free of the key waits or runs, the run waits without holding a thread, and gives up when <paramref name="cancel"/> is cancelled.</summary>
    internal Task<MeshResult> RunCounted(string? key, Func<Task<MeshResult>> run, CancellationToken cancel = default) => _runs.RunAsync(key, run, cancel);

    /// <summary>The key the run of <paramref name="id"/> on <paramref name="spec"/> is counted under: the one <see cref="Free"/> counts its pipeline under, built from the same cache key the loader uses. Null when the run has no pipeline to protect: no checkpoint is named, or one the loader will refuse.</summary>
    internal static string? RunKeyOf(string id, ModelSpec spec, MeshRequest request)
    {
        if (spec.LocalPath is null)
            return null;
        try
        {
            if (MeshModelIds.SceneMesh.Contains(id))
                return MeshRunCounter.KeyOf(SceneKind, SceneKey(spec.LocalPath, SceneSource(request.ScenePrompt)));
            if (MeshModelIds.RigMesh.Contains(id))
                return MeshRunCounter.KeyOf(RigKind, spec.LocalPath);
            if (MeshModelIds.PaintMesh.Contains(id))
                return MeshRunCounter.KeyOf(PaintKind, PaintFolder(spec.LocalPath));
            if (MeshModelIds.PartMesh.Contains(id))
                return MeshRunCounter.KeyOf(PartKind, PartCheckpoint(spec.LocalPath));
            if (MeshModelIds.XPartMesh.Contains(id))
                return MeshRunCounter.KeyOf(XPartKind, XPartFolder(spec.LocalPath));
            if (MeshModelIds.OmniMesh.Contains(id))
                return MeshRunCounter.KeyOf(OmniKind, Path.GetFullPath(OmniInstall(spec.LocalPath).Folder));
            return MeshRunCounter.KeyOf(ImageKind, ImageKey(id, spec));
        }
        catch (Exception ex) when (ex is IOException or ArgumentException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private const string ImageKind = "image";
    private const string SceneKind = "scene";
    private const string RigKind = "rig";
    private const string PaintKind = "paint";
    private const string PartKind = "part";
    private const string XPartKind = "xpart";
    private const string OmniKind = "omni";

    // A path override may point several catalog entries at the same weights. The chosen decoder
    // must agree between preview, the cache, run counting and disposal.
    private static string ImageKey(string id, ModelSpec spec)
    {
        string path = spec.LocalPath!;
        if (!MeshModelIds.Hunyuan3D.Contains(id)) return path;
        string decoder = FlashVdmAsset(spec) is null ? "" : "-flashvdm";
        return $"{path}|{id}{decoder}";
    }

    private static string SceneKey(string localPath, CoLa3DConfig.QuerySourceKind source) => $"{localPath}|{source}";

    /// <summary>The decomposer variant a scene prompt selects, as <see cref="ToCoLa3DPrompt"/> would tell it, without copying the mask planes.</summary>
    internal static CoLa3DConfig.QuerySourceKind SceneSource(SceneMeshPrompt? prompt) =>
        prompt is null ? CoLa3DConfig.QuerySourceKind.Fixed
        : prompt.Masks is not null ? CoLa3DConfig.QuerySourceKind.PromptMask
        : CoLa3DConfig.QuerySourceKind.PromptPoint;

    /// <inheritdoc/>
    public IReadOnlyList<MeshLoadedModel> Loaded()
    {
        List<MeshLoadedModel> loaded;
        lock (_gate)
        {
            loaded = [.. Resident().Select(entry => new MeshLoadedModel(entry.Kind, NameOf(entry.Key)))];
        }
        if (_engine.MeshPreparationIfCreated?.MatterLoadedFrom is { } matter)
            loaded.Add(new MeshLoadedModel(MatterKind, NameOf(matter)));
        return loaded;
    }

    /// <inheritdoc/>
    public int Free(string? name = null)
    {
        List<(string Kind, string Key, string Name, IDisposable Item)> freed = [];
        lock (_gate)
        {
            foreach ((string kind, string key, IDisposable item) in Resident().ToList())
            {
                if (name is not null && !string.Equals(NameOf(key), name, StringComparison.OrdinalIgnoreCase))
                    continue;
                RemoveResident(kind, key);
                freed.Add((kind, key, NameOf(key), item));
            }
        }
        // A disposal waits for the run in progress, so it happens outside the lock that every load takes: the gated runtimes wait on their own gate, the others on the run count of their own pipeline.
        foreach ((string _, string _, string _, IDisposable item) in freed.Where(f => !HasNoRunGate(f.Kind)))
            item.Dispose();
        List<(string Kind, string Key, string Name, IDisposable Item)> counted = [.. freed.Where(f => HasNoRunGate(f.Kind))];
        if (counted.Count > 0)
            _runs.WhenIdle(counted.Select(f => MeshRunCounter.KeyOf(f.Kind, f.Key)), () => counted.ForEach(f => f.Item.Dispose()));
        List<string> freedNames = [.. freed.Select(f => $"{f.Kind} {f.Name}")];
        if (FreeMatter(name) is { } matterName)
            freedNames.Add($"{MatterKind} {matterName}");
        if (freedNames.Count > 0)
            Logs.Info($"[Mesh] Freed {freedNames.Count} resident 3D model(s): {string.Join(", ", freedNames)}.");
        return freedNames.Count;
    }

    /// <summary>The kind the shared matting model is listed under.</summary>
    internal const string MatterKind = "matting";

    /// <summary>Releases the shared matting model when it is resident and <paramref name="name"/> is null or names it; returns the name it was listed under, else null.</summary>
    private string? FreeMatter(string? name)
    {
        string? path = _engine.MeshPreparationIfCreated?.MatterLoadedFrom;
        if (path is null)
            return null;
        string listed = NameOf(path);
        if (name is not null && !string.Equals(listed, name, StringComparison.OrdinalIgnoreCase))
            return null;
        return _engine.MeshPreparationIfCreated?.ReleaseMatter() == true ? listed : null;
    }

    private IEnumerable<(string Kind, string Key, IDisposable Item)> Resident()
    {
        foreach (KeyValuePair<string, LoadedMesh> e in _pipelines) yield return (ImageKind, e.Key, e.Value.Pipeline);
        foreach (KeyValuePair<string, CoLa3DPipeline> e in _scenePipelines) yield return (SceneKind, e.Key, e.Value);
        foreach (KeyValuePair<string, UniRigPipeline> e in _rigPipelines) yield return (RigKind, e.Key, e.Value);
        foreach (KeyValuePair<string, HunyuanPaintLoader> e in _paintPipelines) yield return (PaintKind, e.Key, e.Value);
        foreach (KeyValuePair<string, LoadedPart> e in _partPipelines) yield return (PartKind, e.Key, e.Value);
        foreach (KeyValuePair<string, Hunyuan3DOmniPipeline> e in _omniPipelines) yield return (OmniKind, e.Key, e.Value);
        foreach (KeyValuePair<string, HairDeckRuntime> e in _hairDecks) yield return ("hairdeck", e.Key, e.Value);
        foreach (KeyValuePair<string, Trellis2Runtime> e in _trellis2) yield return ("trellis2", e.Key, e.Value);
        foreach (KeyValuePair<string, Pixal3DRuntime> e in _pixal3d) yield return ("pixal3d", e.Key, e.Value);
    }

    private void RemoveResident(string kind, string key)
    {
        switch (kind)
        {
            case ImageKind: _pipelines.Remove(key); break;
            case SceneKind: _scenePipelines.Remove(key); break;
            case RigKind: _rigPipelines.Remove(key); break;
            case PaintKind: _paintPipelines.Remove(key); break;
            case PartKind: _partPipelines.Remove(key); break;
            case OmniKind: _omniPipelines.Remove(key); break;
            case "hairdeck": _hairDecks.Remove(key); break;
            case "trellis2": _trellis2.Remove(key); break;
            default: _pixal3d.Remove(key); break;
        }
    }

    /// <summary>The key a pipeline is cached under as a name that holds no absolute path: relative to the models root when under it, else the last segment. A scene key carries its variant after a bar and keeps it.</summary>
    private static string NameOf(string key)
    {
        string[] parts = key.Split('|');
        string root = RepoPaths.ModelsRoot();
        string path = parts[0];
        string name = path.StartsWith(root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
            ? Path.GetRelativePath(root, path).Replace('\\', '/')
            : Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        return parts.Length > 1 ? name + "|" + parts[1] : name;
    }

    /// <summary>The settings a request runs with: the planned values and sources, and the seed resolved now (a random draw for a negative request) so the result can report and embed it. Unknown models fail later, in validation.</summary>
    internal static MeshSettingsUsed SettingsOf(string id, MeshRequest request, MeshRequest? resolved = null)
    {
        if (MeshModelProfiles.Find(id) is null)
            return new MeshSettingsUsed { ModelId = id, EngineVersion = EngineVersion };
        MeshModelDescriptor descriptor = MeshPlanningService.DescriptorOf(id);
        Dictionary<string, ResolvedParameter> parameters = new(MeshPlanningService.Settings(request, descriptor, resolved));
        long? seed = null;
        if (descriptor.Fields[nameof(MeshRequest.Seed)].Access == MeshFieldAccess.Used)
        {
            seed = MeshSeed.Resolve(request.Seed);
            parameters[nameof(MeshRequest.Seed)] = ParameterProvenance.Seed(request.Seed, seed.Value);
        }
        return new MeshSettingsUsed { ModelId = id, Seed = seed, Parameters = parameters, EngineVersion = EngineVersion };
    }

    private Task<MeshResult> GenerateRawAsync(string id, ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        MeshRequestValidator.Validate(id, request, MatterAvailable());
        if (request.Memory is not null || _engine.MemoryPolicy is not null || MeshModelIds.Hunyuan3D.Contains(id)
            || spec.LocalPath is not null && (id == MeshModelIds.P3Sam
                || MeshModelIds.IsIdol(id) && _engine.Backend is HartsyInference.Core.Backends.Cpu.CpuBackend))
        {
            cancel.ThrowIfCancellationRequested();
            MemoryEstimationService planner = (MemoryEstimationService)_engine.MemoryEstimation;
            MemoryFit fit = planner.AssessMesh(spec, request, request.Vram, out bool bounded);
            if (fit.Host?.Load?.BlockedByReservation == true)
                throw new OutOfHostMemoryException(fit.Reason) { BlockedByReservation = true };
            if (fit.Verdict == MemoryFitVerdict.Infeasible && (fit.Host is not null || bounded))
                throw new HartsyInferenceException(fit.Reason);
            if (fit.Verdict == MemoryFitVerdict.Unknown && bounded)
                throw new NotSupportedException(fit.Reason);
        }
        return RunsGated(id, spec) ? DispatchAsync(id, spec, request, progress, cancel) : RunCounted(RunKeyOf(id, spec, request), () => DispatchAsync(id, spec, request, progress, cancel), cancel);
    }

    private Task<MeshResult> DispatchAsync(string id, ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        if (MeshModelIds.SceneMesh.Contains(id))
            return GenerateSceneAsync(spec, id, request, progress, cancel);
        if (MeshModelIds.RigMesh.Contains(id))
            return GenerateRiggedAsync(spec, id, request, progress, cancel);
        if (MeshModelIds.PaintMesh.Contains(id))
            return GeneratePaintAsync(spec, id, request, progress, cancel);
        if (MeshModelIds.PartMesh.Contains(id))
            return GeneratePartAsync(spec, id, request, progress, cancel);
        if (MeshModelIds.XPartMesh.Contains(id))
            return GenerateXPartAsync(spec, id, request, progress, cancel);
        if (MeshModelIds.OmniMesh.Contains(id))
            return GenerateOmniAsync(spec, id, request, progress, cancel);

        if (IsHairDeck(spec))
        {
            return Task.Run(() => new MeshResult { Data = GenerateHairDeck(spec, request, progress, cancel), Format = "glb" }, cancel);
        }
        if (id == MeshModelIds.Trellis2)
            return GenerateTrellis2Async(spec, request, progress, cancel);
        if (id == MeshModelIds.Pixal3D)
            return GeneratePixal3DAsync(spec, request, progress, cancel);
        if (id == MeshModelIds.Sam3dObjects)
            return GenerateSam3dAsync(spec, request, progress, cancel);
        if (MeshModelIds.IsIdol(id))
            return GenerateIdolAsync(spec, request, progress, cancel, id);
        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                // Matting first, so on a cold start the matting forward pass does not overlap the shape model's first load; the matting weights stay resident afterwards.
                ImageData image = request.Image!;
                if (request.Preprocess == MeshPreprocess.Auto)
                    image = _engine.MeshPreparationInternal.Prepare(id, image, cancel).Image;
                // The extra views of a multiview build are prepared like the front, before the shape model loads for the same reason. A cutout sent without
                // preparation is composited on white, as upstream's processor does, so the colour under its transparent pixels never reaches the encoder.
                List<Hunyuan3DViewImage>? views = id == MeshModelIds.Hunyuan3DMultiView
                    ? [new Hunyuan3DViewImage(Hunyuan3DView.Front, RgbOnWhite(image), image.Width, image.Height), .. PrepareViews(id, request, cancel)
                        .Select(view => new Hunyuan3DViewImage(MeshViews.ToHunyuan(view.View), RgbOnWhite(view.Image), view.Image.Width, view.Image.Height))]
                    : null;
                LoadedMesh loaded = GetOrLoad(spec, id, request, cancel);
                Action<GenerationProgress> report = p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                };
                ThreeDResult result;
                loaded.ShapeGate?.Wait(cancel);
                try
                {
                    using IDisposable? device = loaded.ShapeGate is null ? null : MeshDeviceLease.Acquire(_engine.Backend, cancel);
                    Hunyuan3DHostProfile? retained = loaded.ShapeProfile;
                    using MemoryReservation? workspace = retained?.Reserve(_engine.HostMemoryProbe(),
                        RunMemory(id, request), cancel, cached: true,
                        workspace: retained?.Workspace(request.GridResolution, _engine.Backend.Device.IsCpu,
                            EngineKnobs.Hy3dVaeChunk.Value, cached: true));
                    if (views is not null)
                    {
                        Hunyuan3DMultiViewRequest multiView = new()
                        {
                            Views = views,
                            GridResolution = request.GridResolution,
                            Steps = request.Steps,
                            Seed = MeshSeed.ForSampler(request.Seed),
                        };
                        result = ((Hunyuan3DShapePipeline)loaded.Pipeline).GenerateMultiView(multiView, report, cancel);
                    }
                    else
                    {
                        ImageTo3DRequest job = new ImageTo3DRequest
                        {
                            ImageRgb = image.Rgb,
                            Width = image.Width,
                            Height = image.Height,
                            GridResolution = request.GridResolution,
                            Steps = request.Steps,
                            Seed = MeshSeed.ForSampler(request.Seed),
                        };
                        result = loaded.Generate(job, report, cancel);
                    }
                }
                finally
                {
                    loaded.ShapeGate?.Release();
                }
                if (result.Mesh is { TriangleCount: > 0 } mesh)
                {
                    return new MeshResult { Data = GlbWriter.Write(mesh), Format = "glb" };
                }
                if (result.Splats is { Count: > 0 } splats)
                {
                    return new MeshResult { Data = PlyWriter.WriteSplats(splats), Format = "ply" };
                }
                throw new InvalidOperationException("The pipeline produced no geometry (try a foreground-on-gray input).");
            },
            cancel);
    }

    /// <summary>Scene decomposition: one GLB holding a mesh node per object.</summary>
    private Task<MeshResult> GenerateSceneAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        SceneMeshData sceneMesh = request.SceneMesh!;
        CoLa3DPrompt? prompt = request.ScenePrompt is null ? null : ToCoLa3DPrompt(request.ScenePrompt);
        CoLa3DConfig.QuerySourceKind source = SceneSource(request.ScenePrompt);

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                CoLa3DPipeline pipeline = GetOrLoadScene(spec, id, source);
                Mesh scene = SceneMeshReader.Read(sceneMesh.Data, sceneMesh.Format);
                CoLa3DResult result = pipeline.Generate(scene, request.GridResolution, p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                }, prompt);
                if (result.Objects.Count == 0)
                    throw new InvalidOperationException("The scene decomposed into no object geometry (try a finer grid).");
                return new MeshResult { Data = GlbWriter.Write(result.Objects), Format = "glb" };
            },
            cancel);
    }

    /// <summary>Rigging: one GLB holding the input mesh, a generated skeleton and per-vertex skin weights.</summary>
    private Task<MeshResult> GenerateRiggedAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        MeshDocument input = MeshDocumentReader.Read(request.SceneMesh!.Data, request.SceneMesh.Format);
        UniRigPipeline.ValidateDocument(input);

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                UniRigPipeline pipeline = GetOrLoadRig(spec, id);
                UniRigResult result = pipeline.GenerateDocument(input, MeshSeed.ForSampler(request.Seed), p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                }, cancel);
                return new MeshResult
                {
                    Data = result.Glb,
                    Format = "glb",
                    Warnings = input.HadMotion
                        ? [.. input.Notes, "UniRig applied a new skeleton to the bind pose. Source skins and animations were dropped."]
                        : input.Notes
                };
            },
            cancel);
    }

    /// <summary>Returns the cached rigging pipeline for <paramref name="spec"/>; the checkpoints themselves load per request.</summary>
    private UniRigPipeline GetOrLoadRig(ModelSpec spec, string id)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Supply the folder holding {UniRigPipeline.SkeletonCheckpoint} and {UniRigPipeline.SkinCheckpoint} as the local path.");
        }
        lock (_gate)
        {
            if (_rigPipelines.TryGetValue(spec.LocalPath, out UniRigPipeline? cached))
            {
                return cached;
            }
            try
            {
                UniRigPipeline pipeline = new(_engine.Backend, spec.LocalPath);
                _rigPipelines[spec.LocalPath] = pipeline;
                return pipeline;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to prepare the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    /// <summary>Part segmentation: one GLB holding the cleaned input mesh split into one coloured node per part, and the parts' labels and boxes in
    /// <see cref="MeshResult.Parts"/>. <see cref="MeshRequest.Seed"/> fixes the surface sampling; the point and prompt counts are the upstream ones (100,000 and 400).</summary>
    private Task<MeshResult> GeneratePartAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        Mesh input = SceneMeshReader.Read(request.SceneMesh!.Data, request.SceneMesh.Format);
        P3SamPipeline.ValidateMesh(input);

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                MemoryPolicy memory = RunMemory(id, request);
                LoadedPart loaded = GetOrLoadPart(spec, id, memory, cancel);
                P3SamResult result;
                loaded.Gate.Wait(cancel);
                try
                {
                    using IDisposable device = MeshDeviceLease.Acquire(_engine.Backend, cancel);
                    ((MemoryEstimationService)_engine.MemoryEstimation).RecheckPartDevice(request, memory);
                    // The retained weights already reduce live room. Recheck only incremental work
                    // after any wait behind this pipeline or another user of its device.
                    using MemoryReservation? workspace = loaded.Profile.Reserve(_engine.HostMemoryProbe(),
                        memory, cancel, cached: true, cpu: _engine.Backend.Device.IsCpu);
                    result = loaded.Pipeline.GenerateWithHeadTracking(input, MeshSeed.ForSampler(request.Seed),
                        P3SamHostProfile.TrackHeadBuffers(workspace), onProgress: p =>
                        {
                            cancel.ThrowIfCancellationRequested();
                            progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                        }, cancel: cancel);
                }
                finally
                {
                    loaded.Gate.Release();
                }
                MeshPart[] parts = [.. result.PartIds.Select((partId, i) => new MeshPart(partId, result.Boxes[i], result.FaceCounts[i]))];
                return new MeshResult { Data = result.Glb, Format = "glb", Parts = parts };
            },
            cancel);
    }

    /// <summary>X-Part: P3-SAM splits the mesh into parts and every part is generated again as a complete shape. One GLB with a coloured node per part, the parts' boxes and face counts in
    /// <see cref="MeshResult.Parts"/>. <see cref="MeshRequest.Seed"/> fixes the samples and the noise (negative: a random draw made in <see cref="GenerateAsync"/>; 42 only if a caller bypasses it), <see cref="MeshRequest.Steps"/> the flow steps (0: 50) and
    /// <see cref="MeshRequest.GridResolution"/> the marching-cubes grid of each part (0: 256).</summary>
    private Task<MeshResult> GenerateXPartAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        Mesh input = SceneMeshReader.Read(request.SceneMesh!.Data, request.SceneMesh.Format);
        P3SamPipeline.ValidateMesh(input);

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                XPartPipeline pipeline = GetOrLoadXPart(spec, id);
                XPartOptions options = XPartOptionsFor(request, EngineKnobs.XPartFastDecode.Value);
                XPartResult result = pipeline.Generate(input, options, p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(new StepPreview { Step = p.Step, TotalSteps = p.TotalSteps });
                }, cancel);
                // The id is the part's position in the output (X-Part regenerates the parts, so P3-SAM's labels do not apply to them).
                MeshPart[] parts = [.. result.Parts.Select((part, i) => new MeshPart(i, result.Boxes[i], part.TriangleCount))];
                return new MeshResult { Data = result.Glb, Format = "glb", Parts = parts };
            },
            cancel);
    }

    /// <summary>The X-Part settings of a validated request: the seed (42 only when the request reaches here still negative, which <see cref="GenerateAsync"/> prevents by drawing one), the flow steps (50) and the grid of each part (256), and whether the parts are decoded with FlashVDM (<c>numerics.xpartFastDecode</c>).</summary>
    internal static XPartOptions XPartOptionsFor(MeshRequest request, bool fastDecode) => new()
    {
        Seed = MeshSeed.ForSampler(request.Seed) ?? 42,
        Steps = request.Steps == 0 ? 50 : request.Steps,
        GridResolution = request.GridResolution == 0 ? 256 : request.GridResolution,
        FastDecode = fastDecode,
    };

    /// <summary>Returns the cached X-Part pipeline for <paramref name="spec"/>: the folder holding the four checkpoints (each stage loads its file when it runs).</summary>
    private XPartPipeline GetOrLoadXPart(ModelSpec spec, string id)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Download its catalog assets or supply the folder holding {string.Join(", ", XPartPipeline.Files)} as the local path.");
        }
        string folder = XPartFolder(spec.LocalPath);
        lock (_gate)
        {
            if (_xpartPipelines.TryGetValue(folder, out XPartPipeline? cached))
            {
                return cached;
            }
            try
            {
                XPartPipeline pipeline = new(_engine.Backend, folder);
                _xpartPipelines[folder] = pipeline;
                return pipeline;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to prepare the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    // The folder holding p3sam/, conditioner/, model/ and shapevae/: the path itself, or the folder above the file or subfolder a path points at.
    internal static string XPartFolder(string localPath)
    {
        (string folder, bool complete) = XPartInstall(localPath);
        if (complete)
        {
            return Path.GetFullPath(folder);
        }
        string missing = string.Join(", ", XPartPipeline.Files.Where(file => !File.Exists(Path.Combine(folder, file))));
        throw new FileNotFoundException($"'{localPath}' is missing X-Part checkpoints: {missing}.", Path.Combine(folder, XPartPipeline.Files[0]));
    }

    /// <summary>The folder an X-Part path means: the first of the path itself (or the folder of the file it names) and the folder above it that holds all four checkpoints; else the one that holds the most of them (the path may point at a
    /// file or a subfolder of an incomplete install). Shared by the loader and the asset status, so they cannot disagree about where the files are.</summary>
    internal static (string Folder, bool Complete) XPartInstall(string localPath) => Install(XPartPipeline.Files, localPath);

    /// <summary>The folder Hunyuan3D-Omni's files are in, as <see cref="XPartInstall"/> finds the X-Part ones.</summary>
    internal static (string Folder, bool Complete) OmniInstall(string localPath) => Install(Hunyuan3DOmniPipeline.Files, localPath);

    private static (string Folder, bool Complete) Install(IReadOnlyList<string> files, string localPath)
    {
        string folder = File.Exists(localPath) ? Path.GetDirectoryName(Path.GetFullPath(localPath))! : localPath;
        string? parent = Path.GetDirectoryName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        string[] candidates = [.. new[] { folder, parent }.Where(c => c is not null).Select(c => c!)];
        foreach (string candidate in candidates)
        {
            if (files.All(file => RepackedCheckpoint.Exists(Path.Combine(candidate, file))))
            {
                return (candidate, true);
            }
        }
        return (candidates.MaxBy(c => files.Count(file => RepackedCheckpoint.Exists(Path.Combine(c, file))))!, false);
    }

    /// <summary>Hunyuan3D-Omni: the image (prepared like the other Hunyuan3D models when <see cref="MeshPreprocess.Auto"/> is set) and the control signal give a mesh, whose floating pieces are dropped as upstream's script does. The seed fixes the noise
    /// and the surface samples of a voxel control; the guidance is the model's own 4.5.</summary>
    private Task<MeshResult> GenerateOmniAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        int? seed = MeshSeed.ForSampler(request.Seed);
        OmniControl control = OmniControlMapper.ToControl(request.Control!, seed ?? 1234);
        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                ImageData image = request.Image!;
                if (request.Preprocess == MeshPreprocess.Auto)
                    image = _engine.MeshPreparationInternal.Prepare(id, image, cancel).Image;
                Hunyuan3DOmniPipeline pipeline = GetOrLoadOmni(spec, id);
                ImageTo3DRequest job = new()
                {
                    ImageRgb = image.Rgb,
                    Width = image.Width,
                    Height = image.Height,
                    GridResolution = request.GridResolution,
                    Steps = request.Steps,
                    Seed = seed,
                };
                ThreeDResult result = pipeline.Generate(job, control, p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                }, cancel);
                if (result.Mesh is not { TriangleCount: > 0 } mesh)
                    throw new InvalidOperationException("Omni produced no geometry (try another image, control or seed).");
                // Upstream's FloaterRemover drops the components under 0.5 % of the largest component's faces (truncated, edge-connected); the shared repair runs that rule after welding equal vertices (upstream works on the raw index buffer, which only differs if the extraction emits coincident but unshared vertices) and, unlike upstream, then repairs non-manifold edges, closes small holes and unifies the winding.
                return new MeshResult { Data = GlbWriter.Write(ShapeMeshFinisher.Finish(mesh, clean: true, smallComponentAreaRatio: 0, smallComponentFaceRatio: 5e-3)), Format = "glb" };
            },
            cancel);
    }

    /// <summary>Returns the cached Omni pipeline for the folder <paramref name="spec"/> names (its DiT, VAE and control encoder pickles and the DINOv2-large weights beside them).</summary>
    private Hunyuan3DOmniPipeline GetOrLoadOmni(ModelSpec spec, string id)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Download its catalog assets or supply the folder holding {string.Join(", ", Hunyuan3DOmniPipeline.Files)} as the local path.");
        }
        (string folder, bool complete) = OmniInstall(spec.LocalPath);
        if (!complete)
        {
            string missing = string.Join(", ", Hunyuan3DOmniPipeline.Files.Where(file => !RepackedCheckpoint.Exists(Path.Combine(folder, file))));
            throw new FileNotFoundException($"'{spec.LocalPath}' is missing Omni files: {missing}.", Path.Combine(folder, Hunyuan3DOmniPipeline.Files[0]));
        }
        folder = Path.GetFullPath(folder);
        lock (_gate)
        {
            if (_omniPipelines.TryGetValue(folder, out Hunyuan3DOmniPipeline? cached))
            {
                return cached;
            }
            try
            {
                Hunyuan3DOmniPipeline pipeline = Hunyuan3DOmniPipeline.Load(_engine.Backend, folder, Path.Combine(folder, Hunyuan3DOmniPipeline.DinoFile), message => Logs.Info($"[Omni] {message}"));
                _omniPipelines[folder] = pipeline;
                return pipeline;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to load the '{id}' 3D pipeline from {folder}", ex);
                throw;
            }
        }
    }

    /// <summary>The run counter keeps both the pipeline and its generation gate alive while a request waits.</summary>
    private sealed class LoadedPart(P3SamPipeline pipeline, P3SamHostProfile profile) : IDisposable
    {
        public P3SamPipeline Pipeline { get; } = pipeline;
        public P3SamHostProfile Profile { get; } = profile;
        public SemaphoreSlim Gate { get; } = new(1, 1);

        public void Dispose()
        {
            try { Pipeline.Dispose(); }
            finally { Gate.Dispose(); }
        }
    }

    /// <summary>Preview the same checkpoint as the loader, using the retained representation on a cache hit.</summary>
    internal (P3SamHostProfile Profile, bool Cached)? PartLoad(ModelSpec spec)
    {
        if (spec.LocalPath is not string localPath) return null;
        try
        {
            string path = PartCheckpoint(localPath);
            lock (_gate)
            {
                if (_partPipelines.TryGetValue(path, out LoadedPart? loaded))
                    return (loaded.Profile, true);
            }
            return (ReadPartProfile(path), false);
        }
        catch (FileNotFoundException)
        {
            return null;
        }
    }

    private static P3SamHostProfile ReadPartProfile(string path)
    {
        try
        {
            // The executor requires segmentation heads. A valid but unrelated safetensors
            // file cannot be treated as an unprofiled P3-SAM model.
            return P3SamHostProfile.Read(path) ?? throw new HartsyInferenceException("Missing P3-SAM segmentation heads.");
        }
        catch (Exception ex) when (ex is not FileNotFoundException && (ex is IOException or UnauthorizedAccessException
            or FormatException or OverflowException or System.Text.Json.JsonException or UnsupportedModelException
            || ex.GetType() == typeof(HartsyInferenceException)))
        {
            throw new MeshCheckpointReadException(ex, p3Sam: true);
        }
    }

    /// <summary>Returns the cached P3-SAM pipeline for <paramref name="spec"/>: <c>p3sam.safetensors</c>, given directly or found in the folder it was given as.</summary>
    private LoadedPart GetOrLoadPart(ModelSpec spec, string id, MemoryPolicy memory, CancellationToken cancel)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Download its catalog assets or supply {P3SamPipeline.Checkpoint} (or its folder) as the local path.");
        }
        string path = PartCheckpoint(spec.LocalPath);
        lock (_gate)
        {
            if (_partPipelines.TryGetValue(path, out LoadedPart? cached))
            {
                return cached;
            }
            try
            {
                cancel.ThrowIfCancellationRequested();
                P3SamHostProfile profile = ReadPartProfile(path);
                using MemoryReservation? lease = profile.Reserve(_engine.HostMemoryProbe(),
                    memory, cancel, cached: false, cpu: _engine.Backend.Device.IsCpu);
                LoadedPart loaded = new(new P3SamPipeline(_engine.Backend, path), profile);
                _partPipelines[path] = loaded;
                return loaded;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to prepare the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    internal const string MissingPartCheckpoint =
        "No P3-SAM checkpoint was found in the supplied folder. Supply p3sam.safetensors or a folder containing it directly or under p3sam/.";

    // The checkpoint file: the path itself when it is a file, else p3sam.safetensors in the folder or in its p3sam/ subfolder.
    internal static string PartCheckpoint(string localPath)
    {
        if (File.Exists(localPath))
        {
            return Path.GetFullPath(localPath);
        }
        foreach (string candidate in new[] { Path.Combine(localPath, P3SamPipeline.Checkpoint), Path.Combine(localPath, "p3sam", P3SamPipeline.Checkpoint) })
        {
            if (File.Exists(candidate))
            {
                return Path.GetFullPath(candidate);
            }
        }
        throw new FileNotFoundException(MissingPartCheckpoint);
    }

    /// <summary>Texturing: one GLB holding the input mesh with a baked PBR material painted from the reference image. <see cref="MeshRequest.Steps"/> is the sampler step
    /// count (0 takes the checkpoint default), <see cref="MeshRequest.GridResolution"/> the atlas size and
    /// <see cref="MeshRequest.Seed"/> the noise seed.</summary>
    private Task<MeshResult> GeneratePaintAsync(ModelSpec spec, string id, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        MeshDocument document = MeshDocumentReader.Read(request.SceneMesh!.Data, request.SceneMesh.Format);
        Mesh input = document.Merge();
        List<string> warnings = [.. document.Notes];
        if (document.HadMotion)
            warnings.Add("Paint produces a static mesh. The source retains its skin and animations. Rig the painted result to animate it.");
        if (document.Primitives.Count > 1)
            warnings.Add("Paint combines the primitives into one material and atlas.");
        if (input.Uvs is null && document.Primitives.Any(p => p.Geometry.Uvs is not null))
            warnings.Add("Only part of the mesh had UVs. Paint generated a new layout for the combined mesh.");
        bool projectReference = EngineKnobs.PaintProjectReference.Value;

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                ImageData reference = request.Image!;
                if (request.Preprocess == MeshPreprocess.Auto)
                    reference = _engine.MeshPreparationInternal.Prepare(id, reference, cancel).Image;
                // Side pictures are only ever baked by the reference projection, so with it off they are not prepared at all.
                List<PaintSideReference> sides = [];
                if (UnbakedViewsWarning(request, projectReference) is { } unbaked)
                    warnings.Add(unbaked);
                else if (projectReference)
                    sides = PaintSides(PrepareViews(id, request, cancel), warnings);
                // The default size follows the prepared pictures: preparation can add the alpha that lets a picture be baked in.
                HunyuanPaintOptions options = new()
                {
                    Steps = request.Steps == 0 ? null : request.Steps,
                    TextureSize = PaintTextureSize(request.GridResolution, projectReference && (reference.HasAlpha || sides.Count > 0)),
                    Seed = MeshSeed.ForSampler(request.Seed),
                    ProjectReference = projectReference,
                };
                byte[] rgb = reference.HasAlpha ? CompositeOnWhite(reference) : reference.Rgb;
                HunyuanPaintLoader loader = GetOrLoadPaint(spec, id);
                ThreeD.Geometry.Ops.PbrPostProcessResult result = loader.Pipeline.Generate(input, rgb, reference.HasAlpha ? reference.Alpha : default, reference.Width,
                    reference.Height, sides, options, p =>
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Plain(p.Step, p.TotalSteps));
                }, cancel);
                return new MeshResult
                {
                    Data = PbrGlbWriter.Write(result.Mesh, result.Material),
                    Format = "glb",
                    Warnings = warnings.Count == 0 ? result.Warnings : [.. warnings, .. result.Warnings],
                };
            },
            cancel);
    }

    /// <summary>The requested atlas size, defaulting to 4096 when baking a reference and 2048 otherwise. Source view detail is independent.</summary>
    internal static int PaintTextureSize(int gridResolution, bool bakesReference) => gridResolution != 0 ? gridResolution : bakesReference ? 4096 : 2048;

    /// <summary>The warning for side pictures sent to Paint while the reference projection (the only thing that bakes them) is off; null otherwise.</summary>
    internal static string? UnbakedViewsWarning(MeshRequest request, bool projectReference) =>
        !projectReference && request.Views is { Count: > 0 }
            ? $"The side pictures were not baked: they are baked by the reference projection, and {EngineKnobs.PaintProjectReference.Id} is off."
            : null;

    /// <summary>The prepared side pictures Paint can bake: each needs a cutout (an alpha plane with some transparency) to be placed by its outline. The others are left out, each
    /// with a warning.</summary>
    internal static List<PaintSideReference> PaintSides(IEnumerable<MeshViewImage> views, List<string> warnings)
    {
        List<PaintSideReference> sides = [];
        foreach (MeshViewImage view in views)
        {
            if (MeshPreparationService.HasUsableAlpha(view.Image))
            {
                sides.Add(new PaintSideReference(MeshViews.PaintAzimuth(view.View), CompositeOnWhite(view.Image), view.Image.Alpha!, view.Image.Width, view.Image.Height));
            }
            else
            {
                string why = view.Image.HasAlpha ? "an alpha plane that is opaque everywhere, so no cutout" : "no alpha plane";
                warnings.Add($"The {view.View} picture has {why}, so it was not baked; send it cut out, or set Preprocess Auto to cut it out.");
            }
        }
        return sides;
    }

    /// <summary>The request's extra views, each prepared like the front picture when <see cref="MeshRequest.Preprocess"/> is Auto; empty when there are none.</summary>
    private List<MeshViewImage> PrepareViews(string id, MeshRequest request, CancellationToken cancel)
    {
        List<MeshViewImage> views = [];
        foreach (MeshViewImage view in request.Views ?? [])
        {
            cancel.ThrowIfCancellationRequested();
            views.Add(request.Preprocess == MeshPreprocess.Auto ? view with { Image = _engine.MeshPreparationInternal.Prepare(id, view.Image, cancel).Image } : view);
        }
        return views;
    }

    /// <summary>A picture's colour as the shape models take it: composited on white when it carries alpha.</summary>
    private static byte[] RgbOnWhite(ImageData image) => image.HasAlpha ? CompositeOnWhite(image) : image.Rgb;

    /// <summary>The reference composited on white, as the Paint pipelines expect.</summary>
    private static byte[] CompositeOnWhite(ImageData image)
    {
        byte[] result = new byte[image.Rgb.Length];
        for (int i = 0; i < image.Alpha!.Length; i++)
        {
            float a = image.Alpha[i] / 255f;
            for (int c = 0; c < 3; c++)
                result[i * 3 + c] = (byte)Math.Round(image.Rgb[i * 3 + c] * a + 255f * (1f - a));
        }
        return result;
    }

    /// <summary>Returns the cached Paint pipeline for <paramref name="spec"/>: the folder holding <c>unet/</c> and <c>vae/</c> (and, for 2.1, <c>dino/model.safetensors</c>
    /// and, when <c>numerics.paintUpscaleViews</c> is on, <c>RealESRGAN_x4plus.pth</c>); the tensors of the checkpoint decide the generation.</summary>
    private HunyuanPaintLoader GetOrLoadPaint(ModelSpec spec, string id)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Download its catalog assets or supply the folder holding unet/ and vae/ as the local path.");
        }
        string folder = PaintFolder(spec.LocalPath);
        lock (_gate)
        {
            if (_paintPipelines.TryGetValue(folder, out HunyuanPaintLoader? cached))
            {
                return cached;
            }
            try
            {
                string? dino = FindPaintDino(folder);
                bool upscale = EngineKnobs.PaintUpscaleViews.Value;
                string? upscaler = PaintUpscaler(folder, upscale);
                if (upscale && upscaler is null)
                {
                    Logs.Warning($"numerics.paintUpscaleViews is on but {Path.Combine(folder, "RealESRGAN_x4plus.pth")} is missing (lllyasviel/Annotators RealESRGAN_x4plus.pth, one of the model's catalog assets): the views are baked without the upscaler and come out softer. Download the model's assets again to add it.");
                }
                HunyuanPaintLoader loader = HunyuanPaintLoader.Load(_engine.Backend, folder, dino, upscaler);
                loader.Pipeline.StageLog = line => Logs.Debug($"[Paint] {line}");
                _paintPipelines[folder] = loader;
                return loader;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to prepare the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    /// <summary>The Real-ESRGAN checkpoint the Paint 2.1 views are upscaled with: only when the <c>numerics.paintUpscaleViews</c> knob is on and <c>RealESRGAN_x4plus.pth</c> is in
    /// <paramref name="folder"/>; otherwise <c>null</c> and the views are baked as generated.</summary>
    internal static string? PaintUpscaler(string folder, bool enabled)
    {
        string path = Path.Combine(folder, "RealESRGAN_x4plus.pth");
        return enabled && File.Exists(path) ? path : null;
    }

    // DINOv2-giant for Paint 2.1: the standalone dino/model.safetensors, else the F16 copy inside an installed Hunyuan3D shape checkpoint (same tensor names).
    internal static string? FindPaintDino(string folder)
    {
        string own = Path.Combine(folder, "dino", "model.safetensors");
        if (File.Exists(own))
        {
            return own;
        }
        string? models3D = Path.GetDirectoryName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        if (models3D is null)
        {
            return null;
        }
        foreach (string relative in new[] { "hunyuan3d/model.fp16.safetensors", "hunyuan3d2/hunyuan3d-dit-v2-0/model.fp16.safetensors", "hunyuan3d-fast/model.fp16.safetensors", "hunyuan3d-turbo/model.fp16.safetensors" })
        {
            string candidate = Path.Combine(models3D, relative);
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }
        return null;
    }

    // The folder holding unet/ and vae/: the path itself, or the nearest parent of a file (any asset of the model may be the representative one).
    private static string PaintFolder(string localPath)
    {
        if (!File.Exists(localPath))
        {
            return localPath;
        }
        string? directory = Path.GetDirectoryName(Path.GetFullPath(localPath));
        while (directory is not null && !Directory.Exists(Path.Combine(directory, "unet")))
        {
            directory = Path.GetDirectoryName(directory);
        }
        return directory ?? throw new DirectoryNotFoundException($"No unet/ folder above '{localPath}'.");
    }

    /// <summary>TRELLIS.2 image to mesh: <see cref="MeshRequest.GridResolution"/> is the final dual-grid resolution (512, 1024 or 1536; 0 is
    /// 1024), checked with the image, seed and texture size before the checkpoints load. A shape-only request returns the mesh; with
    /// <see cref="MeshRequest.Texture"/> it returns a textured PBR GLB.</summary>
    private Task<MeshResult> GenerateTrellis2Async(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        ImageData source = request.Image!;
        Trellis2InputImage image = new() { Rgb = source.Rgb, Alpha = source.Alpha, Width = source.Width, Height = source.Height };
        Trellis2Options options = Trellis2RequestMapper.ToOptions(request);

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                Trellis2Runtime runtime = GetOrLoadTrellis2(spec);
                // One run at a time per loaded model; a queued request gives up when its own cancellation fires.
                runtime.Gate.Wait(cancel);
                try
                {
                    if (runtime.IsDisposed)
                        throw new ModelUnloadedException("The TRELLIS.2 model was unloaded while this request was queued; retry the request.");
                    Action<GenerationProgress> report = p =>
                    {
                        cancel.ThrowIfCancellationRequested();
                        progress?.Report(MeshProgress.Map(MeshModelIds.Trellis2, options.Texture, options.Grid, p));
                    };
                    if (options.Texture)
                    {
                        PbrPostProcessResult textured = runtime.Pipeline.GenerateTextured(image, options, report, cancel);
                        return new MeshResult { Data = Trellis2ImageTo3DPipeline.ToGlb(textured), Format = "glb" };
                    }

                    Mesh mesh = runtime.Pipeline.Generate(image, options, report, cancel);
                    cancel.ThrowIfCancellationRequested();
                    return new MeshResult { Data = GlbWriter.Write(mesh), Format = "glb" };
                }
                finally
                {
                    runtime.Gate.Release();
                }
            },
            cancel);
    }

    /// <summary>Pixal3D image to mesh: <see cref="MeshRequest.GridResolution"/> is the final dual-grid resolution (1024 or 1536; 0 is 1024; 512
    /// has no Pixal3D pipeline), <see cref="MeshRequest.FieldOfViewRadians"/> the camera; with <see cref="MeshRequest.Texture"/> it returns a textured PBR
    /// GLB; all checked with the image and seed before the checkpoints load.</summary>
    private Task<MeshResult> GeneratePixal3DAsync(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        ImageData source = request.Image!;
        Pixal3DOptions options = Pixal3DRequestMapper.ToOptions(request);
        Trellis2InputImage image = new() { Rgb = source.Rgb, Alpha = source.Alpha, Width = source.Width, Height = source.Height };

        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                Pixal3DRuntime runtime = GetOrLoadPixal3D(spec);
                void Report(GenerationProgress p)
                {
                    cancel.ThrowIfCancellationRequested();
                    progress?.Report(MeshProgress.Map(MeshModelIds.Pixal3D, options.Texture, options.Grid, p));
                }

                return RunGated(
                    runtime,
                    "Pixal3D",
                    cancel,
                    pipeline => options.Texture
                        ? Pixal3DImageTo3DPipeline.ToGlb(pipeline.GenerateTextured(image, options, Report, cancel))
                        : GlbWriter.Write(pipeline.Generate(image, options, Report, cancel)));
            },
            cancel);
    }

    /// <summary>
    /// SAM 3D Objects: the image's alpha plane is the mask of the object to lift, MoGe estimates the pointmap, and the result is a Gaussian-splat PLY in the object's own frame (the pose is
    /// logged, not stored in the file). The pipeline opens each checkpoint for its stage and releases it, so nothing stays loaded between requests; requests run one at a time.
    /// </summary>
    private Task<MeshResult> GenerateSam3dAsync(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        string directory = spec.LocalPath ?? throw new FileNotFoundException("No checkpoint folder found for 'sam3d-objects'. Download the catalog assets or supply the model directory as the local path.");
        if (!Sam3dObjectsPipeline.HasWeights(directory))
            throw new FileNotFoundException($"'{directory}' lacks SAM 3D checkpoints: ss_generator, ss_decoder, slat_generator and slat_decoder_gs (.safetensors or .ckpt) must all be there.");
        if (!Sam3dObjectsPipeline.HasMoge(directory))
            throw new FileNotFoundException($"'{directory}' lacks moge_vitl.safetensors, which estimates the scene's pointmap.");
        if (request.Mesh && !Sam3dObjectsPipeline.HasMeshDecoder(directory))
            throw new FileNotFoundException($"'{directory}' lacks slat_decoder_mesh.safetensors, which the mesh output needs.");
        Sam3dObjectsRequest job = Sam3dObjectsRequestMapper.ToRequest(request);
        int total = job.StructureSteps + job.SlatSteps;
        // The service outlives Dispose (the engine calls it to free memory and on a backend switch and keeps the instance), so a request is rejected only when a disposal happened after it was queued.
        int disposalsWhenQueued = Volatile.Read(ref _disposals);

        return Task.Run(
            async () =>
            {
                await _sam3dGate.WaitAsync(cancel).ConfigureAwait(false);
                try
                {
                    cancel.ThrowIfCancellationRequested();
                    if (Volatile.Read(ref _disposals) != disposalsWhenQueued)
                        throw new ModelUnloadedException("The service was disposed while this SAM 3D request was queued; retry the request.");
                    using Sam3dObjectsPipeline pipeline = new(_engine.Backend, directory);
                    Sam3dObjectsResult result = pipeline.Generate(
                        job,
                        line => Logs.Info($"[sam3d-objects] {line}"),
                        (stage, step) =>
                        {
                            cancel.ThrowIfCancellationRequested();
                            progress?.Report(MeshProgress.Plain(stage == "structure" ? step : job.StructureSteps + step, total, stage == "structure" ? "Structure flow" : "SLAT flow", step, stage == "structure" ? job.StructureSteps : job.SlatSteps, stage == "structure" ? 1 : 2, 2));
                        });
                    if (result.Mesh is { FaceCount: > 0 } meshResult)
                    {
                        Logs.Info($"[sam3d-objects] pose t=({result.Pose.TranslationX:F3}, {result.Pose.TranslationY:F3}, {result.Pose.TranslationZ:F3}) scale {result.Pose.ScaleX:F3}, mesh {meshResult.VertexCount} vertices and {meshResult.FaceCount} triangles from {result.Voxels} voxels");
                        return new MeshResult { Data = GlbWriter.Write(Sam3dObjectsMesh.Finish(Sam3dObjectsMesh.ToMesh(meshResult))), Format = "glb" };
                    }

                    if (result.Voxels == 0)
                        throw new InvalidOperationException("SAM 3D found no occupied voxel for this mask (try a larger or cleaner mask).");
                    if (request.Mesh)
                        throw new InvalidOperationException("SAM 3D's mesh extraction found no surface for this mask (try splats, or a larger or cleaner mask).");
                    if (result.Splats is not { Count: > 0 } splats)
                        throw new InvalidOperationException("SAM 3D found no occupied voxel for this mask (try a larger or cleaner mask).");
                    Logs.Info($"[sam3d-objects] pose t=({result.Pose.TranslationX:F3}, {result.Pose.TranslationY:F3}, {result.Pose.TranslationZ:F3}) scale {result.Pose.ScaleX:F3}, {splats.Count} splats from {result.Voxels} voxels");
                    return new MeshResult { Data = PlyWriter.WriteSplats(splats), Format = "ply" };
                }
                finally
                {
                    _sam3dGate.Release();
                }
            },
            cancel);
    }

    /// <summary>
    /// Idol: image to Gaussian splats. Each stage (DINOv3 and the VAE, the denoiser, the two decoders) loads its weights from the model folder, runs and releases them, so nothing stays loaded between
    /// requests and the pipeline fits a 12 GB card; requests run one at a time. The image's alpha plane is its matte; an image without one is matted by the engine's BiRefNet.
    /// </summary>
    private Task<MeshResult> GenerateIdolAsync(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel, string modelId)
    {
        string directory = IdolFolder(spec.LocalPath ?? throw new FileNotFoundException($"No model folder found for '{modelId}'. Download the catalog assets (`hartsy pull {modelId}`) or supply the model directory as the local path."));
        IdolOptions options = IdolRequestMapper.ToOptions(request, modelId);
        IReadOnlyList<string> missing = IdolImageTo3DPipeline.MissingFiles(directory, options.Turbo, options.Budget3D);
        if (missing.Count > 0)
            throw new FileNotFoundException($"'{directory}' lacks {modelId} files: {string.Join(", ", missing)}.");
        ImageData image = request.Image!;
        int steps = options.Steps == 0 ? (options.Turbo ? IdolTurboAdapters.DefaultSteps : IdolSampler.DefaultSteps) : options.Steps;
        int disposalsWhenQueued = Volatile.Read(ref _disposals);

        return Task.Run(
            async () =>
            {
                await _idolGate.WaitAsync(cancel).ConfigureAwait(false);
                MemoryReservation? vae = null;
                try
                {
                    cancel.ThrowIfCancellationRequested();
                    if (Volatile.Read(ref _disposals) != disposalsWhenQueued)
                        throw new ModelUnloadedException("The service was disposed while this Idol request was queued; retry the request.");
                    IdolHostAdmission? admission = _engine.Backend is HartsyInference.Core.Backends.Cpu.CpuBackend
                        ? IdolAdmission(directory) : null;
                    MemoryPolicy policy = RunMemory(modelId, request);
                    if (admission is null && RecipeMemoryAdmission.HostBound(policy)) MeshMemoryProfile.ValidatePolicy(policy);
                    using MemoryReservation? encoding = admission?.Reserve(_engine.HostMemoryProbe(), policy, cancel);
                    IdolImageTo3DPipeline pipeline = new(_engine.Backend, directory, MeshPreparationInternalMatter(), path =>
                    {
                        vae = admission?.BeforeVae(encoding!, _engine.HostMemoryProbe(), cancel);
                        return LoadFlux2Vae(path);
                    })
                    {
                        OnDinoLoaded = () =>
                        {
                            if (admission is not { } cpu) return;
                            cpu.DinoLoaded(encoding!);
                            IdolHostAdmission.Recheck(encoding!, _engine.HostMemoryProbe());
                        },
                        OnVaeLoaded = () =>
                        {
                            if (vae is not null) IdolHostAdmission.Recheck(vae, _engine.HostMemoryProbe());
                        },
                    };
                    HartsyInference.ThreeD.Geometry.GaussianSplatCloud splats = pipeline.Generate(
                        image.Rgb, image.Alpha, image.Width, image.Height, options,
                        (phase, stage, step, total) =>
                        {
                            cancel.ThrowIfCancellationRequested();
                            if (phase == IdolStage.Encoding && encoding is not null)
                            {
                                // Matting can change free room between admission and opening the encoder.
                                IdolHostAdmission.Recheck(encoding, _engine.HostMemoryProbe());
                            }
                            if (phase == IdolStage.Denoising && vae is not null)
                            {
                                vae.Dispose();
                                vae = null;
                            }
                            int index = (int)phase;
                            progress?.Report(MeshProgress.Plain(phase == IdolStage.Denoising ? step : phase < IdolStage.Denoising ? 0 : steps, steps, stage, step, total, index, 4));
                        },
                        line => Logs.Info($"[{modelId}] {line}"),
                        cancel);
                    Logs.Info($"[{modelId}] {splats.Count} splats");
                    return new MeshResult { Data = PlyWriter.WriteSplats(splats), Format = "ply" };
                }
                finally
                {
                    vae?.Dispose();
                    _idolGate.Release();
                }
            },
            cancel);
    }

    internal static IdolHostAdmission? IdolAdmission(string directory)
    {
        try
        {
            return IdolConditioningProfile.Read(directory) is { } profile ? new IdolHostAdmission(profile) : null;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException
            or FormatException or OverflowException or System.Text.Json.JsonException or UnsupportedModelException)
        {
            throw new MeshCheckpointReadException(ex, idol: true);
        }
    }

    /// <summary>The engine's shared matting model for images without alpha, or null when its checkpoint is not installed.</summary>
    private HartsyInference.ThreeD.Pipelines.Stages.IForegroundMatter? MeshPreparationInternalMatter()
        => _engine.MeshPreparationInternal.SharedMatter is { IsAvailable: true } matter ? matter : null;

    /// <summary>The folder the Idol family reads (the one holding <c>diffusion_models/</c>, <c>clip_vision/</c> and <c>vae/</c>). The model resolver returns the catalog's primary file (<c>diffusion_models/idol_fp16.safetensors</c>,
    /// or the Budget3D checkpoint beside it), which is one of the files, not the folder; every Idol file is one level below the install root, so this takes the path itself or its parent, whichever holds <c>diffusion_models/</c>
    /// (the walk stops there, so an unrelated <c>diffusion_models/</c> higher up is never taken). When neither does, it returns the file's folder (or the folder given), so the missing-files message names the install the caller meant.</summary>
    internal static string IdolFolder(string localPath)
    {
        string full = Path.GetFullPath(localPath);
        string start = File.Exists(full) ? Path.GetDirectoryName(full)! : full;
        string? parent = Path.GetDirectoryName(start.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        foreach (string? directory in new[] { start, parent })
        {
            if (directory is not null && Directory.Exists(Path.Combine(directory, "diffusion_models")))
                return directory;
        }

        return start;
    }

    /// <summary>Opens the FLUX.2 VAE file as the encoder Idol's conditioner needs.</summary>
    private static Flux2VaeEncoderHandle LoadFlux2Vae(string path)
    {
        Features.Flux2VaeComponents vae = Features.Flux2VaeComponents.Load(path, "idol");
        if (vae.Encoder is null)
        {
            vae.Dispose();
            throw new FileNotFoundException($"'{path}' has no VAE encoder; Idol needs the full FLUX.2 VAE file.");
        }

        return new Flux2VaeEncoderHandle(vae.Encoder, vae.BnMean, vae.BnVar, vae);
    }

    /// <summary>Runs one generation on <paramref name="runtime"/>, one at a time per loaded model; a queued request gives up when its own cancellation fires.</summary>
    private static MeshResult RunGated<TPipeline>(
        MatterGatedRuntime<TPipeline> runtime, string label, CancellationToken cancel, Func<TPipeline, byte[]> generate) where TPipeline : IDisposable
    {
        runtime.Gate.Wait(cancel);
        try
        {
            if (runtime.IsDisposed)
                throw new ModelUnloadedException($"The {label} model was unloaded while this request was queued; retry the request.");
            return new MeshResult { Data = generate(runtime.Pipeline), Format = "glb" };
        }
        finally
        {
            runtime.Gate.Release();
        }
    }

    /// <summary>Loads (or returns the cached) Pixal3D pipeline for <paramref name="spec"/>.</summary>
    private Pixal3DRuntime GetOrLoadPixal3D(ModelSpec spec)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                "No checkpoint found for 'pixal3d'. Download the catalog assets (naf_release.pth included) or supply the model directory as the local path.");
        }
        lock (_gate)
        {
            if (_pixal3d.TryGetValue(spec.LocalPath, out Pixal3DRuntime? cached))
                return cached;
            try
            {
                Pixal3DRuntime runtime = Pixal3DRuntime.Load(_engine.Backend, spec.LocalPath, _engine.MeshPreparationInternal.SharedMatter);
                _pixal3d[spec.LocalPath] = runtime;
                return runtime;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to load the 'pixal3d' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    /// <summary>Loads (or returns the cached) TRELLIS.2 pipeline for <paramref name="spec"/>.</summary>
    private Trellis2Runtime GetOrLoadTrellis2(ModelSpec spec)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                "No checkpoint found for 'trellis2'. Download the catalog assets or supply the model directory as the local path.");
        }
        lock (_gate)
        {
            if (_trellis2.TryGetValue(spec.LocalPath, out Trellis2Runtime? cached))
                return cached;
            try
            {
                Trellis2Runtime runtime = Trellis2Runtime.Load(_engine.Backend, spec.LocalPath, _engine.MeshPreparationInternal.SharedMatter);
                _trellis2[spec.LocalPath] = runtime;
                return runtime;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to load the 'trellis2' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    /// <summary>The lower-case catalog id a spec names.</summary>
    internal static string IdOf(ModelSpec spec) => (spec.Catalog?.Id ?? spec.Requested ?? string.Empty).ToLowerInvariant();

    /// <summary>Whether the BiRefNet matting checkpoint that mattes images without alpha is installed right now.</summary>
    internal static bool MatterAvailable() =>
        Trellis2Runtime.MatterAvailable(RepoPaths.ModelsRoot());

    private static bool IsHairDeck(ModelSpec spec) =>
        IdOf(spec) == MeshModelIds.HairDeck;

    /// <summary>One HairDeck request: the preprocessing of the image, then the image model; the GLB carries the chains when they were made.</summary>
    private byte[] GenerateHairDeck(ModelSpec spec, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        HairDeckOptions options = HairDeckRequestMapper.ToOptions(request);
        HairDeckRuntime runtime = GetOrLoadHairDeck(spec);
        // One run at a time per loaded model: the Vision models and the image model are not shared-safe, and a disposal
        // waits for the run in progress. A queued request gives up when its own cancellation fires.
        runtime.Gate.Wait(cancel);
        try
        {
            if (runtime.IsDisposed)
            {
                throw new ModelUnloadedException("The HairDeck model was unloaded while this request was queued; retry the request.");
            }
            return RunHairDeck(runtime, options, request, progress, cancel);
        }
        finally
        {
            runtime.Gate.Release();
        }
    }

    private byte[] RunHairDeck(HairDeckRuntime runtime, HairDeckOptions options, MeshRequest request, IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        HairDeckSourceImage source = HairDeckSourceImage.Create(request.Image!.Rgb, request.Image.Alpha, request.Image.Width, request.Image.Height);
        // A request cancelled while it queued for the gate must not start SAM 3 and BiRefNet.
        cancel.ThrowIfCancellationRequested();
        int chainSteps = options.Chains ? HairDeckCore.ChainSteps : 0;
        int total = 2 + options.Steps + chainSteps;
        int stages = options.Chains ? 4 : 3;
        HairDeckPreprocessResult prep = runtime.Preprocessor.Process(source, cancel, name =>
            progress?.Report(MeshProgress.Plain(name == HairDeckPreprocessor.SegmentStage ? 0 : 1, total, name, 0, 1, name == HairDeckPreprocessor.SegmentStage ? 1 : 2, stages)));
        foreach (string note in prep.Notes)
        {
            // input_alpha only records that the input's alpha was applied as a mask; it does not degrade the result.
            if (note == "input_alpha")
            {
                Logs.Info("HairDeck: input alpha applied as a mask.");
            }
            else
            {
                Logs.Warning($"HairDeck: {note}");
            }
        }

        cancel.ThrowIfCancellationRequested();
        HairDeckResult result = runtime.Model.Generate(prep.Input, options, cancel, (stage, done, count) =>
            progress?.Report(MeshProgress.Plain(
                2 + (stage == HairDeckCore.CardStage ? 0 : options.Steps) + done, total, stage, done, count, stage == HairDeckCore.CardStage ? 3 : 4, stages)));
        if (!result.HasCards)
        {
            throw new InvalidOperationException("No hair cards were generated for this image. Try another seed or another image.");
        }

        if (options.Chains && !result.HasChains)
        {
            throw new InvalidOperationException("Chains were requested but the chain model produced none; no partial result is returned.");
        }

        if (options.Rigged)
        {
            return HairDeckGlbExport.WriteRigged(result, prep.Input.HairBaseColorSrgb);
        }

        return HairDeckGlbExport.Write(result, prep.Input.HairBaseColorSrgb, options.Chains);
    }

    /// <summary>Loads (or returns the cached) HairDeck stack for <paramref name="spec"/>: the model directory is the one holding its config.json.</summary>
    private HairDeckRuntime GetOrLoadHairDeck(ModelSpec spec)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                "No checkpoint found for 'hairdeck'. Download the catalog assets or supply the model directory as the local path.");
        }

        string modelRoot = HairDeckModel.ResolveModelRoot(spec.LocalPath);
        string visionRoot = ModelFolders.Under(RepoPaths.ModelsRoot(), ModelFolders.Vision);
        string key = $"{modelRoot}|{visionRoot}";
        lock (_gate)
        {
            if (_hairDecks.TryGetValue(key, out HairDeckRuntime? cached))
            {
                return cached;
            }

            HairDeckRuntime runtime = HairDeckRuntime.Load(_engine.Backend, modelRoot, visionRoot);
            _hairDecks[key] = runtime;
            return runtime;
        }
    }

    /// <summary>Price the retained representation on a hit. A missing checkpoint or VAE is reported by
    /// mesh asset validation and must not make a planning request open a missing file.</summary>
    internal (Hunyuan3DHostProfile Profile, bool Cached)? ShapeLoad(ModelSpec spec)
    {
        if (spec.LocalPath is not string path) return null;
        lock (_gate)
        {
            if (_pipelines.TryGetValue(ImageKey(IdOf(spec), spec), out LoadedMesh? loaded))
                return loaded.ShapeProfile is { } cached ? (cached, true) : null;
        }
        if (!File.Exists(path) && !Directory.Exists(path)) return null;
        try
        {
            return Hunyuan3DHostProfile.ReadForAdmission(path, FlashVdmVaeDirectory(spec)) is { } profile ? (profile, false) : null;
        }
        catch (FileNotFoundException)
        {
            return null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or FormatException or OverflowException
            or UnsupportedModelException || ex.GetType() == typeof(HartsyInferenceException))
        {
            throw new MeshCheckpointReadException(ex);
        }
    }

    /// <summary>Loads (or returns the cached) image-to-3D pipeline for <paramref name="spec"/>.</summary>
    private LoadedMesh GetOrLoad(ModelSpec spec, string id, MeshRequest request, CancellationToken cancel)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Supply its model directory or checkpoint "
                + "as the local path.");
        }
        lock (_gate)
        {
            string key = ImageKey(id, spec);
            if (_pipelines.TryGetValue(key, out LoadedMesh? cached))
            {
                return cached;
            }
            if (!MeshModelIds.ImageToMesh.Contains(id))
            {
                throw new NotSupportedException(
                    $"3D model '{id}' has no wired image pipeline; supported: {string.Join(", ", MeshModelIds.Described)}.");
            }
            try
            {
                LoadedMesh loaded;
                if (MeshModelIds.Hunyuan3D.Contains(id))
                {
                    cancel.ThrowIfCancellationRequested();
                    Hunyuan3DShapeFiles files = Hunyuan3DShapeFiles.Resolve(spec.LocalPath, FlashVdmVaeDirectory(spec));
                    Hunyuan3DHostProfile? profile = Hunyuan3DHostProfile.ReadForAdmission(files);
                    // Matting, a wait behind another loader or a changed checkpoint can invalidate the preview.
                    using MemoryReservation? lease = profile?.Reserve(_engine.HostMemoryProbe(),
                        RunMemory(id, request), cancel, cached: false,
                        workspace: profile?.Workspace(request.GridResolution, _engine.Backend.Device.IsCpu,
                            EngineKnobs.Hy3dVaeChunk.Value, cached: false));
                    Hunyuan3DShapePipeline hunyuan = Hunyuan3DShapePipeline.LoadFromFiles(_engine.Backend, files);
                    loaded = new LoadedMesh(hunyuan, (image, report, token) => hunyuan.Generate(image, report, token))
                    {
                        ShapeProfile = profile,
                    };
                }
                else if (id == "trellis")
                {
                    TrellisImageTo3DPipeline trellis = TrellisImageTo3DPipeline.LoadFromPath(_engine.Backend, spec.LocalPath);
                    loaded = new LoadedMesh(trellis, (image, report, _) => trellis.Generate(image, report));
                }
                else if (id == "triposr")
                {
                    TripoSrPipeline triposr = TripoSrPipeline.LoadFromPath(_engine.Backend, spec.LocalPath);
                    loaded = new LoadedMesh(triposr, (image, report, _) => triposr.Generate(image, report));
                }
                else
                {
                    // Unreachable while MeshModelIds.ImageToMesh matches these branches; a new id must get its own branch.
                    throw new System.Diagnostics.UnreachableException($"No loader wired for image 3D model '{id}'.");
                }
                _pipelines[key] = loaded;
                return loaded;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to load the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    private static ModelAsset? FlashVdmAsset(ModelSpec spec) =>
        spec.Catalog?.Assets?.FirstOrDefault(a => a.Role == Registry.ModelCatalog.Hunyuan3DFlashVdmVaeRole);

    /// <summary>The turbo VAE folder of a build whose catalog assets carry one (Turbo decodes with FlashVDM), else null.</summary>
    private static string? FlashVdmVaeDirectory(ModelSpec spec)
    {
        ModelAsset? vae = FlashVdmAsset(spec);
        if (vae is null)
            return null;
        string? located = ModelDownloader.FindExisting(vae, ignoreCase: false) ?? ModelDownloader.FindExisting(vae, ignoreCase: true);
        return located is null
            ? throw new FileNotFoundException($"'{spec.Catalog!.Id}' decodes with FlashVDM and needs its turbo VAE; fetch it with `hartsy pull {spec.Catalog.Id}`.")
            : Path.GetDirectoryName(located);
    }

    /// <summary>Converts the wire prompt to the pipeline's prompt, checking that exactly one kind is given.</summary>
    internal static CoLa3DPrompt ToCoLa3DPrompt(SceneMeshPrompt prompt)
    {
        if ((prompt.Masks is null) == (prompt.Points is null))
            throw new ArgumentException("A scene prompt gives masks or points, not both and not neither.", nameof(prompt));
        return prompt.Masks is null ? PointPrompt(prompt.Points!) : MaskPrompt(prompt.Masks);
    }

    private static CoLa3DPrompt PointPrompt(IReadOnlyList<ScenePoint> points)
    {
        float[] flat = new float[points.Count * 3];
        for (int i = 0; i < points.Count; i++)
        {
            flat[i * 3] = points[i].X;
            flat[i * 3 + 1] = points[i].Y;
            flat[i * 3 + 2] = points[i].Z;
        }

        return new CoLa3DPrompt { Queries = points.Count, Points = flat };
    }

    private static CoLa3DPrompt MaskPrompt(IReadOnlyList<ScenePromptMask> masks)
    {
        if (masks.Count == 0)
            throw new ArgumentException("A mask prompt names at least one object.", nameof(masks));
        for (int i = 0; i < masks.Count; i++)
        {
            if (masks[i] is null || masks[i].Coverage is null)
                throw new ArgumentException($"Mask {i} has no coverage bytes.", nameof(masks));
        }
        int width = masks[0].Width, height = masks[0].Height;
        // Multiply in long: a plane that wraps an int could pass the length checks and then allocate a huge tensor later.
        long planeLong = (long)width * height;
        if (planeLong < 0 || planeLong > int.MaxValue / masks.Count)
        {
            throw new ArgumentException(
                $"Mask prompt sizes are out of range: {masks.Count} masks of {width}x{height} must fit one {int.MaxValue}-byte buffer.",
                nameof(masks));
        }

        int plane = (int)planeLong;
        byte[] coverage = new byte[masks.Count * plane];
        for (int i = 0; i < masks.Count; i++)
        {
            ScenePromptMask mask = masks[i];
            if (mask.Width != width || mask.Height != height || mask.Coverage.Length != plane)
                throw new ArgumentException($"Mask {i} must be {width}x{height} with {plane} coverage bytes.", nameof(masks));
            mask.Coverage.CopyTo(coverage, i * plane);
        }

        return new CoLa3DPrompt { Queries = masks.Count, MaskCoverage = coverage, MaskHeight = height, MaskWidth = width };
    }

    /// <summary>Loads (or returns the cached) scene pipeline for <paramref name="spec"/> and decomposer variant.</summary>
    private CoLa3DPipeline GetOrLoadScene(ModelSpec spec, string id, CoLa3DConfig.QuerySourceKind source)
    {
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for 3D model '{spec.Requested}'. Supply its model directory as the local path.");
        }
        string key = SceneKey(spec.LocalPath, source);
        lock (_gate)
        {
            if (_scenePipelines.TryGetValue(key, out CoLa3DPipeline? cached))
            {
                return cached;
            }
            try
            {
                CoLa3DPipeline pipeline = CoLa3DPipeline.LoadFromPath(_engine.Backend, spec.LocalPath, source);
                _scenePipelines[key] = pipeline;
                return pipeline;
            }
            catch (Exception ex)
            {
                Logs.Error($"Failed to load the '{id}' 3D pipeline from {spec.LocalPath}", ex);
                throw;
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // A SAM 3D run builds its pipeline on the engine's backend: count the disposal (a request queued before it is then rejected, one queued after it runs) and wait for the run in
        // progress, which can take minutes, as a HairDeck disposal does.
        Interlocked.Increment(ref _disposals);
        _idolGate.Wait();
        _idolGate.Release();
        _sam3dGate.Wait();
        _sam3dGate.Release();

        // Take the entries out under the lock, then dispose outside it: a HairDeck disposal waits for a run in progress,
        // and holding the lock meanwhile would stall every other model load.
        List<LoadedMesh> pipelines;
        List<CoLa3DPipeline> scenePipelines;
        List<UniRigPipeline> rigPipelines;
        List<HunyuanPaintLoader> paintPipelines;
        List<LoadedPart> partPipelines;
        List<Hunyuan3DOmniPipeline> omniPipelines;
        List<HairDeckRuntime> hairDecks;
        List<Trellis2Runtime> trellis2Runtimes;
        List<Pixal3DRuntime> pixal3dRuntimes;
        List<string> countedKeys;
        lock (_gate)
        {
            countedKeys = [.. Resident().Where(r => HasNoRunGate(r.Kind)).Select(r => MeshRunCounter.KeyOf(r.Kind, r.Key))];
            pipelines = _pipelines.Values.ToList();
            scenePipelines = _scenePipelines.Values.ToList();
            rigPipelines = _rigPipelines.Values.ToList();
            paintPipelines = _paintPipelines.Values.ToList();
            partPipelines = _partPipelines.Values.ToList();
            omniPipelines = _omniPipelines.Values.ToList();
            _xpartPipelines.Clear(); // XPartPipeline holds no resources: each run loads and releases its checkpoints
            hairDecks = _hairDecks.Values.ToList();
            trellis2Runtimes = _trellis2.Values.ToList();
            pixal3dRuntimes = _pixal3d.Values.ToList();
            _pipelines.Clear();
            _scenePipelines.Clear();
            _rigPipelines.Clear();
            _paintPipelines.Clear();
            _partPipelines.Clear();
            _omniPipelines.Clear();
            _hairDecks.Clear();
            _trellis2.Clear();
            _pixal3d.Clear();
        }
        // The pipelines without a run gate wait for the counted runs on them, and so does a run that holds no pipeline (X-Part loads its checkpoints for the run); the gated runtimes below wait on their own gate.
        _runs.WhenIdle([.. countedKeys, .. _runs.ActiveKeys()], () =>
        {
            foreach (LoadedMesh loaded in pipelines)
                loaded.Pipeline.Dispose();
            foreach (CoLa3DPipeline pipeline in scenePipelines)
                pipeline.Dispose();
            foreach (UniRigPipeline pipeline in rigPipelines)
                pipeline.Dispose();
            foreach (HunyuanPaintLoader loader in paintPipelines)
                loader.Dispose();
            foreach (LoadedPart pipeline in partPipelines)
                pipeline.Dispose();
            foreach (Hunyuan3DOmniPipeline pipeline in omniPipelines)
                pipeline.Dispose();
        });
        foreach (HairDeckRuntime runtime in hairDecks)
        {
            runtime.Dispose();
        }
        foreach (Trellis2Runtime runtime in trellis2Runtimes)
        {
            runtime.Dispose();
        }
        foreach (Pixal3DRuntime runtime in pixal3dRuntimes)
        {
            runtime.Dispose();
        }
    }

    /// <summary>A loaded image-to-3D pipeline plus its uniform generate entry point, so the service does not branch on the concrete pipeline type per request.</summary>
    private sealed class LoadedMesh
    {
        /// <summary>Wraps <paramref name="pipeline"/> with its <paramref name="generate"/> entry point.</summary>
        public LoadedMesh(IDisposable pipeline, Func<ImageTo3DRequest, Action<GenerationProgress>?, CancellationToken, ThreeDResult> generate)
        {
            Pipeline = pipeline;
            if (pipeline is Hunyuan3DShapePipeline) ShapeGate = new(1, 1);
            Generate = generate;
        }

        // The Hunyuan DiT replays into fixed graph buffers. Keep those private to one request
        // until the forward finishes. The run counter protects this pipeline during the wait.
        public SemaphoreSlim? ShapeGate { get; }

        public Hunyuan3DHostProfile? ShapeProfile { get; init; }

        /// <summary>The loaded pipeline, owned by the service.</summary>
        public IDisposable Pipeline { get; }

        /// <summary>Runs one image-to-mesh request; the token reaches the pipelines that can stop inside a stage (Hunyuan3D), the others stop through the progress callback.</summary>
        public Func<ImageTo3DRequest, Action<GenerationProgress>?, CancellationToken, ThreeDResult> Generate { get; }
    }
}
