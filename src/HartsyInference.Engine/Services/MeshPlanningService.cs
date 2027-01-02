using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Answers <see cref="IMeshPlanningService"/> from the model profiles, the request validator, the catalog and the device, without loading weights.</summary>
public sealed class MeshPlanningService : IMeshPlanningService
{
    private readonly MemoryEstimationService _memory;
    private readonly IMeshAssetService _assets;

    internal MeshPlanningService(MemoryEstimationService memory, IMeshAssetService assets)
    {
        _memory = memory;
        _assets = assets;
    }

    /// <inheritdoc/>
    public IReadOnlyList<MeshModelDescriptor> DescribeAll() => [.. MeshModelIds.Described.Select(Describe)];

    /// <inheritdoc/>
    public MeshModelDescriptor Describe(string modelId) => DescriptorOf(modelId);

    /// <summary>The descriptor of <paramref name="modelId"/>; the service holds no state, so a generation reads it too.</summary>
    internal static MeshModelDescriptor DescriptorOf(string modelId)
    {
        ArgumentNullException.ThrowIfNull(modelId);
        string id = modelId.ToLowerInvariant();
        MeshModelProfile profile = MeshModelProfiles.Find(id)
            ?? throw new NotSupportedException($"3D model '{modelId}' has no wired pipeline; supported: {string.Join(", ", MeshModelIds.Described)}.");
        CatalogEntry? catalog = ModelCatalog.Find(id);
        return new MeshModelDescriptor
        {
            Id = profile.Id,
            DisplayName = catalog?.DisplayName ?? profile.Id,
            Input = profile.Input,
            Outputs = profile.Outputs,
            Status = catalog?.Status ?? ModelStatus.Structural,
            Fields = profile.Fields.ToDictionary(field => field.Name, StringComparer.Ordinal),
            Presets = profile.Presets,
            Licence = profile.Licence with { GatedRepos = GatedRepos(catalog) },
            Cost = profile.Cost,
            Note = profile.Note,
        };
    }

    /// <inheritdoc/>
    public Task<MeshPlan> PlanAsync(ModelSpec spec, MeshRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        cancel.ThrowIfCancellationRequested();
        string id = MeshService.IdOf(spec);
        MeshModelDescriptor descriptor = Describe(id);
        MeshRequest resolved = MeshQualityPresets.Resolve(id, request);
        List<MeshPlanIssue> issues = [];
        try
        {
            MeshRequestValidator.Validate(id, resolved, MeshService.MatterAvailable());
        }
        catch (Exception ex) when (ex is NotSupportedException or ArgumentException or HartsyInferenceException)
        {
            issues.Add(Rejection(ex, descriptor));
        }
        AddIgnoredFieldWarnings(request, descriptor, issues);
        MeshAssetStatus assets = _assets.GetStatus(spec);
        AddAssetIssues(spec, assets, issues);
        MemoryFit memory;
        try
        {
            memory = _memory.AssessMesh(spec, resolved, request.Vram, out bool requiresFit);
            if (memory.Verdict == MemoryFitVerdict.Infeasible)
                issues.Add(new MeshPlanIssue { Code = "mesh.memory.infeasible", Severity = MeshPlanIssueSeverity.Error, Message = memory.Reason });
            else if (memory.Verdict == MemoryFitVerdict.Unknown && requiresFit)
                issues.Add(UnsupportedMemory(memory.Reason));
        }
        catch (MeshCheckpointReadException ex)
        {
            issues.Add(new MeshPlanIssue { Code = "mesh.model.unreadable", Severity = MeshPlanIssueSeverity.Error, Message = ex.Message });
            memory = new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = Core.Memory.Vram.VramTier.Auto, Reason = ex.Message };
        }
        catch (ArgumentOutOfRangeException ex) when (ex.ParamName == "grid")
        {
            // The request validator may have stopped at a missing input before it reached the grid.
            if (!issues.Any(issue => issue.Field == nameof(MeshRequest.GridResolution)))
                issues.Add(Rejection(ex.ForField(nameof(MeshRequest.GridResolution)), descriptor));
            memory = new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = Core.Memory.Vram.VramTier.Auto, Reason = ex.Message };
        }
        catch (NotSupportedException ex)
        {
            memory = new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = Core.Memory.Vram.VramTier.Auto, Reason = ex.Message };
            issues.Add(UnsupportedMemory(ex.Message));
        }
        return Task.FromResult(new MeshPlan
        {
            Model = spec,
            Descriptor = descriptor,
            Settings = Settings(request, descriptor, resolved),
            Issues = issues,
            Assets = assets,
            Memory = memory,
        });
    }

    private static MeshPlanIssue UnsupportedMemory(string reason) =>
        new() { Code = "mesh.memory.unsupported", Severity = MeshPlanIssueSeverity.Error, Message = reason };

    private static string[] GatedRepos(CatalogEntry? catalog) =>
        catalog is null ? [] : [.. catalog.Assets.Where(MeshAssetService.IsGated).Select(asset => asset.Repo).Distinct()];

    private static MeshPlanIssue Rejection(Exception error, MeshModelDescriptor descriptor)
    {
        string code = error switch
        {
            NotSupportedException => "mesh.request.unsupported",
            HartsyInferenceException => "mesh.request.rejected",
            _ => "mesh.request.invalid",
        };
        string? field = MeshFieldTag.FieldOf(error)
            ?? descriptor.Fields.Keys.OrderByDescending(name => name.Length).FirstOrDefault(name => error.Message.Contains(name, StringComparison.Ordinal));
        return new MeshPlanIssue { Code = code, Severity = MeshPlanIssueSeverity.Error, Message = error.Message, Field = field };
    }

    private static void AddIgnoredFieldWarnings(MeshRequest request, MeshModelDescriptor descriptor, List<MeshPlanIssue> issues)
    {
        // A field that already has an error is not also reported as ignored: the error says what is wrong with it.
        foreach (MeshFieldSpec field in descriptor.Fields.Values.Where(f => f.Access == MeshFieldAccess.Ignored && IsSet(request, f.Name) && !issues.Any(i => i.Field == f.Name && i.Severity == MeshPlanIssueSeverity.Error)))
        {
            issues.Add(new MeshPlanIssue
            {
                Code = "mesh.field.ignored",
                Severity = MeshPlanIssueSeverity.Warning,
                Message = $"'{descriptor.Id}' ignores {field.Name}. {field.Note}".TrimEnd(),
                Field = field.Name,
            });
        }
    }

    /// <summary>One warning per absent file (the loader may find a model path the catalog does not know, so an absent file does not block), with what to do when the engine cannot fetch it; an error when no checkpoint resolved at all.</summary>
    private static void AddAssetIssues(ModelSpec spec, MeshAssetStatus status, List<MeshPlanIssue> issues)
    {
        if (spec.LocalPath is null)
        {
            issues.Add(new MeshPlanIssue
            {
                Code = "mesh.model.not_installed",
                Severity = MeshPlanIssueSeverity.Error,
                Message = status.ModelBlocker is MeshAssetBlocker whole
                    ? $"No checkpoint was found for '{spec.Requested}'. {whole.Message}"
                    : $"No checkpoint was found for '{spec.Requested}'; fetch its catalog files or supply the model path.",
            });
        }
        foreach (MeshAssetInfo asset in status.Missing)
        {
            // An explicit part folder never falls back to the catalog. Keep the original
            // validation error primary when the request itself was already rejected.
            bool missingPart = status.ModelId == MeshModelIds.P3Sam && spec.LocalPath is not null && asset.Required;
            issues.Add(new MeshPlanIssue
            {
                Code = asset.Blocker is null ? "mesh.artifact.missing" : "mesh.artifact.blocked",
                Severity = missingPart && !issues.Any(i => i.Severity == MeshPlanIssueSeverity.Error)
                    ? MeshPlanIssueSeverity.Error : MeshPlanIssueSeverity.Warning,
                Message = missingPart ? MeshService.MissingPartCheckpoint
                    : asset.Instructions ?? $"{asset.Role} ({asset.RelativePath}) is not installed; fetch the model's files.",
            });
        }
    }

    private static bool IsSet(MeshRequest request, string name) => name switch
    {
        nameof(MeshRequest.Steps) => request.Steps != 0,
        nameof(MeshRequest.GridResolution) => request.GridResolution != 0,
        nameof(MeshRequest.Seed) => request.Seed >= 0,
        nameof(MeshRequest.FieldOfViewRadians) => request.FieldOfViewRadians is not null,
        nameof(MeshRequest.Samples) => request.Samples != 1,
        nameof(MeshRequest.Colors) => request.Colors is not null,
        nameof(MeshRequest.Chains) => request.Chains is not null,
        nameof(MeshRequest.Rigged) => request.Rigged,
        nameof(MeshRequest.Texture) => request.Texture,
        nameof(MeshRequest.TextureSize) => request.TextureSize != 0,
        nameof(MeshRequest.DecimationTarget) => request.DecimationTarget != 0,
        nameof(MeshRequest.Preprocess) => request.Preprocess != MeshPreprocess.None,
        nameof(MeshRequest.PreviewTriangles) => request.PreviewTriangles != 0,
        nameof(MeshRequest.Frame) => request.Frame != MeshFrame.Native,
        nameof(MeshRequest.Mesh) => request.Mesh,
        nameof(MeshRequest.Control) => request.Control is not null,
        nameof(MeshRequest.Quality) => request.Quality != MeshQuality.Default,
        nameof(MeshRequest.Remesh) => request.Remesh is not null,
        nameof(MeshRequest.Guidance) => request.Guidance is not null,
        nameof(MeshRequest.SplatCount) => request.SplatCount != 0,
        nameof(MeshRequest.Framing) => request.Framing != MeshFraming.Object,
        nameof(MeshRequest.TokenBudget) => request.TokenBudget is not null,
        _ => false,
    };

    /// <summary>What will run for each tunable field, and whether the caller or the model chose it.</summary>
    internal static IReadOnlyDictionary<string, ResolvedParameter> Settings(MeshRequest request, MeshModelDescriptor descriptor, MeshRequest? resolved = null)
    {
        Dictionary<string, ResolvedParameter> settings = new(StringComparer.Ordinal);
        foreach (MeshFieldSpec field in descriptor.Fields.Values.Where(f => f.Access == MeshFieldAccess.Used))
        {
            bool set = IsSet(request, field.Name);
            int? preset = set ? null : MeshQualityPresets.Supplied(descriptor.Presets.GetValueOrDefault(request.Quality), request, field.Name, MeshQualityPresets.TakesRemesh(descriptor.Id));
            // A preset value equal to the model's own default changes nothing, so the plan does not credit the preset with it.
            ResolvedParameter parameter = set
                ? new ResolvedParameter(Requested(request, field.Name), ParameterSource.UserOverride)
                : preset is int value && value.ToString(System.Globalization.CultureInfo.InvariantCulture) != field.Default
                    ? new ResolvedParameter(value.ToString(System.Globalization.CultureInfo.InvariantCulture), ParameterSource.ProfileDefault, $"the {request.Quality} preset")
                    : new ResolvedParameter(field.Name switch
                    {
                        nameof(MeshRequest.Remesh) => MeshRemesh.Effective(resolved ?? request, descriptor.Id).ToString().ToLowerInvariant(),
                        nameof(MeshRequest.DecimationTarget) when !request.Texture => "0",
                        _ => field.Default,
                    }, ParameterSource.RecipeDefault);
            settings[field.Name] = parameter;
        }
        return settings;
    }

    private static string? Requested(MeshRequest request, string name) => name switch
    {
        nameof(MeshRequest.Steps) => request.Steps.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.GridResolution) => request.GridResolution.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Seed) => request.Seed.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.FieldOfViewRadians) => request.FieldOfViewRadians?.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Samples) => request.Samples.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Colors) => request.Colors?.ToString().ToLowerInvariant(),
        nameof(MeshRequest.Chains) => request.Chains?.ToString().ToLowerInvariant(),
        nameof(MeshRequest.Rigged) => request.Rigged.ToString().ToLowerInvariant(),
        nameof(MeshRequest.Texture) => request.Texture.ToString().ToLowerInvariant(),
        nameof(MeshRequest.TextureSize) => request.TextureSize.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.DecimationTarget) => request.DecimationTarget.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Preprocess) => request.Preprocess.ToString(),
        nameof(MeshRequest.PreviewTriangles) => request.PreviewTriangles.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Frame) => request.Frame.ToString(),
        nameof(MeshRequest.Mesh) => request.Mesh.ToString().ToLowerInvariant(),
        nameof(MeshRequest.Control) => request.Control?.Kind.ToString(),
        nameof(MeshRequest.Quality) => request.Quality.ToString(),
        nameof(MeshRequest.Remesh) => request.Remesh?.ToString().ToLowerInvariant(),
        nameof(MeshRequest.Guidance) => request.Guidance?.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.SplatCount) => request.SplatCount.ToString(System.Globalization.CultureInfo.InvariantCulture),
        nameof(MeshRequest.Framing) => request.Framing.ToString(),
        nameof(MeshRequest.TokenBudget) => request.TokenBudget?.ToString("R", System.Globalization.CultureInfo.InvariantCulture),
        _ => null,
    };
}
