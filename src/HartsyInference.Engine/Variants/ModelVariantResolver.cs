using System.Collections.Concurrent;
using HartsyInference.Core.Logging;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Variants;

/// <summary>Resolves which <see cref="ModelVariant"/> of a family a checkpoint is, from the strongest evidence
/// available: the weights, then the caller's hint, then the file's metadata, then (as a logged guess) its file name,
/// then the family default. Results are memoised per file state and hints, and each distinct decision is logged
/// once.</summary>
public static class ModelVariantResolver
{
    /// <summary>SAI ModelSpec key SwarmUI classifies by, and that the engine stamps on artifacts it writes.</summary>
    public const string ArchitectureMetadataKey = "modelspec.architecture";

    /// <summary>The engine's own variant stamp (<c>ArtifactProvenance.ModelId</c>).</summary>
    public const string ModelIdMetadataKey = "hartsy.model_id";

    /// <summary>Prefix marking a filename token that must be absent (<c>!base</c>).</summary>
    public const char ExcludePrefix = '!';

    private static readonly char[] TokenSeparators = ['-', '_', '.', ' '];
    private static readonly ConcurrentDictionary<string, ResolvedModelVariant> Resolved = new(StringComparer.Ordinal);

    /// <summary>Resolves <paramref name="evidence"/> against <paramref name="catalog"/>, reading the checkpoint header once per file state.</summary>
    public static ResolvedModelVariant Resolve(ModelVariantCatalog catalog, ModelVariantEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        ArgumentNullException.ThrowIfNull(evidence);
        string key = CacheKey(catalog, evidence);
        if (Resolved.TryGetValue(key, out ResolvedModelVariant? cached))
        {
            return cached;
        }
        ResolvedModelVariant result = Classify(catalog, CheckpointProbe.Read(evidence.CheckpointPath), evidence.Hints);
        if (Resolved.TryAdd(key, result))
        {
            Report(result, evidence.CheckpointPath);
        }
        return result;
    }

    /// <summary>The pure decision: no I/O, no logging, no cache.</summary>
    public static ResolvedModelVariant Classify(ModelVariantCatalog catalog, CheckpointProbe probe, IReadOnlyList<string?> hints)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        ArgumentNullException.ThrowIfNull(probe);
        ArgumentNullException.ThrowIfNull(hints);
        (ModelVariant? hinted, string? hint) = FindHinted(catalog, hints);
        foreach (ModelVariant variant in catalog.Variants)
        {
            if (variant.HasStructuralRule && probe.HasAllKeys(variant.StructuralMarkers) && (variant.StructuralMatch?.Invoke(probe) ?? true))
            {
                if (hinted?.FineTuneOf == variant.Id)
                {
                    return new ResolvedModelVariant(catalog.FamilyId, hinted, ModelVariantSource.CallerHint, $"hint '{hint}'");
                }
                // A fine-tune the weights cannot tell from this base is named by its release's manifest, then its file or
                // folder, when no hint picked a different variant: a host that only knows the base's class (or a local path)
                // would otherwise run the base. A hint naming a fine-tune of another base (OVB 9B on 4B weights) is
                // contradicted by the weights, but still asks for a fine-tune: this base's fine-tunes are tried for it.
                bool otherBasesFineTune = hinted?.FineTuneOf is not null && !ReferenceEquals(hinted, variant);
                if (hinted is null || ReferenceEquals(hinted, variant) || otherBasesFineTune)
                {
                    ResolvedModelVariant? byName = FineTuneByManifest(catalog, variant, probe) ?? FineTuneByFilename(catalog, variant, probe);
                    if (byName is not null)
                    {
                        return otherBasesFineTune ? byName with { OverriddenHint = hint } : byName;
                    }
                }
                string evidence = variant.StructuralMarkers.Count > 0
                    ? "tensor " + string.Join(", ", variant.StructuralMarkers) : "weight structure";
                return new ResolvedModelVariant(catalog.FamilyId, variant, ModelVariantSource.Structure, evidence)
                {
                    OverriddenHint = hinted is not null && !ReferenceEquals(hinted, variant) ? hint : null,
                };
            }
        }
        if (hinted is not null)
        {
            return new ResolvedModelVariant(catalog.FamilyId, hinted, ModelVariantSource.CallerHint, $"hint '{hint}'");
        }
        string? architecture = probe.GetMetadata(ArchitectureMetadataKey);
        string? modelId = probe.GetMetadata(ModelIdMetadataKey);
        foreach (ModelVariant variant in catalog.Variants)
        {
            if (variant.StructureRequired)
            {
                continue;
            }
            if (architecture is not null && variant.MetadataClassIds.Contains(architecture, StringComparer.OrdinalIgnoreCase))
            {
                return new ResolvedModelVariant(catalog.FamilyId, variant, ModelVariantSource.Metadata,
                    $"{ArchitectureMetadataKey}={architecture}");
            }
            if (modelId is not null && string.Equals(modelId, variant.Id, StringComparison.OrdinalIgnoreCase))
            {
                return new ResolvedModelVariant(catalog.FamilyId, variant, ModelVariantSource.Metadata, $"{ModelIdMetadataKey}={modelId}");
            }
            if (variant.MetadataMatch?.Invoke(probe) == true)
            {
                return new ResolvedModelVariant(catalog.FamilyId, variant, ModelVariantSource.Metadata, "file metadata");
            }
        }
        foreach (ModelVariant variant in catalog.Variants)
        {
            if (variant.StructureRequired)
            {
                continue;
            }
            foreach (string fileName in probe.FileNames)
            {
                IReadOnlyList<string>? tokens = MatchTokenSet(variant, fileName);
                if (tokens is not null)
                {
                    return new ResolvedModelVariant(catalog.FamilyId, variant, ModelVariantSource.Filename,
                        $"file name '{fileName}' has token(s) {string.Join("+", tokens)}");
                }
            }
        }
        return new ResolvedModelVariant(catalog.FamilyId, catalog.Default, ModelVariantSource.Default, "no variant signal found");
    }

    /// <summary>The <see cref="ModelVariant.FineTuneOf"/> child of <paramref name="baseVariant"/> whose
    /// <see cref="ModelVariant.ManifestFormats"/> the checkpoint's merge manifest carries; null when none does.</summary>
    private static ResolvedModelVariant? FineTuneByManifest(ModelVariantCatalog catalog, ModelVariant baseVariant, CheckpointProbe probe)
    {
        if (probe.ManifestFormats.Count == 0)
        {
            return null;
        }
        foreach (ModelVariant child in catalog.Variants)
        {
            if (child.StructureRequired || !string.Equals(child.FineTuneOf, baseVariant.Id, StringComparison.Ordinal))
            {
                continue;
            }
            foreach (string format in probe.ManifestFormats)
            {
                if (child.ManifestFormats.Contains(format, StringComparer.Ordinal))
                {
                    return new ResolvedModelVariant(catalog.FamilyId, child, ModelVariantSource.Metadata,
                        $"{CheckpointProbe.MergeManifestFileName} format '{format}', and the weights are {baseVariant.DisplayName}'s");
                }
            }
        }
        return null;
    }

    /// <summary>The <see cref="ModelVariant.FineTuneOf"/> child of <paramref name="baseVariant"/> whose file-name tokens one of
    /// the checkpoint's names carries, as a filename guess; null when none does.</summary>
    private static ResolvedModelVariant? FineTuneByFilename(ModelVariantCatalog catalog, ModelVariant baseVariant, CheckpointProbe probe)
    {
        foreach (ModelVariant child in catalog.Variants)
        {
            if (child.StructureRequired || !string.Equals(child.FineTuneOf, baseVariant.Id, StringComparison.Ordinal))
            {
                continue;
            }
            foreach (string fileName in probe.FileNames)
            {
                IReadOnlyList<string>? tokens = MatchTokenSet(child, fileName);
                if (tokens is not null)
                {
                    return new ResolvedModelVariant(catalog.FamilyId, child, ModelVariantSource.Filename,
                        $"file name '{fileName}' has token(s) {string.Join("+", tokens)}, and the weights are {baseVariant.DisplayName}'s");
                }
            }
        }
        return null;
    }

    /// <summary>Whole-token split of a file name on <c>- _ . space</c>; the unit filename evidence is matched in.</summary>
    public static string[] Tokenize(string fileName) => fileName.Split(TokenSeparators, StringSplitOptions.RemoveEmptyEntries);

    private static (ModelVariant? Variant, string? Hint) FindHinted(ModelVariantCatalog catalog, IReadOnlyList<string?> hints)
    {
        foreach (string? rawHint in hints)
        {
            string hint = rawHint?.Trim() ?? "";
            if (hint.Length == 0)
            {
                continue;
            }
            foreach (ModelVariant variant in catalog.Variants)
            {
                if (!variant.StructureRequired && variant.MatchesHint(hint))
                {
                    return (variant, hint);
                }
            }
        }
        return (null, null);
    }

    private static IReadOnlyList<string>? MatchTokenSet(ModelVariant variant, string fileName)
    {
        if (variant.FilenameTokenSets.Count == 0)
        {
            return null;
        }
        HashSet<string> tokens = new HashSet<string>(Tokenize(fileName), StringComparer.OrdinalIgnoreCase);
        foreach (IReadOnlyList<string> set in variant.FilenameTokenSets)
        {
            if (set.Count > 0 && set.All(token => token.StartsWith(ExcludePrefix) ? !tokens.Contains(token[1..]) : tokens.Contains(token)))
            {
                return set;
            }
        }
        return null;
    }

    private static string CacheKey(ModelVariantCatalog catalog, ModelVariantEvidence evidence)
    {
        string path = evidence.CheckpointPath ?? "";
        string state = "";
        // Only a catalog that reads merge manifests (a variant with ManifestFormats) pays for looking at them, so every other
        // family's key, cache hits included, stays the file's own state.
        bool readsManifests = catalog.Variants.Any(variant => variant.ManifestFormats.Count > 0);
        if (File.Exists(path))
        {
            FileInfo info = new FileInfo(path);
            string? folder = Path.GetDirectoryName(Path.GetFullPath(path));
            state = $"{info.Length}@{info.LastWriteTimeUtc.Ticks}";
            // The merge manifest beside the file can name its build, so adding, removing or editing it is a new answer.
            if (readsManifests)
                state += folder is null ? "|no-manifest" : "|" + FileState(Path.Combine(folder, CheckpointProbe.MergeManifestFileName));
        }
        else if (Directory.Exists(path))
        {
            state = $"dir@{Directory.GetLastWriteTimeUtc(path).Ticks}";
            if (readsManifests)
            {
                try
                {
                    foreach (string manifest in Directory.EnumerateFiles(path, CheckpointProbe.MergeManifestFileName, SearchOption.AllDirectories)
                        .Order(StringComparer.Ordinal))
                    {
                        state += $"|{manifest}={FileState(manifest)}";
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    state += "|manifests-unreadable";
                }
            }
        }
        return $"{catalog.FamilyId}|{path}|{state}|{string.Join("|", evidence.Hints)}";
    }

    /// <summary>A file's size and write time, or <c>none</c> when it does not exist.</summary>
    private static string FileState(string path)
    {
        FileInfo info = new FileInfo(path);
        return info.Exists ? $"{info.Length}@{info.LastWriteTimeUtc.Ticks}" : "none";
    }

    private static void Report(ResolvedModelVariant result, string? checkpointPath)
    {
        string file = string.IsNullOrWhiteSpace(checkpointPath) ? "(no checkpoint)" : Path.GetFileName(Path.TrimEndingDirectorySeparator(checkpointPath));
        string message = $"[ModelVariant] {result.FamilyId} '{file}' → {result.Variant.DisplayName} [{result.Id}] from {result.Source}: {result.Evidence}.";
        if (result.OverriddenHint is not null)
        {
            Logs.Warning($"{message} The weights contradict the requested '{result.OverriddenHint}', so the weights win.");
            return;
        }
        if (result.Source == ModelVariantSource.Filename)
        {
            Logs.Warning($"{message} The file name is only a guess: set the model's class in SwarmUI, pass "
                + $"-m {result.FamilyId}:<variant>, or stamp {ArchitectureMetadataKey} to make it definitive.");
            return;
        }
        Logs.Info(message);
    }
}
