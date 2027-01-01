using System.Collections.Concurrent;
using HartsyInference.Audio.Cache;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Spectre.Console;

namespace HartsyInference.Cli.Infra;

/// <summary>Ensures a selected catalog model's files are on disk before use: the SwarmUI "pick a model, it fetches everything" flow.</summary>
/// <remarks>If any preset asset (transformer / text encoder / VAE) is missing, it lists them, asks the user to confirm,
/// and downloads the complete set into the right folders. Returns the spec with its resolved local path once present.
/// A declined prompt leaves the spec unchanged and refuses every download until the run ends: the engine fetches missing files on its own,
/// so without that refusal "no" would only move the download to the model load. A run without a terminal counts as declined, unless
/// <c>paths.allowDownloads</c> says yes.</remarks>
public static class ModelAcquisition
{
    /// <summary>Modalities whose models self-download through <see cref="AudioModelCache"/>, a separate cache keyed by repo.</summary>
    /// <remarks>Not the SwarmUI-style <c>Models/&lt;subdir&gt;</c> tree <see cref="ModelDownloader"/> targets. Cache lives at
    /// <c>~/.cache/hartsyinference/models/</c>. These need their own present-check against it instead.</remarks>
    private static readonly HashSet<Modality> AudioCacheModalities = new()
    {
        Modality.Speech, Modality.Music, Modality.Transcribe, Modality.VoiceConvert, Modality.Fx,
    };

    /// <summary>Music catalog ids exempt from <see cref="AudioCacheModalities"/>: ACE-Step/YuE use <see cref="ModelDownloader"/> instead.</summary>
    /// <remarks>Same as image models, landing under <c>Models/audio/music/{acestep,yue}/</c> via <see cref="AudioWeightsCatalog"/> —
    /// so they must fall through to the code below instead of the audio-cache branch.</remarks>
    private static readonly HashSet<string> StandardDownloadMusicIds = new(StringComparer.OrdinalIgnoreCase)
    {
        AudioWeightsCatalog.AceStepId, AudioWeightsCatalog.YueId,
    };

    /// <summary>Catalog ids whose audio-cache assets were already confirmed present (or downloaded) this process —
    /// a REPL session calls <see cref="EnsurePresent"/> once per generation, not once per model load, so without
    /// this a correctly-resolving model still re-stats every asset on every single prompt; a mis-resolving one
    /// (see the Orpheus/SNAC fix, <c>ModelCatalog.cs</c>) re-prompted "Download these now?" every single call.</summary>
    /// <remarks>A <see cref="ConcurrentDictionary{TKey,TValue}"/> (value unused) rather than a plain
    /// <c>HashSet</c>: the CLI can run generations concurrently against a shared process, and two threads racing
    /// <see cref="EnsurePresent"/> for the same id would otherwise both read <c>false</c> and both enter
    /// <see cref="EnsureAudioAssetsPresent"/>. That race is benign (idempotent re-check, no corruption) — this
    /// just removes the data-race on the collection itself.</remarks>
    private static readonly ConcurrentDictionary<string, byte> _audioAssetsConfirmed = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>How many times the calling thread reached the fetch step; a test seam that shows a refused request never got there.</summary>
    internal static int FetchSteps => _fetchSteps;

    [ThreadStatic]
    private static int _fetchSteps;

    /// <summary>Downloads <paramref name="spec"/>'s catalog assets if missing (with confirmation). No-op for models with no preset assets.</summary>
    /// <returns>The spec pointed at the now-present primary file, to be disposed when the run ends.</returns>
    public static AcquiredModel EnsurePresent(ModelSpec spec) => EnsureForGeneration(spec, null);

    internal static AcquiredModel EnsureForGeneration(ModelSpec spec, ParamState? parameters, string? prompt = null)
    {
        _fetchSteps++;
        // A Duo run also needs a backbone no catalog file provides, so it is refused before anything is offered.
        if (DuoRecipe.BackboneRefusal(spec) is { } refusal)
        {
            throw new DirectoryNotFoundException(refusal);
        }
        bool declined = false;
        ModelSpec ready = Acquire(spec, parameters, prompt, ref declined);
        return new AcquiredModel(ready, declined ? RefuseForThisRun(spec) : null);
    }

    /// <summary>Completes a refusal's "was not downloaded: " after the user said no.</summary>
    private const string DeclinedReason = "the download was declined for this run; --set paths.allowDownloads=true allows it";

    /// <summary>Says what a declined download means for this run and refuses the rest of its downloads.</summary>
    private static IDisposable RefuseForThisRun(ModelSpec spec)
    {
        AnsiConsole.MarkupLine($"[yellow]Nothing was downloaded. This run uses only what is on disk; 'hartsy pull {Markup.Escape(spec.Catalog!.Id)}' fetches the files above.[/]");
        return DownloadPermission.Refuse(DownloadPermission.IsDecided ? DownloadPermission.SettingOffReason
            : InteractivePrompt.CanAsk ? DeclinedReason : InteractivePrompt.CannotAskReason);
    }

    /// <summary>The refusal the process starts with: a run whose input is a pipe, a file or closed cannot say yes, so nothing is downloaded for it, not at
    /// the prompt and not by a model load. A set <c>paths.allowDownloads</c> is the answer instead; it is applied here because a <c>--set</c> value does
    /// not reach a thread that runs outside this one's context.</summary>
    internal static IDisposable? RefuseAtStart(bool canAsk)
    {
        if (DownloadPermission.IsDecided)
            return EngineKnobs.AllowDownloads.Value ? null : DownloadPermission.Refuse(DownloadPermission.SettingOffReason);
        return canAsk ? null : DownloadPermission.Refuse(InteractivePrompt.CannotAskReason);
    }

    /// <summary>The answer to "may these be downloaded": the setting's when it has a value, so that nobody is asked a question whose answer would not
    /// count, else the user's at a terminal, else no. Standard input that is not a terminal is never read for the answer.</summary>
    internal static bool MayDownload(bool canAsk, Func<bool> ask) =>
        DownloadPermission.IsDecided ? EngineKnobs.AllowDownloads.Value : canAsk && ask();

    private static bool MayDownload() =>
        MayDownload(InteractivePrompt.CanAsk, static () => InteractivePrompt.Confirm("Download these now?", defaultYes: false));

    /// <summary>Omit only the Ming defaults replaced by the request. The recipe still gets the original catalog for validation.</summary>
    internal static CatalogEntry? AcquisitionCatalog(ModelSpec spec, ParamState? parameters)
    {
        if (parameters is null || spec is not { Modality: Modality.Image, Catalog: { Id: "ming-image" } catalog })
            return spec.Catalog;

        ComponentOverrides? components = GenerationDispatch.BuildImageComponents(parameters, spec);
        bool ling = !string.IsNullOrWhiteSpace(components?.Ling);
        bool vae = !string.IsNullOrWhiteSpace(components?.Vae);
        if (!ling && !vae) return catalog;
        return catalog with
        {
            Assets = [.. catalog.Assets.Where(asset =>
                !(ling && asset == SideModels.MingImageTextEncoder02Int8ConvRot) && !(vae && asset == SideModels.MingImageVae))],
        };
    }

    private static ModelSpec Acquire(ModelSpec spec, ParamState? parameters, string? prompt, ref bool declined)
    {
        if (AcquisitionCatalog(spec, parameters) is not { } cat || cat.Assets.Count == 0)
            return spec;

        if (UsesAudioCache(cat, spec.Modality))
        {
            if (_audioAssetsConfirmed.ContainsKey(cat.Id))
                return spec;
            if (EnsureAudioAssetsPresent(cat, spec.Modality, out declined))
                _audioAssetsConfirmed.TryAdd(cat.Id, 0);
            return spec;
        }

        // Folder-checkpoint families (YuE) load a whole variant DIRECTORY — the primary asset is just the first
        // shard, so setting LocalPath to it would hand the loader a file path where it expects a folder. Leave
        // LocalPath alone for these; MusicCatalog.ResolveLocalCheckpoint finds the folder itself via the same
        // AudioWeightsCatalog data once the files are on disk.
        bool isFolderFamily = spec.Modality == Modality.Music && AudioWeightsCatalog.IsFolderCheckpoint(cat.Id);

        // A checkpoint named with --model-path already is the transformer, so the catalog's copy is not fetched.
        // For a model that loads from a folder, a --model-path folder holding the other files is not asked about them either.
        IReadOnlyList<ModelAsset> missing = ModelDownloader.MissingAssets(cat, spec.LocalPath)
            .Where(a => spec.LocalPath is null || a.Role != "transformer")
            .ToList();
        // A 3D model's loader looks in more places than the catalog folder (the DINOv2 copy inside a Hunyuan3D shape checkpoint, the folder named as the model path): ask only about what it would not find.
        if (spec.Modality == Modality.Mesh && missing.Count > 0)
            missing = ForMeshRequest(cat.Id, NarrowToWhatTheMeshLoaderNeeds(spec, missing), parameters, prompt);
        if (missing.Count == 0)
        {
            string? present = isFolderFamily ? null : ModelDownloader.PrimaryLocalPath(cat);
            return spec.LocalPath is null && present is not null ? spec with { LocalPath = present } : spec;
        }

        AnsiConsole.MarkupLine($"[{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] [#9aa4af]needs {missing.Count} file(s) not on disk:[/]");
        ListMissingAssets(missing, showTargetDir: true);
        if (cat.LoadsFromFolder && spec.LocalPath is not null && Directory.Exists(spec.LocalPath))
            AnsiConsole.MarkupLine("[yellow]The --model-path folder lacks these files; they download to the folder above, which is not the one this run reads. Drop --model-path or copy them there.[/]");

        if (!MayDownload())
        {
            declined = true;
            return spec;
        }

        try
        {
            using IDisposable granted = DownloadPermission.Grant();
            DownloadWithProgressAsync(missing, CancellationToken.None).GetAwaiter().GetResult();
        }
        catch (Exception ex)
        {
            CliErrors.Report(ex, spec.Modality);
            return spec;
        }

        string? primary = isFolderFamily ? null : ModelDownloader.PrimaryLocalPath(cat);
        AnsiConsole.MarkupLine("[green]✓ model files ready.[/]");
        // Fetching a missing sidecar must not replace an explicit SeedVR2 or Ming transformer.
        if (spec.LocalPath is not null && (spec.Modality == Modality.Restore || cat.Id == "ming-image")) return spec;
        return primary is not null ? spec with { LocalPath = primary } : spec;
    }

    /// <summary>Explicit installs offer every feature. A generation needs just its texture flow, and a cutout can skip BiRefNet.</summary>
    internal static IReadOnlyList<ModelAsset> ForMeshRequest(string id, IReadOnlyList<ModelAsset> missing, ParamState? parameters, string? prompt)
    {
        if (parameters is null || id is not (MeshModelIds.Trellis2 or MeshModelIds.Pixal3D))
            return missing;

        bool texture = parameters.GetBool("texture", false);
        // Both cascades use the 1024 texture flow, including at 1536. Only a 512 TRELLIS.2 run uses the other one.
        string flow = id == MeshModelIds.Trellis2 && parameters.GetInt("grid", 0) == 512 ? "texture flow 512 " : "texture flow 1024 ";
        bool Needed(ModelAsset asset)
        {
            if (asset.Role.StartsWith("texture ", StringComparison.Ordinal))
                return texture && (asset.Role.StartsWith(flow, StringComparison.Ordinal) || asset.Role.StartsWith("texture decoder ", StringComparison.Ordinal));
            if (asset.Role == "matting (optional)" && prompt?.Trim().Trim('"').EndsWith(".png", StringComparison.OrdinalIgnoreCase) == true)
                return GenerationDispatch.LoadMeshImage(prompt).Alpha is not { } alpha || !alpha.AsSpan().ContainsAnyExcept((byte)255);
            return true;
        }
        return [.. missing.Where(Needed)];
    }

    /// <summary><paramref name="missing"/> without the files the 3D model's own loader finds elsewhere, so the prompt never lists a file the run does not need.</summary>
    private static IReadOnlyList<ModelAsset> NarrowToWhatTheMeshLoaderNeeds(ModelSpec spec, IReadOnlyList<ModelAsset> missing)
    {
        try
        {
            HashSet<ModelAsset> needed = [.. new MeshAssetService().MissingAssets(spec)];
            return [.. missing.Where(needed.Contains)];
        }
        catch (NotSupportedException)
        {
            return missing; // the inventory throws only for a model id without a wired pipeline: the catalog list stands
        }
    }

    /// <summary>True when this catalog entry's files live under <see cref="AudioModelCache"/> rather than the <c>Models/&lt;subdir&gt;</c> tree.</summary>
    internal static bool UsesAudioCache(CatalogEntry cat, Modality modality)
        => AudioCacheModalities.Contains(modality) && !StandardDownloadMusicIds.Contains(cat.Id);

    /// <summary>Present-check + confirm + download for the audio-cache-backed modalities (TTS/STT/Music/VoiceConvert/Fx).</summary>
    /// <remarks>Resolves each asset's real location under <see cref="AudioModelCache"/> (not <see cref="ModelDownloader"/>'s
    /// SwarmUI-style <c>Models/&lt;subdir&gt;</c> tree, which these models never read from) and fetches anything missing via
    /// the same <see cref="AudioModelCache.GetAsync"/> the Engine's own descriptors call internally, so the file lands
    /// exactly where the generation call will look for it.</remarks>
    /// <param name="declined">True when the user, or a run without a terminal, declined the download.</param>
    /// <returns>True when all assets are present (or were downloaded); false on decline or failure.</returns>
    internal static bool EnsureAudioAssetsPresent(CatalogEntry cat, Modality modality, out bool declined, bool confirm = true, CancellationToken ct = default)
    {
        declined = false;
        string category = AudioCategoryFor(modality);
        // An asset may override the category so prefetch fetches into the same directory the loader reads from.
        List<ModelAsset> missing = cat.Assets
            .Where(a => AudioModelCache.TryGetLocal(a.Repo, a.RepoPath, a.AudioCategory ?? category,
                a.AudioAlternativeRepoPaths) is null)
            .ToList();
        if (missing.Count == 0)
            return true;

        AnsiConsole.MarkupLine($"[{CliTheme.Accent}]{Markup.Escape(cat.DisplayName)}[/] [#9aa4af]needs {missing.Count} file(s) not on disk:[/]");
        ListMissingAssets(missing, showTargetDir: false);

        if (confirm && !MayDownload())
        {
            declined = true;
            return false;
        }

        try
        {
            using IDisposable granted = DownloadPermission.Grant();
            AnsiConsole.Progress()
                .Columns(new TaskDescriptionColumn(), new SpinnerColumn())
                .Start(ctx =>
                {
                    foreach (ModelAsset a in missing)
                    {
                        ProgressTask task = ctx.AddTask(Markup.Escape(a.FileName));
                        string baseDescription = Markup.Escape(a.FileName);
                        IProgress<long> progress = new Progress<long>(bytes => task.Description = $"{baseDescription} ({bytes / (1024 * 1024)} MB)");
                        // At the asset's pinned commit, and a download that fails its hash is removed, not left in the cache.
                        AudioModelCache.GetPinnedAsync(a.Repo, a.RepoPath, a.AudioCategory ?? category, a.Revision ?? "main",
                            string.IsNullOrEmpty(a.Sha256) ? null : a.Sha256, progress, ct).GetAwaiter().GetResult();
                    }
                });
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            CliErrors.Report(ex, modality);
            return false;
        }

        AnsiConsole.MarkupLine("[green]✓ model files ready.[/]");
        return true;
    }

    /// <summary>Lists one line per missing asset under the caller's own header.</summary>
    /// <param name="showTargetDir">False for audio-cache assets, whose <c>TargetSubdir</c> is display-only and would name a folder they never land in.</param>
    internal static void ListMissingAssets(IReadOnlyList<ModelAsset> missing, bool showTargetDir)
    {
        foreach (ModelAsset a in missing)
        {
            string target = showTargetDir ? $" [#9aa4af]→ Models/{Markup.Escape(a.TargetSubdir)}/[/]" : "";
            string part = a.Tensors.Count > 0 ? $" [#9aa4af]({a.Tensors.Count} tensors of it)[/]" : "";
            AnsiConsole.MarkupLine($"  [#9aa4af]{a.Role}:[/] {Markup.Escape(a.Repo)}/{Markup.Escape(a.RepoPath)}{part}{target}");
        }
    }

    /// <summary>Downloads <paramref name="missing"/> through <see cref="ModelDownloader"/> under a per-file progress bar.</summary>
    /// <remarks>Throws on failure — the confirm prompt, the header, and the error presentation differ per caller and stay there.</remarks>
    internal static async Task DownloadWithProgressAsync(IReadOnlyList<ModelAsset> missing, CancellationToken ct)
    {
        await AnsiConsole.Progress()
            .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new SpinnerColumn())
            .StartAsync(async ctx =>
            {
                Dictionary<string, ProgressTask> tasks = new(StringComparer.Ordinal);
                foreach (ModelAsset a in missing)
                    tasks[a.FileName] = ctx.AddTask(Markup.Escape(a.FileName), maxValue: 1.0);
                await ModelDownloader.DownloadAsync(missing, (a, fraction) =>
                {
                    if (tasks.TryGetValue(a.FileName, out ProgressTask? task))
                        task.Value = fraction;
                }, ct).ConfigureAwait(false);
            }).ConfigureAwait(false);
    }

    /// <summary>Maps a CLI modality to the <see cref="AudioModelCache"/> category folder, mirroring <c>AudioWeights.CategorySubfolder</c> in the SwarmUI extension.</summary>
    private static string AudioCategoryFor(Modality modality) => modality switch
    {
        Modality.Speech => "tts",
        Modality.Transcribe => "stt",
        Modality.Music => "music",
        Modality.VoiceConvert => "clone",
        Modality.Fx => "fx",
        _ => "misc",
    };
}
