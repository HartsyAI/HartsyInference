using System.Globalization;
using System.Text.RegularExpressions;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.IO;
using HartsyInference.Engine.Dispatch;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Registry;

/// <summary>Turns a user's <c>--model</c> / <c>--model-path</c> selection into a <see cref="ModelSpec"/> by matching the catalog and locating a local checkpoint (explicit path, raw path, or under the models root).</summary>
public static class ModelResolver
{
    private static readonly Regex SplitGgufPart = new(
        @"^(?<stem>.+)-(?<index>\d{5})-of-(?<total>\d{5})\.gguf$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private static readonly Dictionary<Modality, string> ModalitySubdir = new()
    {
        [Modality.Text] = "LLM",
        [Modality.Image] = "Image",
        [Modality.Speech] = "Audio",
        [Modality.Music] = "Audio",
        [Modality.Transcribe] = "Audio",
        [Modality.Vision] = "Vision",
        [Modality.Video] = "Video",
        [Modality.Mesh] = "3D",
        [Modality.World] = "Interactive",
        [Modality.VoiceConvert] = "Audio",
        [Modality.Fx] = "Audio",
        [Modality.Embedding] = "Embedding",
        [Modality.Restore] = "Video",
        [Modality.Decision] = "Decision",
    };

    /// <summary>Resolves a model selection for <paramref name="modality"/>. <paramref name="modelArg"/> may be a catalog id, a local path, or an HF repo id; <paramref name="modelPathArg"/> is an explicit override that wins.</summary>
    public static ModelSpec Resolve(string modelArg, string? modelPathArg, Modality modality)
    {
        CatalogEntry? catalog = ModelCatalog.Find(modelArg);
        string? variant = null;
        // Image and video take a family:variant selector (qwen-image:edit); audio descriptors parse the raw token
        // themselves, so for them an unmatched selector must stay catalog-less.
        if (catalog is null && modality is Modality.Image or Modality.Video)
        {
            ModelSelector selector = ModelSelector.Parse(modelArg);
            if (selector.Variant is not null && ModelCatalog.Find(selector.Id) is CatalogEntry family)
            {
                catalog = family;
                variant = selector.Variant;
            }
        }
        // longcat-avatar:1.6 (or avatar-1.6) is the 1.6 INT8 row, for every caller: the family's 1.5 row carries the 1.5 weights.
        if (modality == Modality.Video && catalog?.Id == "longcat-avatar" && variant is not null
            && LongCatAvatarVariants.IsOnePointSix(variant) && ModelCatalog.Find(LongCatAvatarVariants.Avatar16FamilyId) is CatalogEntry row)
        {
            catalog = row;
            variant = null;
        }
        string? local = LocateLocal(modelArg, modelPathArg, catalog, modality);
        return new ModelSpec
        {
            Requested = modelArg,
            Modality = modality,
            Catalog = catalog,
            LocalPath = local,
            Variant = variant,
        };
    }

    private static string? LocateLocal(string modelArg, string? modelPathArg, CatalogEntry? catalog, Modality modality)
    {
        if (!string.IsNullOrWhiteSpace(modelPathArg) && (File.Exists(modelPathArg) || Directory.Exists(modelPathArg)))
            return ResolveExistingLocalPath(modelPathArg, modality);

        if (File.Exists(modelArg) || Directory.Exists(modelArg))
            return ResolveExistingLocalPath(modelArg, modality);

        // The store may spell folders in another case (SwarmUI's root has llm/ and audio/ for LLM/ and Audio/). Those
        // are tried only after every exact spelling missed, so whatever resolved before still resolves the same.
        return LocateUnderModelsRoot(modelArg, catalog, modality, ignoreCase: false)
            ?? LocateUnderModelsRoot(modelArg, catalog, modality, ignoreCase: true);
    }

    /// <summary>Resolves an existing local model path; a Text directory must name one GGUF model entry or a Hugging Face checkpoint.</summary>
    private static string ResolveExistingLocalPath(string path, Modality modality)
    {
        string fullPath = Path.GetFullPath(path);
        if (modality != Modality.Text || !Directory.Exists(fullPath))
            return fullPath;

        return ResolveTextDirectory(fullPath, throwOnAmbiguous: true)
            ?? throw new HartsyInferenceException(
                $"Could not resolve text model directory '{fullPath}'. Expected one GGUF model file or split set, or a supported Hugging Face checkpoint directory.");
    }

    /// <summary>The catalog's primary asset, then the per-modality folder guess, under the models root, with every
    /// folder spelled exactly or, with <paramref name="ignoreCase"/>, matched ignoring case.</summary>
    private static string? LocateUnderModelsRoot(
        string modelArg, CatalogEntry? catalog, Modality modality, bool ignoreCase)
    {
        // A catalog entry's Assets record where its files ACTUALLY land (TargetSubdir/FileName) — for several
        // families (e.g. image/video's "Stable-Diffusion/<Family>") that's a different folder than the coarse
        // per-modality guess below ("Image"/"Video"). Prefer the authoritative asset path when it's actually on
        // disk; only fall through to the guess for catalog-less entries or ones with no defined Assets.
        if (catalog is { Assets.Count: > 0 } && ModelDownloader.PrimaryAsset(catalog) is ModelAsset asset
            && (ModelDownloader.FindExisting(asset, ignoreCase) ?? ModelDownloader.FindRepacked(asset)) is string primary)
        {
            return Path.GetFullPath(primary);
        }

        string subdir = ModalitySubdir.TryGetValue(modality, out string? s) ? s : "";
        string id = catalog?.Id ?? modelArg;
        // Path.Combine(root, "Vision", "") is the Vision FOLDER, which exists — so a blank id used to resolve to a
        // whole modality directory and only fail much later, inside a loader, naming a path the caller never sent.
        if (string.IsNullOrWhiteSpace(id))
        {
            return null;
        }
        string root = RepoPaths.ModelsRoot();
        foreach (string folder in ModelFolders.Spellings(subdir))
        {
            string? located = LocateInFolder(root, folder, id, modality, ignoreCase);
            if (located is not null)
                return located;
        }
        return null;
    }

    /// <summary>The model <paramref name="id"/> under one spelling of its modality folder, or null.</summary>
    private static string? LocateInFolder(string root, string folder, string id, Modality modality, bool ignoreCase)
    {
        string relative = Path.Combine(folder, id);
        string candidate = ignoreCase ? CaseInsensitivePath.ResolveEntry(root, relative) : Path.Combine(root, relative);
        if (File.Exists(candidate))
            return Path.GetFullPath(candidate);
        if (Directory.Exists(candidate))
        {
            // TextService.LoadInto takes a .gguf file or a Hugging Face checkpoint directory. Auto-discover the one
            // GGUF model entry inside (single file or one split set, without mmproj sidecars); a directory that
            // probes as a Hugging Face checkpoint is itself the LocalPath. Anything else falls through to null so an
            // Assets-based download or an explicit --model-path resolves it instead.
            if (modality == Modality.Text)
                return ResolveTextDirectory(candidate);
            return Path.GetFullPath(candidate);
        }

        return null;
    }

    /// <summary>A Text model directory: the single .gguf entry inside it, else the directory itself when it is a Hugging Face checkpoint, else null.</summary>
    /// <exception cref="HartsyInferenceException">The directory holds both checkpoint formats, so which one to load is ambiguous.</exception>
    internal static string? ResolveTextDirectory(string directory) => ResolveTextDirectory(directory, throwOnAmbiguous: false);

    private static string? ResolveTextDirectory(string directory, bool throwOnAmbiguous)
    {
        List<string> ggufs = GgufModelEntries(directory);
        HfCheckpointInfo? hf = HfCheckpointDirectory.TryProbe(directory);
        if (hf is not null && ggufs.Count > 0)
        {
            throw new HartsyInferenceException(
                $"'{directory}' holds both a Hugging Face safetensors checkpoint and GGUF model files; "
                + "pass --model-path with the .gguf file or with a directory containing only the safetensors checkpoint.");
        }
        if (ggufs.Count > 1)
        {
            if (!throwOnAmbiguous)
                return null;
            string files = string.Join(", ", ggufs.Select(entry => Path.GetFileName(entry)));
            throw new HartsyInferenceException(
                $"Model directory '{directory}' contains multiple GGUF files: {files}. Select the exact .gguf file to load.");
        }
        if (ggufs.Count == 1)
            return Path.GetFullPath(ggufs[0]);
        return hf is not null ? Path.GetFullPath(directory) : null;
    }

    /// <summary>Top-level GGUF model entry points: loose files and llama.cpp split sets, without mmproj sidecars.</summary>
    private static List<string> GgufModelEntries(string directory)
    {
        string[] ggufs = Directory.GetFiles(directory, "*.gguf");
        Array.Sort(ggufs, StringComparer.Ordinal);
        List<string> entries = [];
        SortedDictionary<(string Stem, int Total), SortedList<int, string>> splits = new();
        foreach (string file in ggufs)
        {
            if (IsMmproj(file))
                continue;
            Match part = SplitGgufPart.Match(Path.GetFileName(file));
            if (!part.Success)
            {
                entries.Add(file);
                continue;
            }

            (string Stem, int Total) key = (part.Groups["stem"].Value,
                int.Parse(part.Groups["total"].Value, CultureInfo.InvariantCulture));
            if (!splits.TryGetValue(key, out SortedList<int, string>? parts))
                splits[key] = parts = new SortedList<int, string>();
            parts[int.Parse(part.Groups["index"].Value, CultureInfo.InvariantCulture)] = file;
        }
        foreach (SortedList<int, string> parts in splits.Values)
            entries.Add(parts.Values[0]);
        entries.Sort(StringComparer.Ordinal);
        return entries;
    }

    private static bool IsMmproj(string path) => Path.GetFileName(path).Contains("mmproj", StringComparison.OrdinalIgnoreCase);
}
