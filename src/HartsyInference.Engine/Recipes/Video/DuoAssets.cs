using System.Text.Json;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The files of a Duo release in the upstream bundle layout under one release folder: <c>realization/dcp</c> (the LoRA),
/// <c>realization/backbone</c> (the MiniMax-H3 Ref2VA shards), <c>codec/video_vae/model.safetensors</c> and
/// <c>codec/audio_vae/diffusion_pytorch_model.safetensors</c>. The distilled release ships the LoRA alone, so the causal release's
/// backbone and codec go beside it. A request's VAE overrides replace the codec files.
/// Two optional folders this engine adds: <c>realization/merged</c>, a <c>DuoRepack merge</c> of this release's LoRA or its int8
/// <c>DuoRepack quantize</c>, read in place of the backbone and the load-time merge (<see cref="Merged"/>); and <c>realization/adaln_tables/duo_adaln_tables.safetensors</c>, a
/// <c>DuoRepack tables</c> output read in place of computing the AdaLN tables at load.</summary>
internal sealed record DuoAssets(string LoraDirectory, IReadOnlyList<string> BackboneShards, string VideoVae, string AudioVae)
{
    /// <summary>The folder under <c>realization</c> that holds a merged repack of the release.</summary>
    public const string MergedFolderName = "merged";

    /// <summary>Where under <c>realization</c> a precomputed AdaLN table file is read from.</summary>
    public static readonly string AdalnTablesRelativePath = Path.Combine("adaln_tables", "duo_adaln_tables.safetensors");

    /// <summary>True when <see cref="BackboneShards"/> are a <c>DuoRepack merge</c> of this release's LoRA: qkv already in block order and the
    /// LoRA already merged, so the recipe merges nothing.</summary>
    public bool Merged { get; init; }

    /// <summary>True when the merged repack is a <c>DuoRepack quantize</c> output: the block linears are int8 ConvRot.</summary>
    public bool Quantized { get; init; }

    /// <summary>For a merged release, the heads and head dim the merge reordered qkv with; the recipe checks them against the model.</summary>
    public (int Heads, int HeadDim)? MergedGeometry { get; init; }

    /// <summary><see cref="DuoRepackManifest.BackboneIdentity"/> of the backbone the weights come from: the release's shard set, or the one the
    /// merge recorded. A table file must have been computed from the same backbone.</summary>
    public string BackboneIdentity { get; init; } = "";

    /// <summary>The precomputed AdaLN tables, or null to compute them at load.</summary>
    public string? AdalnTables { get; init; }

    /// <summary>Resolves the release from <paramref name="checkpointPath"/>: the release folder, its <c>realization/dcp</c> folder, or a
    /// file in that folder.</summary>
    /// <exception cref="FileNotFoundException">The LoRA or a codec file is missing.</exception>
    /// <exception cref="DirectoryNotFoundException">The backbone folder is missing.</exception>
    /// <exception cref="NotSupportedException">The release is of the other stage, the backbone folder is not the released shard set, or a
    /// merged folder is not a merge of this release's LoRA with the settings the recipe uses.</exception>
    public static DuoAssets Resolve(string checkpointPath, ComponentOverrides? components, bool distilled = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        string dcp = DcpFolder(checkpointPath);
        string? realization = Path.GetDirectoryName(dcp);
        string? root = realization is null ? null : Path.GetDirectoryName(realization);
        if (realization is null || root is null)
        {
            throw new DirectoryNotFoundException($"'{dcp}' is not '<release>/realization/dcp', so the backbone and codec cannot be located.");
        }
        RefuseOtherStage(realization, distilled ? "dmd" : "causal");
        string merged = Path.Combine(realization, MergedFolderName), tables = Path.Combine(realization, AdalnTablesRelativePath);
        string videoVae = Codec(components?.VideoVae ?? components?.Vae, Path.Combine(root, "codec", "video_vae", "model.safetensors"), "video VAE");
        string audioVae = Codec(components?.AudioVae, Path.Combine(root, "codec", "audio_vae", "diffusion_pytorch_model.safetensors"), "audio VAE");
        string? tableFile = File.Exists(tables) ? tables : null;
        if (Directory.Exists(merged))
        {
            MergedRelease release = ReadMerged(merged, dcp, distilled ? DuoRecipe.DistilledFamilyPrefix : DuoRecipe.CausalFamilyPrefix);
            return new DuoAssets(dcp, release.Shards, videoVae, audioVae)
            {
                Merged = true, Quantized = release.Quantized, MergedGeometry = (release.Heads, release.HeadDim), BackboneIdentity = release.BackboneIdentity,
                AdalnTables = tableFile,
            };
        }
        string backbone = Path.Combine(realization, "backbone");
        IReadOnlyList<string> shards = Backbone(backbone);
        return new DuoAssets(dcp, shards, videoVae, audioVae) { BackboneIdentity = DuoRepackManifest.BackboneIdentity(backbone), AdalnTables = tableFile };
    }

    private sealed record MergedRelease(IReadOnlyList<string> Shards, int Heads, int HeadDim, string BackboneIdentity, bool Quantized);

    /// <summary>A <c>DuoRepack merge</c> output, accepted only when its manifest records the merge of this release's own LoRA data (the 1.0 and 1.2
    /// causal releases differ in that file alone) under <paramref name="family"/>, with alpha equal to the rank and per-head qkv input (what the
    /// load-time merge does), and every file it lists is present at the size written. Reads the manifest and hashes the LoRA data (2.78 GB for a
    /// released LoRA); the shards themselves are not hashed.</summary>
    /// <exception cref="NotSupportedException">The folder is not such a merge, or its files do not match the manifest.</exception>
    private static MergedRelease ReadMerged(string folder, string dcp, string family)
    {
        if (!File.Exists(Path.Combine(folder, DuoRepackManifest.FileName)))
        {
            throw new NotSupportedException(
                $"'{folder}' has no {DuoRepackManifest.FileName}; a merged release folder must be the output of 'DuoRepack merge'.");
        }
        DuoRepackManifest.Contents manifest = DuoRepackManifest.Read(folder);
        string? tool = manifest.Notes.GetValueOrDefault(DuoRepackManifest.ToolNote);
        bool quantized = tool == DuoRepackManifest.QuantizeTool;
        if (tool != DuoRepackManifest.MergeTool && !quantized)
        {
            throw new NotSupportedException(
                $"'{folder}' was written by '{tool}', not '{DuoRepackManifest.MergeTool}' or '{DuoRepackManifest.QuantizeTool}'.");
        }
        if (quantized && (manifest.Notes.GetValueOrDefault(DuoRepackManifest.QuantNote) != DuoQuantizer.QuantFormat
            || manifest.Notes.GetValueOrDefault(DuoRepackManifest.DropAdalnNote) != "true"))
        {
            throw new NotSupportedException(
                $"'{folder}' is a quantized repack of format '{manifest.Notes.GetValueOrDefault(DuoRepackManifest.QuantNote)}' with drop_adaln "
                + $"'{manifest.Notes.GetValueOrDefault(DuoRepackManifest.DropAdalnNote)}'; this recipe reads {DuoQuantizer.QuantFormat} of a --drop-adaln merge.");
        }
        string? recorded = manifest.Sources.GetValueOrDefault(DuoRepackManifest.LoraSha256Source);
        if (recorded is null)
        {
            throw new NotSupportedException(
                $"'{folder}' does not record which LoRA it merged ({DuoRepackManifest.LoraSha256Source}); merge again with this DuoRepack.");
        }
        string Note(string key) => manifest.Notes.TryGetValue(key, out string? value) ? value
            : throw new NotSupportedException($"'{folder}' does not record '{key}'; merge again with this DuoRepack.");
        if (Note(DuoRepackManifest.FamilyNote) != family || Note(DuoRepackManifest.AlphaNote).Length != 0
            || Note(DuoRepackManifest.InputQkvNote) != nameof(DuoQkvInput.HeadInterleaved))
        {
            throw new NotSupportedException(
                $"'{folder}' was merged with family '{Note(DuoRepackManifest.FamilyNote)}', alpha '{Note(DuoRepackManifest.AlphaNote)}' and qkv input "
                + $"'{Note(DuoRepackManifest.InputQkvNote)}'; this release loads with '{family}', alpha = rank and per-head qkv. Merge again without --alpha, --family or --input-qkv.");
        }
        if (!int.TryParse(Note(DuoRepackManifest.HeadsNote), out int heads) || !int.TryParse(Note(DuoRepackManifest.HeadDimNote), out int headDim)
            || !manifest.Sources.TryGetValue(DuoRepackManifest.BackboneIdentitySource, out string? backbone))
        {
            throw new NotSupportedException($"'{folder}' does not record its heads, head dim and source backbone; merge again with this DuoRepack.");
        }
        string actual = DuoRepackManifest.LoraDataSha256(dcp);
        if (!string.Equals(recorded, actual, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException(
                $"'{folder}' merged the LoRA {recorded}; this release's LoRA in '{dcp}' is {actual}. Merge this release's own LoRA there.");
        }
        foreach (DuoRepackFile file in manifest.Files)
        {
            string path = Path.Combine(folder, file.RelativePath);
            if (!File.Exists(path) || new FileInfo(path).Length != file.Bytes)
            {
                throw new NotSupportedException(
                    $"'{path}' is missing or not the {file.Bytes} bytes the manifest records; the folder was changed after the merge.");
            }
        }
        HashSet<string> listed = [.. manifest.Files.Select(f => f.RelativePath)];
        IReadOnlyList<string> shards = HfCheckpointDirectory.WeightFiles(folder);
        string? stray = shards.FirstOrDefault(s => !listed.Contains(Path.GetFileName(s)));
        if (stray is not null)
        {
            throw new NotSupportedException($"'{stray}' is not a file of the merge in '{folder}'; the folder was changed after the merge.");
        }
        return new MergedRelease(shards, heads, headDim, backbone, quantized);
    }

    /// <summary>Where the backbone of the release at <paramref name="checkpointPath"/> belongs: the release folder, its LoRA folder or a
    /// file in it. A LoRA folder on disk is known by its <c>.metadata</c> under any name, as <see cref="Resolve"/> reads it; before a
    /// download, <c>realization/dcp</c> is known by name.</summary>
    public static string BackboneFolder(string checkpointPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        string full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(checkpointPath));
        string? lora = File.Exists(full) ? Path.GetDirectoryName(full) : full;
        if (lora is not null && File.Exists(Path.Combine(lora, ".metadata")) && Path.GetDirectoryName(lora) is { } beside)
        {
            return Path.Combine(beside, "backbone");
        }
        foreach (string? dcp in new[] { full, Path.GetDirectoryName(full) })
        {
            string? parent = dcp is null ? null : Path.GetDirectoryName(dcp);
            if (parent is not null && Named(dcp!, "dcp") && Named(parent, "realization"))
            {
                return Path.Combine(parent, "backbone");
            }
        }
        return Path.Combine(full, "realization", "backbone");
    }

    private static bool Named(string folder, string name) =>
        string.Equals(Path.GetFileName(folder), name, StringComparison.OrdinalIgnoreCase);

    private static string DcpFolder(string checkpointPath)
    {
        string full = Path.TrimEndingDirectorySeparator(Path.GetFullPath(checkpointPath));
        string[] candidates = File.Exists(full)
            ? [Path.GetDirectoryName(full)!]
            : [full, Path.Combine(full, "realization", "dcp")];
        return candidates.FirstOrDefault(c => File.Exists(Path.Combine(c, ".metadata")))
            ?? throw new FileNotFoundException(
                $"No Duo LoRA at '{full}': expected the release folder, or its realization/dcp folder, holding realization/dcp/.metadata.");
    }

    private static void RefuseOtherStage(string realization, string expected)
    {
        string manifest = Path.Combine(realization, "complete.json");
        if (!File.Exists(manifest))
        {
            return;
        }
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(manifest));
        string? stage = document.RootElement.TryGetProperty("stage", out JsonElement value) ? value.GetString() : null;
        if (!string.Equals(stage, expected, StringComparison.Ordinal))
        {
            throw new NotSupportedException(
                $"{manifest} names stage '{stage}'; this model runs a '{expected}' release. Pick duo-v1-distill for 'dmd' and a causal "
                + "model for 'causal'.");
        }
    }

    private static IReadOnlyList<string> Backbone(string folder)
    {
        if (!Directory.Exists(folder))
        {
            throw new DirectoryNotFoundException(
                $"Duo needs the MiniMax-H3 Ref2VA backbone shards (about 66 GB) in '{folder}'.");
        }
        if (File.Exists(Path.Combine(folder, DuoRepackManifest.FileName)))
        {
            throw new NotSupportedException(
                $"'{folder}' is a DuoRepack output, already rewritten; merging into it again would be wrong. Put the release's own shards there, "
                + $"and a merge of this release's LoRA in realization/{MergedFolderName}.");
        }
        IReadOnlyList<string> shards = HfCheckpointDirectory.WeightFiles(folder);
        if (shards.Count < 2)
        {
            throw new NotSupportedException(
                $"'{folder}' holds one weight file. The released backbone is sharded and stores qkv rows per head; a single file may be a "
                + "repack in [Q; K; V] order, which this recipe would reorder again.");
        }
        return shards;
    }

    private static string Codec(string? overridden, string bundled, string what)
    {
        string path = overridden ?? bundled;
        return File.Exists(path) ? path : throw new FileNotFoundException($"Duo {what} not found at '{path}'.", path);
    }
}
