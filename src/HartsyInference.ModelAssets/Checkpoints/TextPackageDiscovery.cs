using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.ModelAssets.Quant;

namespace HartsyInference.ModelAssets.Checkpoints;

/// <summary>How a text model package is stored on disk.</summary>
public enum TextPackageFormat
{
    /// <summary>A Hugging Face checkpoint directory: a config, a shard index or safetensors shards, and optionally a tokenizer.</summary>
    SafetensorsShards,

    /// <summary>One GGUF file.</summary>
    Gguf,

    /// <summary>A llama.cpp split GGUF: every <c>name-00001-of-000NN.gguf</c> part of one model.</summary>
    SplitGguf,
}

/// <summary>A companion file that goes with a package but is not a model of its own, such as a vision tower (<c>mmproj</c>).</summary>
public sealed record TextPackageSidecar(string Role, string Path);

/// <summary>Whether a package can run DSpark speculation, and the reason when it cannot.</summary>
public sealed record TextPackageSpeculation(bool Supported, string Reason);

/// <summary>One text model found on disk. <see cref="EntryPath"/> is the entry point: the checkpoint directory, the GGUF file, or, for a split, its first part.</summary>
public sealed record TextModelPackage(
    string Id,
    string EntryPath,
    TextPackageFormat Format,
    IReadOnlyList<string> Files,
    long TotalBytes,
    string? Family,
    string? Quant,
    IReadOnlyList<TextPackageSidecar> Sidecars,
    TextPackageSpeculation Speculation,
    IReadOnlyList<string> Problems);

/// <summary>Finds the text model packages under a directory tree, from file names and checkpoint configs alone; no weight file is opened.</summary>
/// <remarks>A Hugging Face checkpoint directory (see <see cref="HfCheckpointDirectory.TryProbe"/>) is one package whose shards are its parts, and the scan does not descend into it.
/// Each other <c>.gguf</c> file is one package, except an <c>mmproj</c> GGUF, which is the vision sidecar of the models beside it, and the parts of a llama.cpp split
/// (<c>name-00001-of-000NN.gguf</c>), which together are one package. Hidden directories are skipped, and the scan stops at a fixed depth.</remarks>
public static class TextPackageDiscovery
{
    private const int MaxDepth = 6;

    private const string GgufReason = "GGUF packages carry no DSpark draft head";

    private static readonly Regex SplitPart = new(@"^(?<stem>.+)-(?<index>\d{5})-of-(?<total>\d{5})\.gguf$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    /// <summary>The packages under <paramref name="root"/>, ordered by <see cref="TextModelPackage.Id"/>. A missing directory yields none.</summary>
    public static IReadOnlyList<TextModelPackage> Discover(string root)
    {
        string scanRoot = Path.GetFullPath(root);
        List<TextModelPackage> found = [];
        if (Directory.Exists(scanRoot))
            Visit(scanRoot, scanRoot, depth: 0, found);
        return [.. found.OrderBy(p => p.Id, StringComparer.Ordinal)];
    }

    private static void Visit(string scanRoot, string directory, int depth, List<TextModelPackage> found)
    {
        HfCheckpointInfo? checkpoint = HfCheckpointDirectory.TryProbe(directory);
        if (checkpoint is not null)
        {
            found.Add(CheckpointPackage(scanRoot, checkpoint));
            return;
        }

        string[] ggufs = [.. Directory.EnumerateFiles(directory, "*.gguf").OrderBy(f => f, StringComparer.Ordinal)];
        string[] sidecars = [.. ggufs.Where(IsMmproj)];

        List<TextModelPackage> models = [];
        SortedDictionary<(string Stem, int Total), SortedList<int, string>> splits = new();
        foreach (string file in ggufs.Where(f => !IsMmproj(f)))
        {
            Match part = SplitPart.Match(Path.GetFileName(file));
            if (part.Success)
            {
                (string Stem, int Total) key = (part.Groups["stem"].Value, int.Parse(part.Groups["total"].Value, System.Globalization.CultureInfo.InvariantCulture));
                if (!splits.TryGetValue(key, out SortedList<int, string>? parts))
                    splits[key] = parts = new SortedList<int, string>();
                parts[int.Parse(part.Groups["index"].Value, System.Globalization.CultureInfo.InvariantCulture)] = file;
            }
            else
            {
                models.Add(SingleGgufPackage(scanRoot, file));
            }
        }
        foreach (((string stem, int total), SortedList<int, string> parts) in splits)
            models.Add(SplitPackage(scanRoot, Path.Combine(directory, stem), total, parts));
        found.AddRange(AttachSidecars(models, sidecars));

        if (depth >= MaxDepth) return;
        foreach (string sub in Directory.EnumerateDirectories(directory).OrderBy(d => d, StringComparer.Ordinal))
        {
            if (Path.GetFileName(sub).StartsWith('.')) continue;
            Visit(scanRoot, sub, depth + 1, found);
        }
    }

    private static TextModelPackage CheckpointPackage(string scanRoot, HfCheckpointInfo checkpoint)
    {
        List<string> problems = [];
        bool hasDraft = false;
        HashSet<string> named = new(StringComparer.Ordinal);
        if (checkpoint.IndexPath is not null)
        {
            try
            {
                using JsonDocument index = JsonDocument.Parse(File.ReadAllBytes(checkpoint.IndexPath));
                if (index.RootElement.TryGetProperty("weight_map", out JsonElement map) && map.ValueKind == JsonValueKind.Object)
                {
                    foreach (JsonProperty entry in map.EnumerateObject())
                    {
                        hasDraft |= entry.Name.StartsWith("mtp.", StringComparison.Ordinal);
                        if (entry.Value.ValueKind == JsonValueKind.String) named.Add(entry.Value.GetString()!);
                    }
                }
            }
            catch (Exception exception) when (exception is JsonException or IOException or UnauthorizedAccessException)
            {
                problems.Add($"shard index unreadable: {exception.Message}");
            }
        }

        string[] shards = [.. Directory.EnumerateFiles(checkpoint.Root, "*.safetensors").OrderBy(f => f, StringComparer.Ordinal)];
        string[] missing = [.. named.Where(name => !File.Exists(Path.Combine(checkpoint.Root, name))).OrderBy(n => n, StringComparer.Ordinal)];
        if (missing.Length > 0)
            problems.Add($"{missing.Length} shard(s) named by the index are missing: {string.Join(", ", missing)}");

        TextPackageSpeculation speculation = checkpoint.Flavor == QuantFlavor.Mlx
            ? new(false, "MLX checkpoints are not served with DSpark speculation")
            : hasDraft
                ? new(false, "DSpark speculation is not wired into serving yet")
                : new(false, "no DSpark draft head (mtp) in this checkpoint");

        return new TextModelPackage(
            RelativeId(scanRoot, checkpoint.Root), checkpoint.Root, TextPackageFormat.SafetensorsShards,
            [.. shards.Select(f => Path.GetFileName(f) ?? f)], shards.Sum(s => new FileInfo(s).Length),
            checkpoint.ModelType, checkpoint.Flavor?.ToString(), [], speculation, problems);
    }

    private static TextModelPackage SingleGgufPackage(string scanRoot, string file) =>
        new(RelativeId(scanRoot, file), file, TextPackageFormat.Gguf, [Path.GetFileName(file) ?? file], new FileInfo(file).Length,
            null, null, [], new(false, GgufReason), []);

    private static TextModelPackage SplitPackage(string scanRoot, string stemPath, int total, SortedList<int, string> parts)
    {
        List<string> problems = [];
        List<int> missing = [.. Enumerable.Range(1, total).Where(i => !parts.ContainsKey(i))];
        if (missing.Count > 0)
            problems.Add($"missing part(s) {string.Join(", ", missing)} of {total}");
        // The loader refuses a split file outright (GgufSplitDetector), so a complete split is still not loadable as it stands.
        problems.Add("split GGUF: the loader reads single files only; merge the parts with llama-gguf-split first");

        IReadOnlyList<string> names = [.. parts.Values.Select(f => Path.GetFileName(f) ?? f)];
        return new TextModelPackage(
            RelativeId(scanRoot, stemPath), parts.Values[0], TextPackageFormat.SplitGguf, names,
            parts.Values.Sum(f => new FileInfo(f).Length), null, null, [], new(false, GgufReason), problems);
    }

    /// <summary>Attaches a directory's <c>mmproj</c> to the model it belongs to. A lone model takes the first one (any others are named as problems). Several models sharing a directory cannot be told apart by name, so none takes it, and each says so.</summary>
    private static IReadOnlyList<TextModelPackage> AttachSidecars(List<TextModelPackage> models, string[] sidecars)
    {
        if (sidecars.Length == 0 || models.Count == 0) return models;
        string first = Path.GetFileName(sidecars[0]) ?? sidecars[0];
        if (models.Count == 1)
        {
            List<string> problems = [.. models[0].Problems];
            if (sidecars.Length > 1)
                problems.Add($"{sidecars.Length} mmproj sidecars beside this model; using {first}");
            return [models[0] with { Sidecars = [new TextPackageSidecar("vision", sidecars[0])], Problems = problems }];
        }
        return [.. models.Select(m => m with
        {
            Problems = [.. m.Problems, $"mmproj {first} is not attached: {models.Count} models share this directory"],
        })];
    }

    private static bool IsMmproj(string file) => Path.GetFileName(file).Contains("mmproj", StringComparison.OrdinalIgnoreCase);

    /// <summary>The package's id: its path relative to the scanned root, with forward slashes, or the root's own name for the root itself.</summary>
    private static string RelativeId(string scanRoot, string path)
    {
        string relative = Path.GetRelativePath(scanRoot, path).Replace(Path.DirectorySeparatorChar, '/');
        return relative == "." ? Path.GetFileName(scanRoot) : relative;
    }
}
