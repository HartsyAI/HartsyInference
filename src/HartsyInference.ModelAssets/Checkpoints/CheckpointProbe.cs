using System.Buffers.Binary;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Checkpoints;

/// <summary>A header-only snapshot of a checkpoint (tensor names, file-level metadata and the file names that make it
/// up), read without touching tensor data. A directory bundle merges the headers of every <c>*.safetensors</c> file in
/// it. Read errors yield <see cref="Empty"/> rather than throwing, so a capability query never fails on a bad file.</summary>
/// <param name="Keys">Every tensor name, as a full load would map it (GGUF names go through <see cref="CheckpointHeader"/>).</param>
/// <param name="Shapes">Each tensor's shape, keyed like <paramref name="Keys"/>.</param>
/// <param name="Metadata">Safetensors <c>__metadata__</c> strings or the GGUF KV block; the first file's value wins for a bundle.</param>
/// <param name="FileNames">The checkpoint file name without extension, or for a directory its leaf name plus every contained file name. A
/// shard its folder's index names adds that folder's name, and the pipeline folder's when the shard folder is a diffusers
/// component (the build is named there, not in <c>diffusion_pytorch_model-00001-of-00004</c>).</param>
public sealed record CheckpointProbe(IReadOnlySet<string> Keys, IReadOnlyDictionary<string, TensorShape> Shapes,
    IReadOnlyDictionary<string, string> Metadata, IReadOnlyList<string> FileNames)
{
    private const long MaxHeaderBytes = 64L * 1024 * 1024;

    /// <summary>The manifest a diffusers merge script writes into the transformer folder it produces.</summary>
    public const string MergeManifestFileName = "merge_manifest.json";

    /// <summary>Largest manifest read; anything bigger is not a merge manifest.</summary>
    private const long MaxManifestBytes = 64L * 1024;

    /// <summary>The <c>format</c> of each <see cref="MergeManifestFileName"/> that names this checkpoint: the one in a file's folder
    /// whose <c>shards[].name</c> lists that file, or for a directory each one under it listing a <c>.safetensors</c> file in its own
    /// folder. A manifest marks the checkpoint it lists, not every file beside it. It names a build when neither a tensor nor a
    /// file name does: Open Vision Banana's release keeps its shards in <c>final_models/4B/zeroshot/checkpoint-.../transformer/</c>,
    /// whose only signature is this file.</summary>
    public IReadOnlyList<string> ManifestFormats { get; init; } = [];

    /// <summary>A probe with no keys, metadata or names.</summary>
    public static CheckpointProbe Empty { get; } = new CheckpointProbe(new HashSet<string>(StringComparer.Ordinal),
        new Dictionary<string, TensorShape>(StringComparer.Ordinal), new Dictionary<string, string>(StringComparer.Ordinal), []);

    /// <summary>Reads the probe for a checkpoint file or bundle directory; <see cref="Empty"/> when the path is missing.</summary>
    public static CheckpointProbe Read(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return Empty;
        }
        HashSet<string> keys = new HashSet<string>(StringComparer.Ordinal);
        Dictionary<string, TensorShape> shapes = new Dictionary<string, TensorShape>(StringComparer.Ordinal);
        Dictionary<string, string> metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        List<string> fileNames = new List<string>();
        if (File.Exists(path))
        {
            fileNames.Add(Path.GetFileNameWithoutExtension(path));
            IReadOnlyList<string> files = ShardSetOf(path);
            if (files.Count > 1)
                AddContainerNames(path, fileNames);
            foreach (string file in files)
                ReadFileInto(file, keys, shapes, metadata);
            if (files.Count == 1 && keys.Contains("dl2_patch_embed.weight") && keys.Contains("dl2_unpatch.weight"))
                AddContainerNames(path, fileNames);
            string full = Path.GetFullPath(path);
            string? folder = Path.GetDirectoryName(full);
            return new CheckpointProbe(keys, shapes, metadata, fileNames)
            {
                ManifestFormats = folder is null ? []
                    : ManifestFormatsOf([(Path.Combine(folder, MergeManifestFileName), [Path.GetFileName(full)])]),
            };
        }
        if (!Directory.Exists(path))
        {
            return Empty;
        }
        fileNames.Add(Path.GetFileName(Path.TrimEndingDirectorySeparator(path)));
        // One walk: the weights, and the manifests with the weight files beside each.
        List<string> manifests = [];
        Dictionary<string, List<string>> weightsByFolder = new(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (string file in Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories))
            {
                string name = Path.GetFileName(file);
                if (string.Equals(name, MergeManifestFileName, StringComparison.OrdinalIgnoreCase))
                {
                    manifests.Add(file);
                    continue;
                }
                if (!string.Equals(Path.GetExtension(file), ".safetensors", StringComparison.OrdinalIgnoreCase))
                    continue;
                fileNames.Add(Path.GetFileNameWithoutExtension(file));
                ReadFileInto(file, keys, shapes, metadata);
                string folder = Path.GetDirectoryName(file) ?? "";
                if (!weightsByFolder.TryGetValue(folder, out List<string>? names))
                    weightsByFolder[folder] = names = [];
                names.Add(name);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Logs.Warning($"[CheckpointProbe] Could not scan '{path}': {ex.Message}");
        }
        return new CheckpointProbe(keys, shapes, metadata, fileNames)
        {
            ManifestFormats = ManifestFormatsOf(manifests.Select(manifest =>
                (manifest, (IReadOnlyCollection<string>)(weightsByFolder.GetValueOrDefault(Path.GetDirectoryName(manifest) ?? "") ?? [])))),
        };
    }

    /// <summary>The <c>format</c> string of each readable manifest in <paramref name="manifests"/> whose <c>shards[].name</c> lists one
    /// of its <c>Weights</c> (file names in the manifest's folder), in order. A missing file adds nothing; an oversized or malformed
    /// one, one without a string <c>format</c>, or one that lists none of the weights adds nothing and says so at debug level. A
    /// UTF-8 byte-order mark is accepted. Only these files are read, and nothing is fetched.</summary>
    private static IReadOnlyList<string> ManifestFormatsOf(IEnumerable<(string Manifest, IReadOnlyCollection<string> Weights)> manifests)
    {
        List<string> formats = [];
        foreach ((string manifest, IReadOnlyCollection<string> weights) in manifests)
        {
            try
            {
                FileInfo info = new FileInfo(manifest);
                if (!info.Exists)
                    continue;
                if (info.Length > MaxManifestBytes)
                {
                    Logs.Debug($"[CheckpointProbe] Ignoring '{manifest}': {info.Length} bytes is over the {MaxManifestBytes}-byte manifest limit.");
                    continue;
                }
                byte[] bytes = File.ReadAllBytes(manifest);
                ReadOnlyMemory<byte> json = bytes.AsSpan().StartsWith(Utf8Bom) ? bytes.AsMemory(Utf8Bom.Length) : bytes;
                using JsonDocument document = JsonDocument.Parse(json);
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object
                    || !root.TryGetProperty("format", out JsonElement format) || format.ValueKind != JsonValueKind.String
                    || format.GetString() is not { Length: > 0 } value)
                {
                    Logs.Debug($"[CheckpointProbe] Ignoring '{manifest}': no string \"format\" field.");
                    continue;
                }
                if (!ListsAny(root, weights))
                {
                    Logs.Debug($"[CheckpointProbe] Ignoring '{manifest}': its shards[].name lists none of {string.Join(", ", weights)}.");
                    continue;
                }
                formats.Add(value);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
            {
                Logs.Debug($"[CheckpointProbe] Ignoring '{manifest}': {ex.Message}");
            }
        }
        return formats;
    }

    private static ReadOnlySpan<byte> Utf8Bom => [0xEF, 0xBB, 0xBF];

    /// <summary>True when the manifest's <c>shards</c> array holds an entry whose string <c>name</c> is one of <paramref name="weights"/>
    /// (compared as file names are on Windows, ignoring case).</summary>
    private static bool ListsAny(JsonElement root, IReadOnlyCollection<string> weights)
    {
        if (weights.Count == 0 || !root.TryGetProperty("shards", out JsonElement shards) || shards.ValueKind != JsonValueKind.Array)
            return false;
        foreach (JsonElement shard in shards.EnumerateArray())
        {
            if (shard.ValueKind == JsonValueKind.Object && shard.TryGetProperty("name", out JsonElement name)
                && name.ValueKind == JsonValueKind.String && weights.Contains(name.GetString() ?? "", StringComparer.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    /// <summary>The whole shard set <paramref name="file"/> belongs to (<see cref="HfCheckpointDirectory.CheckpointFiles"/>),
    /// or the file alone when its index cannot be read: a probe never throws.</summary>
    private static IReadOnlyList<string> ShardSetOf(string file)
    {
        try
        {
            return HfCheckpointDirectory.CheckpointFiles(file);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidDataException
            or KeyNotFoundException or InvalidOperationException)
        {
            Logs.Warning($"[CheckpointProbe] Could not read the shard index beside '{file}': {ex.Message}");
            return [file];
        }
    }

    /// <summary>Adds the shard folder's name, and its parent's when the parent is a diffusers pipeline folder.</summary>
    private static void AddContainerNames(string shard, List<string> fileNames)
    {
        string? folder = Path.GetDirectoryName(Path.GetFullPath(shard));
        if (folder is null)
            return;
        fileNames.Add(Path.GetFileName(folder));
        string? pipeline = Path.GetDirectoryName(folder);
        if (pipeline is not null && File.Exists(Path.Combine(pipeline, "model_index.json")))
            fileNames.Add(Path.GetFileName(pipeline));
    }

    /// <summary>True when every one of <paramref name="markers"/> is a tensor name in this checkpoint.</summary>
    public bool HasAllKeys(IReadOnlyList<string> markers)
    {
        foreach (string marker in markers)
        {
            if (!Keys.Contains(marker))
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>True when any tensor name contains one of <paramref name="fragments"/> (ordinal).</summary>
    public bool AnyKeyContains(params string[] fragments)
    {
        foreach (string key in Keys)
        {
            foreach (string fragment in fragments)
            {
                if (key.Contains(fragment, StringComparison.Ordinal))
                {
                    return true;
                }
            }
        }
        return false;
    }

    /// <summary>The metadata value for <paramref name="key"/>, or null when absent or blank.</summary>
    public string? GetMetadata(string key) =>
        Metadata.TryGetValue(key, out string? value) && !string.IsNullOrWhiteSpace(value) ? value : null;

    // Safetensors keeps a hand-rolled JSON read so a header-only file still answers; a GGUF goes through
    // CheckpointHeader so its names map exactly as a full load maps them.
    private static void ReadFileInto(string path, HashSet<string> keys, Dictionary<string, TensorShape> shapes,
        Dictionary<string, string> metadata)
    {
        try
        {
            if (!CheckpointSource.TrySniff(path, out ModelFormat format))
            {
                return;
            }
            if (format == ModelFormat.Gguf)
            {
                CheckpointHeader header = CheckpointHeader.Read(path);
                foreach (KeyValuePair<string, SafeTensorDescriptor> descriptor in header.Descriptors)
                {
                    keys.Add(descriptor.Key);
                    shapes.TryAdd(descriptor.Key, descriptor.Value.Shape);
                }
                foreach (KeyValuePair<string, string> entry in header.Metadata)
                {
                    metadata.TryAdd(entry.Key, entry.Value);
                }
                return;
            }
            using FileStream stream = File.OpenRead(path);
            Span<byte> lengthBuffer = stackalloc byte[8];
            stream.ReadExactly(lengthBuffer);
            long headerLength = BinaryPrimitives.ReadInt64LittleEndian(lengthBuffer);
            if (headerLength is <= 0 or > MaxHeaderBytes)
            {
                return;
            }
            byte[] json = new byte[headerLength];
            stream.ReadExactly(json, 0, (int)headerLength);
            using JsonDocument document = JsonDocument.Parse(json);
            foreach (JsonProperty property in document.RootElement.EnumerateObject())
            {
                if (!string.Equals(property.Name, "__metadata__", StringComparison.Ordinal))
                {
                    keys.Add(property.Name);
                    if (property.Value.ValueKind == JsonValueKind.Object
                        && property.Value.TryGetProperty("shape", out JsonElement shape) && shape.ValueKind == JsonValueKind.Array
                        && shape.GetArrayLength() <= TensorShape.MaxRank)
                    {
                        long[] dims = new long[shape.GetArrayLength()];
                        int i = 0;
                        foreach (JsonElement dim in shape.EnumerateArray())
                        {
                            dims[i++] = dim.GetInt64();
                        }
                        shapes.TryAdd(property.Name, new TensorShape(dims));
                    }
                    continue;
                }
                if (property.Value.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                foreach (JsonProperty entry in property.Value.EnumerateObject())
                {
                    if (entry.Value.ValueKind == JsonValueKind.String)
                    {
                        metadata.TryAdd(entry.Name, entry.Value.GetString()!);
                    }
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidDataException
            or InvalidOperationException or ArgumentException or HartsyInferenceException)
        {
            Logs.Warning($"[CheckpointProbe] Header read failed for '{path}': {ex.Message}");
        }
    }
}
