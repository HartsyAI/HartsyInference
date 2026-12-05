using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.Core.Runtime;

namespace HartsyInference.ModelAssets.Duo;

/// <summary>The sha256 manifest written beside a Duo repack: each output file with its size and hash, the source files it was made from, and free-form notes (licence, pins) the caller supplies.</summary>
public static class DuoRepackManifest
{
    public const string FileName = "duo-repack-manifest.json";

    /// <summary>The <c>sources</c> key under which <c>DuoRepack merge</c> records <see cref="LoraDataSha256"/> of the LoRA it merged.</summary>
    public const string LoraSha256Source = "lora_sha256";

    /// <summary>The <c>notes</c> key naming the command that wrote the manifest (<c>DuoRepack merge</c>, <c>DuoRepack tables</c>).</summary>
    public const string ToolNote = "tool";

    /// <summary>The <c>sources</c> key holding <see cref="BackboneIdentity"/> of the backbone a merge or a table file was made from.</summary>
    public const string BackboneIdentitySource = "backbone_identity";

    /// <summary>The <c>notes</c> keys of the merge settings a reader must agree with: LoRA key prefix, alpha (empty for alpha = rank),
    /// input qkv order, heads and head dim, and whether the block adaln_proj was left out.</summary>
    public const string FamilyNote = "family", AlphaNote = "alpha", InputQkvNote = "input_qkv", HeadsNote = "heads", HeadDimNote = "head_dim",
        DropAdalnNote = "drop_adaln";

    /// <summary>The <see cref="ToolNote"/> values of a BF16 merge and of its int8 quantization.</summary>
    public const string MergeTool = "DuoRepack merge", QuantizeTool = "DuoRepack quantize";

    /// <summary>The <c>notes</c> keys of a quantized repack: its weight format, ConvRot group and the block linears that keep a dense product.</summary>
    public const string QuantNote = "quant", ConvRotGroupNote = "convrot_group", FullPrecisionNote = "full_precision";

    /// <summary>The <c>sources</c> keys of a quantized repack: the merge it read and the sha256 of that merge's manifest.</summary>
    public const string MergedSource = "merged", MergedManifestSource = "merged_manifest_sha256";

    /// <summary>What a manifest records: notes, sources and the written files.</summary>
    public sealed record Contents(IReadOnlyDictionary<string, string> Notes, IReadOnlyDictionary<string, string> Sources, IReadOnlyList<DuoRepackFile> Files);

    /// <summary>The first of <paramref name="files"/> under <paramref name="folder"/> that is missing or not the size the manifest records, or null. A
    /// file behind a symbolic link is sized by its target, so a merge whose shards were linked into place still verifies.</summary>
    public static DuoRepackFile? ChangedFile(string folder, IEnumerable<DuoRepackFile> files) => ChangedFile(folder, files, FileSystemPathIdentity.ReadLink);

    /// <summary><see cref="ChangedFile(string, IEnumerable{DuoRepackFile})"/> with the link reader supplied, for tests where links cannot be created.</summary>
    internal static DuoRepackFile? ChangedFile(string folder, IEnumerable<DuoRepackFile> files, Func<string, string?> readLink)
    {
        ArgumentNullException.ThrowIfNull(files);
        foreach (DuoRepackFile file in files)
        {
            string path = Path.Combine(folder, file.RelativePath);
            // OrZero is 0 for a missing file or a dangling link, so an empty recorded file must also exist.
            long size = LinkedFileLength.OrZero(path, readLink);
            if (size != file.Bytes || (size == 0 && !File.Exists(path))) return file;
        }
        return null;
    }

    /// <summary>Identifies the LoRA a merge read by its data bytes: for a distributed-checkpoint folder, the sha256 of each <c>*.distcp</c> file in
    /// name order joined by commas (the released folders hold one, so this is that file's LFS sha256); for a file, its sha256. The <c>.metadata</c> is
    /// left out, since the 1.0 and 1.2 causal releases share it.</summary>
    public static string LoraDataSha256(string loraPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(loraPath);
        if (File.Exists(loraPath)) return HashFile(loraPath);
        string[] data = Directory.Exists(loraPath) ? Directory.GetFiles(loraPath, "*.distcp", SearchOption.TopDirectoryOnly) : [];
        if (data.Length == 0) throw new FileNotFoundException($"No LoRA data at '{loraPath}': expected a file or a folder of .distcp files.", loraPath);
        Array.Sort(data, StringComparer.Ordinal);
        return string.Join(',', data.Select(HashFile));
    }

    /// <summary>Identifies a backbone shard set without hashing its 66 GB: the sha256 of its <c>model.safetensors.index.json</c> (which names every
    /// tensor and shard and its total size), or, with no index, the sorted shard names and sizes.</summary>
    public static string BackboneIdentity(string backboneDir)
    {
        ArgumentException.ThrowIfNullOrEmpty(backboneDir);
        string index = Path.Combine(backboneDir, "model.safetensors.index.json");
        if (File.Exists(index)) return "index:" + HashFile(index);
        string[] shards = Directory.GetFiles(backboneDir, "*.safetensors", SearchOption.TopDirectoryOnly);
        if (shards.Length == 0) throw new FileNotFoundException($"No safetensors shards in {backboneDir}.");
        Array.Sort(shards, StringComparer.Ordinal);
        return "shards:" + string.Join(',', shards.Select(s => $"{Path.GetFileName(s)}={new FileInfo(s).Length}"));
    }

    /// <summary>Writes the manifest of a <see cref="DuoRepacker.MergeBackbone"/> output: the files, the backbone and LoRA it read with their
    /// identities, and every merge setting a reader must agree with. <paramref name="lora"/> is the source the merge read.</summary>
    public static IReadOnlyList<DuoRepackFile> WriteMerge(string outputDir, IEnumerable<string> written, string backboneDir, string loraPath,
        DuoLoraSource lora, DuoMergeOptions options, IReadOnlyDictionary<string, string> notes)
    {
        ArgumentNullException.ThrowIfNull(lora);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(notes);
        Dictionary<string, string> allNotes = new(notes, StringComparer.Ordinal)
        {
            [ToolNote] = MergeTool,
            [FamilyNote] = lora.FamilyPrefix ?? "",
            [AlphaNote] = options.Alpha?.ToString("R", System.Globalization.CultureInfo.InvariantCulture) ?? "",
            [InputQkvNote] = options.InputQkv.ToString(),
            [HeadsNote] = options.Heads.ToString(System.Globalization.CultureInfo.InvariantCulture),
            [HeadDimNote] = options.HeadDim.ToString(System.Globalization.CultureInfo.InvariantCulture),
            [DropAdalnNote] = options.DropBlockAdalnProj ? "true" : "false",
        };
        return Write(outputDir, written, new Dictionary<string, string>
        {
            ["backbone"] = backboneDir, ["lora"] = loraPath, [LoraSha256Source] = LoraDataSha256(loraPath),
            [BackboneIdentitySource] = BackboneIdentity(backboneDir),
        }, allNotes);
    }

    /// <summary>Writes the manifest of a <see cref="DuoQuantizer.QuantizeMerged"/> output: the files, the merge's sources (LoRA data and backbone
    /// identity) and merge settings carried over unchanged, the merge folder with its manifest's sha256, and the quantization settings.</summary>
    public static IReadOnlyList<DuoRepackFile> WriteQuantized(string outputDir, IEnumerable<string> written, string mergedDir,
        DuoQuantizeOptions options, IReadOnlyDictionary<string, string> notes)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(notes);
        Contents merge = Read(mergedDir);
        Dictionary<string, string> allNotes = new(notes, StringComparer.Ordinal);
        foreach (string key in new[] { FamilyNote, AlphaNote, InputQkvNote, HeadsNote, HeadDimNote, DropAdalnNote })
        {
            allNotes[key] = merge.Notes.TryGetValue(key, out string? value) ? value
                : throw new InvalidDataException($"'{mergedDir}' does not record '{key}'; merge again with this DuoRepack.");
        }
        allNotes[ToolNote] = QuantizeTool;
        allNotes[QuantNote] = DuoQuantizer.QuantFormat;
        allNotes[ConvRotGroupNote] = options.GroupSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        allNotes[FullPrecisionNote] = string.Join(',', options.FullPrecision.Order(StringComparer.Ordinal));
        Dictionary<string, string> sources = new(merge.Sources, StringComparer.Ordinal)
        {
            [MergedSource] = mergedDir, [MergedManifestSource] = HashFile(Path.Combine(mergedDir, FileName)),
        };
        return Write(outputDir, written, sources, allNotes);
    }

    /// <summary>Reads the manifest in <paramref name="folder"/>.</summary>
    /// <exception cref="InvalidDataException">The file is not a manifest this class writes.</exception>
    public static Contents Read(string folder)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        string path = Path.Combine(folder, FileName);
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            JsonElement root = document.RootElement;
            static Dictionary<string, string> Strings(JsonElement root, string name) =>
                root.TryGetProperty(name, out JsonElement element) && element.ValueKind == JsonValueKind.Object
                    ? element.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString() ?? "", StringComparer.Ordinal)
                    : new Dictionary<string, string>(StringComparer.Ordinal);
            List<DuoRepackFile> files = [];
            if (root.TryGetProperty("files", out JsonElement list) && list.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement file in list.EnumerateArray())
                {
                    files.Add(new DuoRepackFile(file.GetProperty("path").GetString()!, file.GetProperty("bytes").GetInt64(), file.GetProperty("sha256").GetString()!));
                }
            }
            return new Contents(Strings(root, "notes"), Strings(root, "sources"), files);
        }
        catch (Exception error) when (error is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            throw new InvalidDataException($"'{path}' is not a DuoRepack manifest: {error.Message}", error);
        }
    }

    /// <summary>Hashes <paramref name="relativePaths"/> under <paramref name="folder"/> and writes <see cref="FileName"/> there. Returns the hashed files.</summary>
    public static IReadOnlyList<DuoRepackFile> Write(string folder, IEnumerable<string> relativePaths,
        IReadOnlyDictionary<string, string> sources, IReadOnlyDictionary<string, string> notes)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        ArgumentNullException.ThrowIfNull(relativePaths);
        ArgumentNullException.ThrowIfNull(sources);
        ArgumentNullException.ThrowIfNull(notes);

        List<DuoRepackFile> files = [];
        foreach (string relative in relativePaths.Order(StringComparer.Ordinal))
        {
            string full = Path.Combine(folder, relative);
            files.Add(new DuoRepackFile(relative.Replace('\\', '/'), new FileInfo(full).Length, HashFile(full)));
        }

        string path = Path.Combine(folder, FileName);
        using FileStream stream = File.Create(path);
        using Utf8JsonWriter json = new(stream, new JsonWriterOptions { Indented = true });
        json.WriteStartObject();
        json.WriteNumber("schema", 1);
        json.WriteStartObject("notes");
        foreach (KeyValuePair<string, string> note in notes.OrderBy(static n => n.Key, StringComparer.Ordinal)) json.WriteString(note.Key, note.Value);
        json.WriteEndObject();
        json.WriteStartObject("sources");
        foreach (KeyValuePair<string, string> source in sources.OrderBy(static s => s.Key, StringComparer.Ordinal)) json.WriteString(source.Key, source.Value);
        json.WriteEndObject();
        json.WriteStartArray("files");
        foreach (DuoRepackFile file in files)
        {
            json.WriteStartObject();
            json.WriteString("path", file.RelativePath);
            json.WriteNumber("bytes", file.Bytes);
            json.WriteString("sha256", file.Sha256);
            json.WriteEndObject();
        }
        json.WriteEndArray();
        json.WriteEndObject();
        return files;
    }

    /// <summary>Lower-case hex SHA-256 of a file.</summary>
    public static string HashFile(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }
}
