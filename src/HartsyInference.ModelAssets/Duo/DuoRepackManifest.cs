using System.Security.Cryptography;
using System.Text.Json;

namespace HartsyInference.ModelAssets.Duo;

/// <summary>The sha256 manifest written beside a Duo repack: each output file with its size and hash, the source files it was made from, and free-form notes (licence, pins) the caller supplies.</summary>
public static class DuoRepackManifest
{
    public const string FileName = "duo-repack-manifest.json";

    /// <summary>The <c>sources</c> key under which <c>DuoRepack merge</c> records <see cref="LoraDataSha256"/> of the LoRA it merged.</summary>
    public const string LoraSha256Source = "lora_sha256";

    /// <summary>The <c>notes</c> key naming the command that wrote the manifest (<c>DuoRepack merge</c>, <c>DuoRepack tables</c>).</summary>
    public const string ToolNote = "tool";

    /// <summary>What a manifest records: notes, sources and the written files.</summary>
    public sealed record Contents(IReadOnlyDictionary<string, string> Notes, IReadOnlyDictionary<string, string> Sources, IReadOnlyList<DuoRepackFile> Files);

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
