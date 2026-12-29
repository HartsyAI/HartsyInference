using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Cli.Dispatch;

/// <summary>One song of a batch file: its line, its id, the output path it writes (without extension) and the request it runs.</summary>
/// <param name="Line">The 1-based line of the file.</param>
/// <param name="Id">The song's id: the line's <c>id</c>, or <c>song-NNN</c> by line.</param>
/// <param name="Stem">The output path relative to the batch's folder, without extension.</param>
/// <param name="Request">The request: the command line's values with the line's own fields over them.</param>
internal sealed record MusicBatchSong(int Line, string Id, string Stem, MusicRequest Request);

/// <summary>Reads a JSON Lines batch file into requests. One object per line, with the request's own (API) field names and two more: <c>id</c> and <c>output</c>. Every line is read
/// before any song runs, and every problem names its line, so a typo on line 40 costs seconds and not the thirty songs before it.</summary>
internal static class MusicBatchFile
{
    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        Converters = { new JsonStringEnumConverter() },
    };

    /// <summary>Reads the lines of a batch file against the command line's defaults.</summary>
    /// <param name="lines">The file's lines; blank lines and lines starting with <c>#</c> are skipped.</param>
    /// <param name="defaults">The request the command line describes; a line's own fields replace its fields.</param>
    /// <param name="errors">Every problem found, each starting with its line number.</param>
    /// <returns>The songs, in file order; incomplete when <paramref name="errors"/> is not empty.</returns>
    internal static IReadOnlyList<MusicBatchSong> Parse(IReadOnlyList<string> lines, MusicRequest defaults, out IReadOnlyList<string> errors)
    {
        List<string> problems = [];
        List<MusicBatchSong> songs = [];
        Dictionary<string, int> seenIds = new(StringComparer.OrdinalIgnoreCase);
        JsonObject baseline = (JsonObject)JsonSerializer.SerializeToNode(defaults, Options)!;
        for (int i = 0; i < lines.Count; i++)
        {
            int number = i + 1;
            string text = lines[i].Trim();
            if (text.Length == 0 || text[0] == '#')
            {
                continue;
            }
            try
            {
                MusicBatchSong song = ParseLine(number, text, baseline);
                if (seenIds.TryGetValue(song.Id, out int first))
                {
                    problems.Add($"line {number}: the id '{song.Id}' is already used by line {first}; every song needs its own id, which names its files.");
                    continue;
                }
                seenIds[song.Id] = number;
                songs.Add(song);
            }
            catch (Exception ex) when (ex is JsonException or ArgumentException or InvalidOperationException or FormatException)
            {
                problems.Add($"line {number}: {ex.Message}");
            }
        }
        if (songs.Count == 0 && problems.Count == 0)
        {
            problems.Add("the batch file holds no song: it needs one JSON object per line.");
        }
        errors = problems;
        return songs;
    }

    private static MusicBatchSong ParseLine(int number, string text, JsonObject baseline)
    {
        JsonNode? node = JsonNode.Parse(text);
        if (node is not JsonObject line)
        {
            throw new ArgumentException("a line must be one JSON object.");
        }
        string id = TakeText(line, "id") ?? $"song-{number:000}";
        string? output = TakeText(line, "output");
        string stem = Stem(output ?? id, output is null ? "id" : "output");
        if (output is null) CheckName(id, "id");
        if (line.ContainsKey("model"))
        {
            throw new ArgumentException("'model' cannot change from line to line: a batch loads one model for all its songs. Choose it with -m.");
        }
        JsonObject merged = (JsonObject)baseline.DeepClone();
        foreach ((string name, JsonNode? value) in line.ToArray())
        {
            line.Remove(name);
            merged[name] = value;
        }
        MusicRequest request;
        try
        {
            request = merged.Deserialize<MusicRequest>(Options) ?? throw new ArgumentException("the line holds no request.");
        }
        catch (JsonException ex)
        {
            throw new ArgumentException(ex.Message.Split(" Path:")[0].Trim(), ex);
        }
        return new MusicBatchSong(number, id, stem, request);
    }

    private static string? TakeText(JsonObject line, string name)
    {
        string? key = line.Select(pair => pair.Key).FirstOrDefault(k => string.Equals(k, name, StringComparison.OrdinalIgnoreCase));
        if (key is null)
        {
            return null;
        }
        JsonNode? value = line[key];
        line.Remove(key);
        return value is JsonValue json && json.TryGetValue(out string? text) && !string.IsNullOrWhiteSpace(text)
            ? text.Trim() : throw new ArgumentException($"'{name}' must be a non-empty string.");
    }

    /// <summary>A relative path inside the batch's folder, without an extension: nothing rooted, nothing that climbs out.</summary>
    private static string Stem(string text, string field)
    {
        string path = text.Replace('\\', '/');
        string stem = path.EndsWith(".wav", StringComparison.OrdinalIgnoreCase) ? path[..^4] : path;
        // Batch files move between hosts. Unix treats even C:/song.wav as relative.
        bool drive = path.Length >= 2 && char.IsAsciiLetter(path[0]) && path[1] == ':';
        if (drive || Path.IsPathRooted(path) || path.StartsWith('/') || stem.Split('/').Any(part => part is ".." or "" or "."))
        {
            throw new ArgumentException($"'{field}' must be a plain relative path inside the output folder, not '{text}'.");
        }
        CheckName(stem.Replace("/", ""), field);
        return stem;
    }

    private static void CheckName(string name, string field)
    {
        if (name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || name.Length > 120)
        {
            throw new ArgumentException($"'{field}' '{name}' cannot be a file name (no more than 120 characters, none of {new string(Path.GetInvalidFileNameChars().Where(c => c >= ' ').ToArray())}).");
        }
    }
}
