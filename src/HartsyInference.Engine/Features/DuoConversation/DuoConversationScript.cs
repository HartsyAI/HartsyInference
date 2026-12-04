using System.Text.Json;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>A scripted conversation read from a folder, for the offline route: <c>script.json</c> names the assistant (<c>description</c>,
/// <c>portrait</c>, optional <c>userImage</c>) and the user's timestamped turns, each <c>{ "at": seconds, "text": "...", "seconds": n }</c> or
/// <c>{ "at": seconds, "wav": "file.wav" }</c> (any WAV the engine reads, mixed to 16 kHz mono). Files are named relative to the folder and must stay
/// inside it.</summary>
public sealed record DuoConversationScript(string? Description, string? PortraitPath, string? UserImagePath, IReadOnlyList<DuoUserTurn> Turns)
{
    /// <summary>The script's file name inside its folder.</summary>
    public const string FileName = "script.json";

    private static readonly JsonSerializerOptions _json = new()
    {
        PropertyNameCaseInsensitive = true, UnmappedMemberHandling = System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow,
    };

    /// <summary>True when any turn is speech, which needs a recogniser.</summary>
    public bool HasSpeech => Turns.Any(t => t.Speech is not null);

    /// <summary>Reads the script in <paramref name="folder"/>.</summary>
    /// <exception cref="InvalidDataException">The script is missing or malformed, a turn has neither or both of text and wav, the turns are out of
    /// order, or a named file is missing or outside the folder.</exception>
    public static DuoConversationScript Read(string folder)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        string path = Path.Combine(folder, FileName);
        if (!File.Exists(path))
        {
            throw new InvalidDataException($"{path} does not exist.");
        }
        ScriptFile file;
        try
        {
            file = JsonSerializer.Deserialize<ScriptFile>(File.ReadAllText(path), _json) ?? throw new InvalidDataException($"{path} is empty.");
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException)
        {
            throw new InvalidDataException($"{path} is not a conversation script: {ex.Message}", ex);
        }
        if (file.Turns is not { Count: > 0 })
        {
            throw new InvalidDataException($"{path} names no turns.");
        }
        List<DuoUserTurn> turns = [];
        for (int i = 0; i < file.Turns.Count; i++)
        {
            TurnFile turn = file.Turns[i] ?? throw new InvalidDataException($"{path}: turn {i} is null.");
            if (turn.At is not double at)
            {
                throw new InvalidDataException($"{path}: turn {i} has no \"at\" (its start in seconds).");
            }
            if (string.IsNullOrWhiteSpace(turn.Text) == string.IsNullOrEmpty(turn.Wav))
            {
                throw new InvalidDataException($"{path}: turn {i} needs one of text and wav.");
            }
            if (turns.Count > 0 && at < turns[^1].StartSeconds)
            {
                throw new InvalidDataException($"{path}: turn {i} starts at {at} s, before the turn ahead of it.");
            }
            try
            {
                turns.Add(turn.Wav is { Length: > 0 } wav
                    ? DuoUserTurn.FromSpeech(at, AudioClipCodec.DecodeMono(
                        new AudioClip { Data = File.ReadAllBytes(Inside(folder, wav, $"turn {i} wav")) }, IDuoUserSpeechTranscriber.SampleRate))
                    : DuoUserTurn.FromText(at, turn.Text!, turn.Seconds));
            }
            catch (ArgumentException ex)
            {
                throw new InvalidDataException($"{path}: turn {i}: {ex.Message}", ex);
            }
        }
        return new DuoConversationScript(file.Description,
            file.Portrait is { Length: > 0 } p ? Inside(folder, p, "portrait") : null,
            file.UserImage is { Length: > 0 } u ? Inside(folder, u, "userImage") : null, turns);
    }

    /// <summary>A file the script names: relative, inside the folder (a link must point inside it too), and present. Paths compare case-blind only
    /// on Windows, where the file system is.</summary>
    private static string Inside(string folder, string name, string field)
    {
        if (Path.IsPathRooted(name))
        {
            throw new InvalidDataException($"{field}: {name} is an absolute path; the script names files inside its folder.");
        }
        StringComparison comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        string root = Path.GetFullPath(folder).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar;
        string full = Path.GetFullPath(Path.Combine(root, name));
        if (!full.StartsWith(root, comparison))
        {
            throw new InvalidDataException($"{field}: {name} resolves outside the folder.");
        }
        if (!File.Exists(full))
        {
            throw new InvalidDataException($"{field}: {name} does not exist.");
        }
        if (new FileInfo(full).ResolveLinkTarget(returnFinalTarget: true) is { } target && !target.FullName.StartsWith(root, comparison))
        {
            throw new InvalidDataException($"{field}: {name} is a link to a file outside the folder.");
        }
        return full;
    }

    private sealed class ScriptFile
    {
        public string? Description { get; set; }

        public string? Portrait { get; set; }

        public string? UserImage { get; set; }

        public List<TurnFile?>? Turns { get; set; }
    }

    private sealed class TurnFile
    {
        public double? At { get; set; }

        public string? Text { get; set; }

        public double? Seconds { get; set; }

        public string? Wav { get; set; }
    }
}
