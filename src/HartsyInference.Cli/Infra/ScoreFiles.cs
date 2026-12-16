using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Requests;
using Spectre.Console;

namespace HartsyInference.Cli.Infra;

/// <summary>Reading, writing and printing for the <c>hartsy score</c> commands.</summary>
internal static class ScoreFiles
{
    /// <summary>Reads a score as UTF-8 bytes exactly as stored: a byte order mark stays in the text and is refused as part of it, as the reference does.</summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="DecoderFallbackException">The file is not valid UTF-8.</exception>
    internal static string Read(string path)
    {
        if (!File.Exists(path)) throw new FileNotFoundException($"Score file not found: {path}", path);
        return new UTF8Encoding(false, true).GetString(File.ReadAllBytes(path));
    }

    /// <summary>Writes a score as UTF-8 without a byte order mark and with its line endings untouched.</summary>
    /// <exception cref="IOException">The output exists and <paramref name="overwrite"/> is not set, or it is the source file.</exception>
    internal static void Write(string path, string text, bool overwrite, string? source = null)
    {
        if (source is not null && Path.GetFullPath(source) == Path.GetFullPath(path))
        {
            throw new IOException("Write a new file; do not overwrite the source.");
        }
        if (File.Exists(path) && !overwrite) throw new IOException($"{path} already exists. Pass --overwrite to replace it.");
        string? folder = Path.GetDirectoryName(Path.GetFullPath(path));
        if (folder is not null) Directory.CreateDirectory(folder);
        File.WriteAllBytes(path, new UTF8Encoding(false).GetBytes(text));
    }

    /// <summary>Parses a voice option: <c>vocal</c> or <c>ins</c>, any case.</summary>
    internal static bool TryVoice(string? value, out ScoreVoiceName voice)
        => Enum.TryParse(value, ignoreCase: true, out voice) && Enum.IsDefined(voice);

    internal static void PrintJson<T>(T value, JsonTypeInfo<T> info) => Console.WriteLine(JsonSerializer.Serialize(value, info));

    internal static void PrintProblems(string file, IEnumerable<ScoreProblem> problems, string kind, string color)
    {
        foreach (ScoreProblem problem in problems)
        {
            AnsiConsole.MarkupLine($"[{color}]{kind}[/] {Markup.Escape(file)}:{problem.Line}:{problem.Column}: {Markup.Escape(problem.Message)}");
        }
    }

    /// <summary>Prints a refusal and returns the failing exit code.</summary>
    internal static int Refuse(Exception ex)
    {
        AnsiConsole.MarkupLine($"[red]Error:[/] {Markup.Escape(ex.Message)}");
        return 1;
    }

    internal static bool IsRefusal(Exception ex)
        => ex is AbcScoreException or ArgumentException or IOException or DecoderFallbackException or UnauthorizedAccessException;
}
