using System.Globalization;
using System.Text;
using HartsyInference.Audio.Io;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Cli.Dispatch;

/// <summary>Turns a music result into the CLI's artifact: the WAV, its ABC score as a companion file when the model wrote one, and a short footer.</summary>
internal static class MusicArtifact
{
    /// <summary>The WAV sample formats <c>--wav-format</c> accepts, by name.</summary>
    internal static readonly string[] WavFormatNames = ["pcm16", "pcm24", "float32"];

    /// <summary>Reads a <c>--wav-format</c> value; blank is the default (null). An unknown value is an error that names the choices.</summary>
    internal static bool TryParseWavFormat(string? value, out WavSampleFormat? format, out string? error)
    {
        format = null;
        error = null;
        if (string.IsNullOrWhiteSpace(value))
        {
            return true;
        }
        int index = Array.FindIndex(WavFormatNames, name => name.Equals(value.Trim(), StringComparison.OrdinalIgnoreCase));
        if (index < 0)
        {
            error = $"Unknown --wav-format '{value}'. Choose one of: {string.Join(", ", WavFormatNames)}.";
            return false;
        }
        format = (WavSampleFormat)index;
        return true;
    }

    /// <summary>Builds the artifact for a finished run that took <paramref name="elapsed"/>, model load included.</summary>
    internal static GeneratedArtifact Build(AudioResult result, TimeSpan elapsed)
    {
        Dictionary<string, string> notes = new(result.Meta, StringComparer.OrdinalIgnoreCase);
        string sampleFormat = notes.GetValueOrDefault("wavFormat", "pcm16");
        List<(string Suffix, byte[] Bytes)> companions = [];
        if (notes.GetValueOrDefault("abc") is { Length: > 0 } score)
        {
            companions.Add(("abc", new UTF8Encoding(false).GetBytes(score)));
        }
        if (result.StageBundle is { } bundle)
        {
            companions.Add(("stages.safetensors", bundle));
        }
        GeneratedArtifact artifact = new()
        {
            Kind = ArtifactKind.Audio,
            FileBytes = result.Data,
            Extension = result.Format,
            Text = $"{result.DurationSeconds:F1}s of music ({result.SampleRate} Hz)",
            Companions = companions,
        };
        artifact.Meta["length"] = $"{result.DurationSeconds.ToString("F1", CultureInfo.InvariantCulture)}s";
        artifact.Meta["sample rate"] = $"{result.SampleRate} Hz";
        artifact.Meta["channels"] = notes.GetValueOrDefault("channels", "?");
        artifact.Meta["format"] = $"{result.Format} {sampleFormat}";
        artifact.Meta["took"] = $"{elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture)}s";
        if (result.DurationSeconds > 0)
        {
            artifact.Meta["real-time factor"] = $"{(elapsed.TotalSeconds / result.DurationSeconds).ToString("F2", CultureInfo.InvariantCulture)}x";
        }
        if (notes.GetValueOrDefault("seed") is { Length: > 0 } seed)
        {
            artifact.Meta["seed"] = seed;
        }
        if (notes.GetValueOrDefault("attribution") is { Length: > 0 } credit)
        {
            artifact.Meta["music by"] = credit;
        }
        if (notes.GetValueOrDefault("truncated") == "true")
        {
            artifact.Meta["truncated"] = "the song reached its token budget before it ended";
        }
        if (notes.GetValueOrDefault("abcTruncated") == "true")
        {
            artifact.Meta["score truncated"] = "the score reached its token budget before it ended";
        }
        if (notes.GetValueOrDefault("transcriptionWindows") is { Length: > 0 } windows)
        {
            artifact.Meta["transcribed windows"] = windows;
        }
        if (notes.GetValueOrDefault("transcriptionTruncated") == "true")
        {
            artifact.Meta["transcription truncated"] = notes.GetValueOrDefault("transcriptionWarning", "the transcription was cut at the token limit");
        }
        if (notes.GetValueOrDefault("instrumentalLyricsDropped") == "true")
        {
            artifact.Meta["lyrics dropped"] = "the sung words of an instrumental song were not sent";
        }
        if (notes.GetValueOrDefault("resumedFrom") is { Length: > 0 } resumed)
        {
            artifact.Meta["resumed from"] = resumed;
        }
        if (notes.GetValueOrDefault("resumeChanges") is { Length: > 0 } changes)
        {
            artifact.Meta["resume changes"] = changes;
        }
        if (notes.GetValueOrDefault("resumeWarnings") is { Length: > 0 } warnings)
        {
            artifact.Meta["resume warnings"] = warnings;
        }
        if (notes.GetValueOrDefault("ignoredInputs") is { Length: > 0 } ignored)
        {
            artifact.Meta["ignored inputs"] = ignored;
        }
        return artifact;
    }
}
