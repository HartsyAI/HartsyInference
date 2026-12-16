using System.Globalization;
using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Models.Music;

/// <summary>What ACE Music V1 Flash makes a song from. A field left null is the model's to choose.</summary>
/// <remarks>The rules for the plan's fields follow <c>acemusic/options.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit
/// 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public sealed partial record AceFlashSongRequest
{
    private const int MaxBpm = 300;

    /// <summary>The style, mood, instruments and voice in plain words.</summary>
    public required string Caption { get; init; }

    /// <summary>The words, with section tags such as <c>[Verse]</c>; null, blank or only tags makes an instrumental. Description, words and their headings together must fit
    /// <see cref="AceFlashPrompt.MaxUserCharacters"/> characters.</summary>
    public string? Lyrics { get; init; }

    public int Seed { get; init; }

    /// <summary>The length in seconds, up to <see cref="AceFlashSongWriter.MaxSeconds"/>.</summary>
    public double? Duration { get; init; }

    /// <summary>Quarter notes per minute, 1 to 300.</summary>
    public int? Bpm { get; init; }

    /// <summary>The key as the plan spells it, such as <c>F# minor</c>.</summary>
    public string? KeyScale { get; init; }

    /// <summary>Beats in a bar, such as <c>4</c>.</summary>
    public string? TimeSignature { get; init; }

    /// <summary>The language of the words as a code of two or three letters, such as <c>en</c>.</summary>
    public string? Language { get; init; }

    /// <summary>Lets the model write a score before the music, which then follows it. Off, as both of upstream's clients have it; only the
    /// defaults in their <c>options.py</c> have it on.</summary>
    public bool WriteScore { get; init; }

    public AceFlashSampling PlanSampling { get; init; } = AceFlashSampling.Plan;

    public AceFlashSampling ScoreSampling { get; init; } = AceFlashSampling.Score;

    public AceFlashSampling MusicSampling { get; init; } = AceFlashSampling.Music;

    /// <summary>Solver intervals of the flow stage, two model calls each.</summary>
    public int Steps { get; init; } = AceFlashSolver.DefaultSteps;

    /// <summary>Moves the flow stage's times towards noise when above 1.</summary>
    public float Shift { get; init; } = 1f;

    /// <summary>Renders the song in one piece instead of in windows, so that every moment sees the whole song. Its memory grows with the song.</summary>
    public bool WholeSong { get; init; }

    /// <summary>Refuses what the model cannot take. Needs no model, so a caller can ask before it loads one.</summary>
    /// <exception cref="ArgumentException">A value is missing or outside its range.</exception>
    public void Validate()
    {
        PlanSampling.Validate();
        ScoreSampling.Validate();
        MusicSampling.Validate();
        AceFlashSolver.Check(Steps, Shift);
        PlanFields();
        if (AceFlashPrompt.IsCut(Caption, Lyrics?.Trim()))
        {
            throw new ArgumentException(
                $"The description and the lyrics must fit {AceFlashPrompt.MaxUserCharacters} characters together, headings included.", nameof(Lyrics));
        }
    }

    /// <summary>The plan fields the request fixes, as the plan writes them.</summary>
    internal Dictionary<string, string> PlanFields()
    {
        Dictionary<string, string> given = [];
        if (Bpm is { } bpm)
        {
            if (bpm is < 1 or > MaxBpm) throw new ArgumentOutOfRangeException(nameof(Bpm), bpm, $"The tempo must be in [1, {MaxBpm}] beats per minute.");
            given["bpm"] = bpm.ToString(CultureInfo.InvariantCulture);
        }
        AddText("keyscale", KeyScale);
        AddText("timesignature", TimeSignature);
        if (!string.IsNullOrWhiteSpace(Language))
        {
            string code = Language.Trim().ToLowerInvariant();
            if (!LanguageCode().IsMatch(code))
                throw new ArgumentException($"The language '{Language}' is not a code of two or three letters, such as en.", nameof(Language));
            given["language"] = AceFlashPlan.FormatLanguage(code);
        }
        if (Duration is { } duration)
        {
            if (!double.IsFinite(duration) || duration * AceFlashSongWriter.TokensPerSecond < 2 || duration > AceFlashSongWriter.MaxSeconds)
                throw new ArgumentOutOfRangeException(nameof(Duration), duration, $"The length must be in (0, {AceFlashSongWriter.MaxSeconds}] seconds.");
            given["duration"] = AceFlashPlan.FormatNumber(duration);
        }
        return given;

        void AddText(string key, string? value)
        {
            if (string.IsNullOrWhiteSpace(value)) return;
            string text = value.Trim();
            if (ModelMarker().IsMatch(text) || !AceFlashPlan.Holds(key, text))
                throw new ArgumentException($"The {key} '{text}' is not a value the plan can hold.", key == "keyscale" ? nameof(KeyScale) : nameof(TimeSignature));
            given[key] = text;
        }
    }

    /// <summary>What would end the line or the plan, or stand for one of the model's own tokens.</summary>
    [GeneratedRegex(@"[\r\n]|</?think>|<\|[^|]*\|>", RegexOptions.CultureInvariant)]
    private static partial Regex ModelMarker();

    [GeneratedRegex(@"\A[a-z]{2,3}\z", RegexOptions.CultureInvariant)]
    private static partial Regex LanguageCode();
}
