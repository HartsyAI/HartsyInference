using System.Text.RegularExpressions;
using HartsyInference.Audio.Notation;
using HartsyInference.Core.Logging;

namespace HartsyInference.Audio.Models.Music;

/// <summary>Drives the stages of the ACE Music V1 Flash language model as upstream's <c>lm/stages.py</c> does: the plan, held to the fields
/// the request gives, the score, and then the music tokens, started again when the model gets stuck on one of them.</summary>
/// <remarks>Ported from <c>acemusic/lm/stages.py</c> and the request rules of <c>acemusic/options.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public sealed partial class AceFlashSongWriter
{
    /// <summary>The longest song the model writes, in seconds.</summary>
    public const double MaxSeconds = 600;

    /// <summary>The shortest length the model's own plan is taken at, in seconds; a requested length may be shorter.</summary>
    public const double MinPlannedSeconds = 30;

    /// <summary>Music tokens in a second of audio.</summary>
    public const int TokensPerSecond = 25;

    /// <summary>Tokens the model can read and write in one go.</summary>
    public const int MaxContext = 24_576;

    private const int MaxBpm = 300;

    private const int PlanTokens = 1024, ScoreTokens = 8192, PlanAttempts = 5;
    private const int RepeatLimit = 16, RepeatLimitUnpenalized = 10 * TokensPerSecond, RepeatRecoveries = 3;
    private const long PlanSeedStride = 1_000_003;

    private readonly IAceFlashTokenStream _model;
    private readonly AceFlashVocabulary _vocabulary;

    internal AceFlashSongWriter(IAceFlashTokenStream model, AceFlashVocabulary vocabulary)
    {
        _model = model;
        _vocabulary = vocabulary;
    }

    /// <summary>Writes the plan, the score and the music tokens of one song. <paramref name="progress"/> gets the stage, the tokens written so far
    /// and the most it may write.</summary>
    /// <exception cref="ArgumentException">The request has no description, or a value outside what the model takes.</exception>
    /// <exception cref="InvalidOperationException">The model wrote no usable plan in five attempts, or no music.</exception>
    public AceFlashSong Write(AceFlashSongRequest request, Action<AceFlashStage, int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        Dictionary<string, string> given = Given(request);
        int budget = (int)Math.Floor((request.Duration ?? MaxSeconds) * TokensPerSecond);
        string? lyrics = request.Lyrics?.Trim();
        if (AceFlashPrompt.IsCut(request.Caption, lyrics))
        {
            throw new ArgumentException($"The description and the lyrics must fit {AceFlashPrompt.MaxUserCharacters} characters together, headings included.", nameof(request));
        }
        string chat = AceFlashPrompt.Chat(request.Caption, lyrics, request.WriteScore);
        (AceFlashPlan plan, double duration) = WritePlan(request, chat, given, progress, cancel);
        string opened = $"{chat}{plan.Text}\n{AceFlashScore.Start}\n";
        (string? score, bool truncated) = request.WriteScore ? WriteScore(request, _model.Encode(opened), progress, cancel) : (null, false);
        string prefix = score is null ? $"{AceFlashPrompt.Chat(request.Caption, lyrics, score: false)}{plan.Text}"
            : $"{opened}{score}{AceFlashScore.End}";
        int[] read = _model.Encode($"{prefix}\n\n");
        int room = MaxContext - read.Length, wanted = (int)Math.Min(budget, Math.Ceiling(duration * TokensPerSecond));
        if (room < wanted)
        {
            Logs.Warning($"ACE Music V1 Flash: the {(score is null ? "text" : "score")} before the music leaves room for {Math.Max(0, room) / TokensPerSecond} s "
                + $"of the {duration:0.#} s planned, so the song ends early.");
        }
        int[] codes = WriteMusic(request, read, budget, progress, cancel);
        return new AceFlashSong(plan, duration, score, truncated, codes);
    }

    /// <summary>The score up to its end marker. One that does not end keeps its complete bars; null when it has none.</summary>
    private (string? Score, bool Truncated) WriteScore(AceFlashSongRequest request, int[] prefix, Action<AceFlashStage, int, int>? progress,
        CancellationToken cancel)
    {
        List<int> ids = [];
        Continue(AceFlashStage.Score, prefix, ids, request.ScoreSampling, request.Seed, ScoreTokens, progress, cancel);
        string written = _model.Decode(ids);
        int end = written.IndexOf(AceFlashScore.End, StringComparison.Ordinal);
        if (end >= 0) return (written[..end], false);
        string? bars = AbcNotation.ThroughLastBar(written);
        Logs.Warning($"ACE Music V1 Flash: the score was not closed; "
            + $"{(bars is null ? "it has no complete bar and is left out" : "its complete bars are kept")}.");
        return (bars is null ? null : $"{bars}\n", true);
    }

    private (AceFlashPlan Plan, double Duration) WritePlan(AceFlashSongRequest request, string chat, Dictionary<string, string> given,
        Action<AceFlashStage, int, int>? progress, CancellationToken cancel)
    {
        int[] prompt = _model.Encode(chat);
        FormatException? last = null;
        for (int attempt = 0; attempt < PlanAttempts; attempt++)
        {
            // The tempo is the plan's first field, so it is written before the model starts.
            List<int> ids = given.TryGetValue("bpm", out string? bpm) ? [.. _model.Encode($"<think>\nbpm: {bpm}\n")] : [];
            try
            {
                for (int corrections = 0; ; corrections++)
                {
                    if (corrections > given.Count) throw new FormatException("The model did not keep the requested plan fields.");
                    Continue(AceFlashStage.Plan, prompt, ids, request.PlanSampling, request.Seed + attempt * PlanSeedStride, PlanTokens, progress, cancel);
                    string written = AceFlashPlan.Closed(_model.Decode(ids)) ?? throw new FormatException("The model did not close the plan.");
                    if (AceFlashPlan.PrefixWithGiven(written, given) is { } forced)
                    {
                        ids = [.. _model.Encode(forced)];
                        continue;
                    }
                    AceFlashPlan plan = AceFlashPlan.Parse(written);
                    double planned = plan.Duration;
                    double duration = Math.Min(request.Duration is null ? Math.Max(MinPlannedSeconds, planned) : planned, MaxSeconds);
                    return (duration == planned ? plan : plan.WithDuration(duration), duration);
                }
            }
            catch (FormatException ex)
            {
                last = ex;
                Logs.Debug($"ACE Music V1 Flash: plan attempt {attempt + 1} was not usable: {ex.Message}");
            }
        }
        throw new InvalidOperationException($"The language model wrote no usable plan in {PlanAttempts} attempts; try another seed. {last!.Message}", last);
    }

    private int[] WriteMusic(AceFlashSongRequest request, int[] prefix, int budget, Action<AceFlashStage, int, int>? progress, CancellationToken cancel)
    {
        AceFlashSampling sampling = request.MusicSampling;
        int limit = sampling.Penalizes ? RepeatLimit : RepeatLimitUnpenalized;
        List<int> ids = [];
        for (int recoveries = 0; ; recoveries++)
        {
            int stuck = Continue(AceFlashStage.Music, prefix, ids, sampling, request.Seed + 1L + recoveries, budget, progress, cancel, limit);
            if (stuck == 0) break;
            int token = ids[^1];
            ids.RemoveRange(ids.Count - stuck, stuck);
            string message = $"The language model wrote token {token} {stuck} times in a row after {ids.Count} music tokens";
            if (recoveries == RepeatRecoveries) throw new InvalidOperationException($"{message}, {recoveries + 1} times in this song; try another seed.");
            Logs.Warning($"ACE Music V1 Flash: {message}; it goes on from before them.");
        }
        int[] codes = [.. ids.Where(_vocabulary.IsMusic).Select(id => id - _vocabulary.FirstMusic)];
        return codes.Length > 0 ? codes : throw new InvalidOperationException("The language model wrote no music tokens; try another seed.");
    }

    /// <summary>Samples a stage on from what is written until it ends or reaches its limit. Returns the length of the run of one token that stopped it, or 0.</summary>
    private int Continue(AceFlashStage stage, int[] prefix, List<int> ids, AceFlashSampling sampling, long seed, int limit,
        Action<AceFlashStage, int, int>? progress, CancellationToken cancel, int repeatLimit = int.MaxValue)
    {
        int remaining = Math.Min(limit - ids.Count, MaxContext - prefix.Length - ids.Count);
        if (remaining <= 0) return 0;
        int run = 0;
        progress?.Invoke(stage, ids.Count, limit);
        foreach (int token in _model.Sample(stage, [.. prefix, .. ids], ids, sampling, seed, cancel))
        {
            cancel.ThrowIfCancellationRequested();
            run = run > 0 && ids[^1] == token ? run + 1 : 1;
            ids.Add(token);
            progress?.Invoke(stage, ids.Count, limit);
            if (run >= repeatLimit) return run;
            if (_vocabulary.Ends(stage, token) || --remaining == 0 || (stage == AceFlashStage.Score && EndsScore(ids))) break;
        }
        return 0;
    }

    /// <summary>True when the last token completed the score's end marker, which is ordinary text. A token is at least one character.</summary>
    private bool EndsScore(List<int> ids) =>
        _model.Decode(ids[^Math.Min(ids.Count, AceFlashScore.End.Length)..]).Contains(AceFlashScore.End, StringComparison.Ordinal);

    /// <summary>The plan fields the request fixes, as the plan writes them.</summary>
    private static Dictionary<string, string> Given(AceFlashSongRequest request)
    {
        request.PlanSampling.Validate();
        request.ScoreSampling.Validate();
        request.MusicSampling.Validate();
        Dictionary<string, string> given = [];
        if (request.Bpm is { } bpm)
        {
            if (bpm is < 1 or > MaxBpm) throw new ArgumentOutOfRangeException(nameof(request), bpm, $"The tempo must be in [1, {MaxBpm}] beats per minute.");
            given["bpm"] = bpm.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        AddText("keyscale", request.KeyScale);
        AddText("timesignature", request.TimeSignature);
        if (!string.IsNullOrWhiteSpace(request.Language))
        {
            string code = request.Language.Trim().ToLowerInvariant();
            if (!LanguageCode().IsMatch(code)) throw new ArgumentException($"The language '{request.Language}' is not a code of two or three letters, such as en.", nameof(request));
            given["language"] = AceFlashPlan.FormatLanguage(code);
        }
        if (request.Duration is { } duration)
        {
            if (!double.IsFinite(duration) || duration * TokensPerSecond < 2 || duration > MaxSeconds)
            {
                throw new ArgumentOutOfRangeException(nameof(request), duration, $"The length must be in (0, {MaxSeconds}] seconds.");
            }
            given["duration"] = AceFlashPlan.FormatNumber(duration);
        }
        return given;

        void AddText(string key, string? value)
        {
            if (string.IsNullOrWhiteSpace(value)) return;
            string text = value.Trim();
            if (ModelMarker().IsMatch(text) || !AceFlashPlan.Holds(key, text)) throw new ArgumentException($"The {key} '{text}' is not a value the plan can hold.", nameof(request));
            given[key] = text;
        }
    }

    /// <summary>What would end the line or the plan, or stand for one of the model's own tokens.</summary>
    [GeneratedRegex(@"[\r\n]|</?think>|<\|[^|]*\|>", RegexOptions.CultureInvariant)]
    private static partial Regex ModelMarker();

    [GeneratedRegex(@"\A[a-z]{2,3}\z", RegexOptions.CultureInvariant)]
    private static partial Regex LanguageCode();
}
