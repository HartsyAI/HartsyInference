using HartsyInference.Core.Logging;

namespace HartsyInference.Audio.Models.Music;

/// <summary>Drives the stages of the ACE Music V1 Flash language model as upstream's <c>lm/stages.py</c> does: the plan, held to the fields the request gives, and then the music
/// tokens, started again when the model gets stuck on one of them.</summary>
public sealed class AceFlashSongWriter
{
    /// <summary>The longest song the model writes, in seconds.</summary>
    public const double MaxSeconds = 600;

    /// <summary>The shortest length the model's own plan is taken at, in seconds; a requested length may be shorter.</summary>
    public const double MinPlannedSeconds = 30;

    /// <summary>Music tokens in a second of audio.</summary>
    public const int TokensPerSecond = 25;

    /// <summary>Tokens the model can read and write in one go.</summary>
    public const int MaxContext = 24_576;

    private const int PlanTokens = 1024, PlanAttempts = 5, RepeatLimit = 16, RepeatLimitUnpenalized = 10 * TokensPerSecond, RepeatRecoveries = 3;
    private const long PlanSeedStride = 1_000_003;

    private readonly IAceFlashTokenStream _model;
    private readonly AceFlashVocabulary _vocabulary;

    internal AceFlashSongWriter(IAceFlashTokenStream model, AceFlashVocabulary vocabulary)
    {
        _model = model;
        _vocabulary = vocabulary;
    }

    /// <summary>Writes the plan and the music tokens of one song. <paramref name="progress"/> gets the stage, the tokens written so far and the most it may write.</summary>
    /// <exception cref="ArgumentException">The request has no description, or a value outside what the model takes.</exception>
    /// <exception cref="InvalidOperationException">The model wrote no usable plan in five attempts, or no music.</exception>
    public AceFlashSong Write(AceFlashSongRequest request, Action<AceFlashStage, int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        Dictionary<string, string> given = Given(request);
        int budget = (int)Math.Floor((request.Duration ?? MaxSeconds) * TokensPerSecond);
        string chat = AceFlashPrompt.Chat(request.Caption, request.Lyrics);
        if (AceFlashPrompt.IsCut(request.Caption, request.Lyrics))
        {
            Logs.Warning($"ACE Music V1 Flash reads {AceFlashPrompt.MaxUserCharacters} characters of description and lyrics; the rest of the lyrics is left out.");
        }
        (AceFlashPlan plan, double duration) = WritePlan(request, chat, given, progress, cancel);
        int[] codes = WriteMusic(request, _model.Encode($"{chat}{plan.Text}\n\n"), budget, progress, cancel);
        return new AceFlashSong(plan, duration, codes);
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
            if (_vocabulary.Ends(stage, token) || --remaining == 0) break;
        }
        return 0;
    }

    /// <summary>The plan fields the request fixes, as the plan writes them.</summary>
    private static Dictionary<string, string> Given(AceFlashSongRequest request)
    {
        request.PlanSampling.Validate();
        request.MusicSampling.Validate();
        Dictionary<string, string> given = [];
        if (request.Bpm is { } bpm)
        {
            if (bpm is < 1 or > 1000) throw new ArgumentOutOfRangeException(nameof(request), bpm, "The tempo must be in [1, 1000] beats per minute.");
            given["bpm"] = bpm.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        AddText("keyscale", request.KeyScale);
        AddText("timesignature", request.TimeSignature);
        if (!string.IsNullOrWhiteSpace(request.Language)) given["language"] = AceFlashPlan.FormatLanguage(OneLine("language", request.Language));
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
            if (!string.IsNullOrWhiteSpace(value)) given[key] = OneLine(key, value);
        }

        static string OneLine(string key, string value)
        {
            string text = value.Trim();
            return text.AsSpan().ContainsAny("\r\n:#<>") ? throw new ArgumentException($"The {key} '{text}' is not a value the plan can hold.", nameof(request)) : text;
        }
    }
}
