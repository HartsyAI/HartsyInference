using HartsyInference.Audio.Notation;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>What the score steps of <see cref="MusicService"/> do for one request, decided from the request and the family's declaration before anything loads.</summary>
/// <param name="Transcribe">The cover recording is transcribed into the score the family renders.</param>
/// <param name="KeepHarmony">The transcription keeps its chords (full planning); otherwise it is the melody alone.</param>
/// <param name="Instrumental">The vocal melody of the score moves to the instrumental voice and only section tags are sent as lyrics.</param>
/// <param name="PlansFirst">There is no score yet, so the family's own runner writes one before the conversion.</param>
internal readonly record struct ScoreSteps(bool Transcribe, bool KeepHarmony, bool Instrumental, bool PlansFirst)
{
    /// <summary>The request needs none of the steps: it runs as it always has.</summary>
    internal static ScoreSteps None => default;

    /// <summary>At least one step runs.</summary>
    internal bool Any => Transcribe || Instrumental;
}

/// <summary>The steps that put a score in front of a family that renders from one: a cover from a recording, and an instrumental. They are about scores, not
/// about any family: a family declares <see cref="MusicInputs.ScoreCover"/> and <see cref="MusicInputs.ScoreInstrumental"/> and the service does the rest.</summary>
internal static class MusicScoreSteps
{
    /// <summary>The transcription model that writes a score from a recording; the one catalog model that does.</summary>
    internal const string TranscriberId = "sheetsage2";

    /// <summary>The transcriber as a model spec.</summary>
    internal static ModelSpec TranscriberSpec => new() { Requested = TranscriberId, Modality = Modality.Transcribe };

    /// <summary>Where a score came from, which decides who is told when it cannot be used.</summary>
    internal enum ScoreOrigin
    {
        /// <summary>The caller wrote it.</summary>
        Given,

        /// <summary>The transcriber wrote it from the cover recording.</summary>
        Transcription,

        /// <summary>The family's own runner planned it.</summary>
        Planned,
    }

    // The score and its planning mode ride in two fields of the shared request (written for YuE2 first, read by ACE Music too). They are read and
    // written here and nowhere else in the steps.
    private static string GivenScore(MusicRequest request) => request.Yue2Abc ?? string.Empty;

    private static string Mode(MusicRequest request) => (request.Yue2Cot ?? string.Empty).Trim().ToLowerInvariant();

    /// <summary>The request with <paramref name="abc"/> as its score and <paramref name="mode"/> as its planning mode.</summary>
    internal static MusicRequest WithScore(MusicRequest request, string abc, string mode) => request with { Yue2Abc = abc, Yue2Cot = mode };

    /// <summary>The score the request carries; empty when it has none.</summary>
    internal static string ScoreOf(MusicRequest request) => GivenScore(request);

    /// <summary>The request for the stage table of a run whose score is not written yet: the same request with a score in it, because a family's stages depend only on
    /// whether one is there.</summary>
    internal static MusicRequest WithPlaceholderScore(MusicRequest request) => WithScore(request, "X:1", Mode(request) is { Length: > 0 } mode ? mode : "full");

    /// <summary>Decides the steps and refuses a request they cannot serve, by name and with what to change. Reads only the request and the family's declaration.</summary>
    /// <exception cref="ArgumentException">The request contradicts itself.</exception>
    internal static ScoreSteps Decide(MusicConstraints constraints, MusicRequest request)
    {
        if (constraints.Inputs is not MusicInputs read)
        {
            return ScoreSteps.None;
        }
        bool transcribe = (read & MusicInputs.ScoreCover) != 0 && request.Cover is { Data.Length: > 0 };
        bool instrumental = (read & MusicInputs.ScoreInstrumental) != 0 && request.Instrumental;
        string mode = Mode(request);
        if (transcribe)
        {
            RequireCoverFits(request, mode);
        }
        if (instrumental && mode is "off" or "none")
        {
            throw new ArgumentException(
                "An instrumental song is rendered from its score, so the planning mode cannot be 'off'. Leave the planning mode (Yue2Cot, --cot) unset, or drop Instrumental.", nameof(request));
        }
        bool plansFirst = instrumental && !transcribe && string.IsNullOrWhiteSpace(GivenScore(request));
        return new ScoreSteps(transcribe, transcribe && request.KeepHarmony, instrumental, plansFirst);
    }

    private static void RequireCoverFits(MusicRequest request, string mode)
    {
        if (!string.IsNullOrWhiteSpace(GivenScore(request)))
        {
            throw new ArgumentException(
                "A cover renders the score transcribed from its recording, so the request cannot also bring an ABC score (Yue2Abc, --abc). "
                + "Remove the score to cover the recording, or remove the cover to render the score as written.", nameof(request));
        }
        string wanted = request.KeepHarmony ? "full" : "melody";
        if (mode.Length == 0 || mode == wanted)
        {
            return;
        }
        string reason = mode is "off" or "none"
            ? "A cover is rendered from its transcribed score, so the planning mode cannot be 'off'."
            : $"A cover {(request.KeepHarmony ? "with" : "without")} KeepHarmony renders the {(request.KeepHarmony ? "full" : "melody-only")} transcription, "
                + $"which needs planning mode '{wanted}', not '{request.Yue2Cot?.Trim()}'.";
        throw new ArgumentException(
            $"{reason} Leave the planning mode (Yue2Cot, --cot) unset, or {(request.KeepHarmony ? "remove KeepHarmony to cover the melody alone" : "set KeepHarmony to keep the recording's chords")}.", nameof(request));
    }

    /// <summary>The request the family is asked to plan a score from: the caller's section tags (or the usual four) as lyrics, the caller's style, the caller's planning mode
    /// or <c>full</c>, and no score.</summary>
    internal static MusicRequest ForPlanning(MusicRequest request) => WithScore(request with
    {
        Prompt = AbcInstrumentalPrompt.PlanningLyrics(request.Prompt),
        Genre = AbcInstrumentalPrompt.PlanningStyle(request.Genre),
    }, string.Empty, Mode(request) is { Length: > 0 } mode ? mode : "full");

    /// <summary>Refuses a planned score that is empty or was cut at its token limit, as the reference does.</summary>
    internal static void RequireCompletePlan(ScorePlanResult plan)
    {
        if (string.IsNullOrWhiteSpace(plan.Abc))
        {
            throw new HartsyInferenceException("The model planned no score for the instrumental song. Try another seed.");
        }
        if (plan.Truncated)
        {
            throw new HartsyInferenceException(
                "The model's planned score was cut off at its token limit, so it is not a whole song. Raise the score token limit (Yue2AbcMaxTokens, --abc-max-tokens) or try another seed.");
        }
    }

    /// <summary>Reads the transcription of a cover: refuses one the parser cannot read or that holds no note, and returns the problems and warnings the parser found.</summary>
    /// <exception cref="HartsyInferenceException">The parser refuses the score.</exception>
    /// <exception cref="ArgumentException">The recording gave no note.</exception>
    internal static IReadOnlyList<string> RequireUsableTranscription(string abc)
    {
        ScoreValidation parsed = AbcScoreParser.Validate(abc);
        if (!parsed.IsValid || parsed.Score is null)
        {
            ScoreProblem first = parsed.Errors[0];
            throw new HartsyInferenceException(
                $"The transcription of the cover recording is not a score the parser accepts (line {first.Line}, column {first.Column}: {first.Message}).");
        }
        if (parsed.Score.Vocal.Notes.Count + parsed.Score.Ins.Notes.Count == 0)
        {
            throw new ArgumentException(
                "The transcription of the cover recording has no notes, so there is no melody to cover. Use a recording with a melody in it.", nameof(MusicRequest.Cover));
        }
        return ScoreService.Describe(parsed);
    }

    /// <summary>The instrumental version of the request's score: its vocal melody moves to the instrumental voice, its lyrics become the section tags of the result, its style
    /// asks for no voice, and its planning mode follows the chords the result keeps.</summary>
    /// <param name="keepChords">Keeps the chord symbols; the reference drops them only for a cover that does not keep the recording's harmony.</param>
    /// <param name="callerMode">The planning mode the caller wrote, which must be the one the result needs; null when the caller's mode was already checked against something else.</param>
    internal static MusicRequest Instrumentalize(MusicRequest request, ScoreOrigin origin, bool keepChords, string? callerMode)
    {
        string name = origin switch
        {
            ScoreOrigin.Transcription => "transcription of the cover recording",
            ScoreOrigin.Planned => "score the model planned",
            _ => "score",
        };
        InstrumentalResult converted;
        try
        {
            converted = AbcInstrumentalizer.Convert(GivenScore(request), OverlapPolicy.Vocal, keepChords);
        }
        catch (Exception ex) when (ex is AbcScoreException or InvalidOperationException)
        {
            throw Refusal($"The {name} cannot be made instrumental: {ex.Message}", origin, ex);
        }
        if (AbcInstrumentalPrompt.SectionProblem(converted.Text) is { } problem)
        {
            throw Refusal($"The {name} cannot be rendered as an instrumental song: {problem} Use the usual section labels, each different from the one before.", origin, null);
        }
        bool chords = AbcScoreParser.Parse(converted.Text).Vocal.Chords.Count > 0;
        string cot = chords ? "full" : "melody";
        if (callerMode is { } given && given.Trim().ToLowerInvariant() is { Length: > 0 } wanted && wanted != cot)
        {
            throw new ArgumentException(
                $"The instrumental score {(chords ? "keeps chords" : "has no chords")}, so it renders with planning mode '{cot}', not '{given.Trim()}'. Leave the planning mode (Yue2Cot, --cot) unset.",
                nameof(request));
        }
        return WithScore(request with
        {
            Prompt = AbcInstrumentalPrompt.LyricTags(converted.Text),
            Genre = AbcInstrumentalPrompt.Style(request.Genre),
        }, converted.Text, cot);
    }

    /// <summary>The planning mode the caller wrote, as written; null when it wrote none.</summary>
    internal static string? CallerMode(MusicRequest request) => request.Yue2Cot;

    /// <summary>The instrumental version of a score the family planned, which must be whole.</summary>
    /// <exception cref="HartsyInferenceException">The plan is empty, was cut at its token limit, or cannot be made instrumental.</exception>
    internal static MusicRequest FromPlan(MusicRequest request, ScorePlanResult plan)
    {
        RequireCompletePlan(plan);
        return Instrumentalize(WithScore(request, plan.Abc, "full"), ScoreOrigin.Planned, keepChords: true, callerMode: null);
    }

    /// <summary>The caller's fault when it wrote the score, otherwise the model's output being unusable; both say what is wrong.</summary>
    private static Exception Refusal(string message, ScoreOrigin origin, Exception? inner)
        => origin == ScoreOrigin.Given ? new ArgumentException(message, nameof(MusicRequest.Yue2Abc), inner) : new HartsyInferenceException(message);
}
