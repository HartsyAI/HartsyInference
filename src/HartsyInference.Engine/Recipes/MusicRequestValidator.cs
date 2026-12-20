using System.Globalization;
using HartsyInference.Audio.Dsp.Cleanup;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes;

/// <summary>The checks every music request passes before any model loads: inputs the family does not read, and a duration past its limit.
/// One table names every input and the group that reads it, so a new family declares <see cref="MusicInputs"/> and adds no code here.</summary>
internal static class MusicRequestValidator
{
    /// <summary>One input and what reads it. <paramref name="Input"/> may hold several groups: the input is read when the family declares any of them.
    /// <paramref name="Unread"/> is set for an input the family reads only together with another one (KeepHarmony needs a Cover): when it holds, the input is
    /// reported as ignored although the family declares its group.</summary>
    private readonly record struct Rule(MusicInputs Input, string Name, Func<MusicRequest, bool> IsSet, bool Refuse = false,
        Func<MusicRequest, bool>? Unread = null);

    private static readonly Rule[] Rules =
    [
        new(MusicInputs.Genre, nameof(MusicRequest.Genre), r => Text(r.Genre)),
        new(MusicInputs.NegativePrompt, nameof(MusicRequest.NegativePrompt), r => Text(r.NegativePrompt)),
        new(MusicInputs.Steps, nameof(MusicRequest.InferSteps), r => r.InferSteps is not null),
        new(MusicInputs.Guidance, nameof(MusicRequest.CfgScale), r => r.CfgScale is not null),
        new(MusicInputs.Shift, nameof(MusicRequest.Shift), r => r.Shift is not null),
        new(MusicInputs.Solver, nameof(MusicRequest.InferMethod), r => Text(r.InferMethod)),
        new(MusicInputs.GuidanceType, nameof(MusicRequest.GuidanceType), r => Text(r.GuidanceType)),
        new(MusicInputs.Erg, nameof(MusicRequest.UseErgTag), r => r.UseErgTag is not null),
        new(MusicInputs.Erg, nameof(MusicRequest.UseErgLyric), r => r.UseErgLyric is not null),
        new(MusicInputs.Erg, nameof(MusicRequest.UseErgDiffusion), r => r.UseErgDiffusion is not null),
        new(MusicInputs.CfgInterval, nameof(MusicRequest.CfgIntervalStart), r => r.CfgIntervalStart is not null and not 0),
        new(MusicInputs.CfgInterval, nameof(MusicRequest.CfgIntervalEnd), r => r.CfgIntervalEnd is not null and not 1),
        new(MusicInputs.Temperature, nameof(MusicRequest.Temperature), r => r.Temperature is not null),
        new(MusicInputs.TopK, nameof(MusicRequest.TopK), r => r.TopK is not null),
        new(MusicInputs.TopP, nameof(MusicRequest.TopP), r => r.TopP is not null),
        new(MusicInputs.RepetitionPenalty, nameof(MusicRequest.RepetitionPenalty), r => r.RepetitionPenalty is not null),
        new(MusicInputs.Metas, nameof(MusicRequest.Bpm), r => r.Bpm is not null),
        new(MusicInputs.Metas, nameof(MusicRequest.KeyScale), r => Text(r.KeyScale)),
        new(MusicInputs.Metas, nameof(MusicRequest.TimeSignature), r => Text(r.TimeSignature)),
        new(MusicInputs.VocalLanguage, nameof(MusicRequest.VocalLanguage), r => Text(r.VocalLanguage)),
        // The planner's own settings follow LmModel and are read only with it, so they are not listed apart.
        new(MusicInputs.LmPlanner, nameof(MusicRequest.LmModel), r => PlannerSelected(r.LmModel)),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2Cot), r => Text(r.Yue2Cot)),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2Abc), r => Text(r.Yue2Abc)),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcTemperature), r => r.Yue2AbcTemperature is not null),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcTopP), r => r.Yue2AbcTopP is not null),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcTopK), r => r.Yue2AbcTopK is not null),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcRepetitionPenalty), r => r.Yue2AbcRepetitionPenalty is not null),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcMaxTokens), r => r.Yue2AbcMaxTokens is not null),
        new(MusicInputs.ScorePlanning, nameof(MusicRequest.Yue2AbcPenaltyWindow), r => r.Yue2AbcPenaltyWindow is not null),
        new(MusicInputs.SamplerWindows, nameof(MusicRequest.Yue2PenaltyWindow), r => r.Yue2PenaltyWindow is not null),
        new(MusicInputs.SamplerWindows, nameof(MusicRequest.Yue2MinTokens), r => r.Yue2MinTokens is not null),
        new(MusicInputs.Video, nameof(MusicRequest.MaskAwayClip), r => r.MaskAwayClip),
        new(MusicInputs.Continuation, nameof(MusicRequest.Continuation), r => Present(r.Continuation), Refuse: true),
        new(MusicInputs.Repaint, nameof(MusicRequest.Repaint), r => Present(r.Repaint), Refuse: true),
        new(MusicInputs.Cover | MusicInputs.ScoreCover, nameof(MusicRequest.Cover), r => Present(r.Cover), Refuse: true),
        // Only with a cover: a client may send the strength with every request (AudioLab does), and then it says nothing about the cover.
        new(MusicInputs.Cover, nameof(MusicRequest.CoverStrength), r => r.CoverStrength is not null && Present(r.Cover)),
        new(MusicInputs.ScoreCover, nameof(MusicRequest.KeepHarmony), r => r.KeepHarmony, Unread: r => !Present(r.Cover)),
        new(MusicInputs.Instrumental | MusicInputs.ScoreInstrumental, nameof(MusicRequest.Instrumental), r => r.Instrumental, Refuse: true),
        new(MusicInputs.ReferenceAudio, nameof(MusicRequest.ReferenceAudio), r => Present(r.ReferenceAudio), Refuse: true),
        new(MusicInputs.ReferenceVocal, nameof(MusicRequest.ReferenceVocal), r => Present(r.ReferenceVocal), Refuse: true),
        new(MusicInputs.ReferenceInstrumental, nameof(MusicRequest.ReferenceInstrumental), r => Present(r.ReferenceInstrumental), Refuse: true),
        new(MusicInputs.Video, nameof(MusicRequest.Video), r => r.Video is { Data.Length: > 0 }, Refuse: true),
        new(MusicInputs.WholeSong, nameof(MusicRequest.WholeSong), r => r.WholeSong),
        new(MusicInputs.Cleanup, nameof(MusicRequest.Cleanup), r => AudioCleanupSettings.Parse(r.Cleanup) != AudioCleanupLevel.Off, Refuse: true),
        new(MusicInputs.Loras, nameof(MusicRequest.Loras), r => r.Loras is { Entries.Count: > 0 }, Refuse: true),
    ];

    /// <summary>An input a family reads only when its constraints declare the ability behind it (stages, decoders), which says nothing about the <see cref="MusicInputs"/> groups.</summary>
    private readonly record struct AbilityRule(string Name, Func<MusicRequest, bool> IsSet, Func<MusicConstraints, bool> Declared);

    private static readonly AbilityRule[] AbilityRules =
    [
        new(nameof(MusicRequest.SaveStages), r => r.SaveStages, c => c.Stages is { Count: > 0 }),
        new(nameof(MusicRequest.ResumeFrom), r => r.ResumeFrom is not null, c => c.Stages is { Count: > 0 }),
        new(nameof(MusicRequest.ResumeStage), r => Text(r.ResumeStage), c => c.Stages is { Count: > 0 }),
        new(nameof(MusicRequest.Decoder), r => Text(r.Decoder), c => c.Decoders is { Count: > 0 }),
    ];

    /// <summary>The request properties the table checks, for a test that every new property is either listed or deliberately exempt.</summary>
    internal static IReadOnlyList<string> RuleNames => [.. Rules.Select(rule => rule.Name).Concat(AbilityRules.Select(rule => rule.Name)).Distinct(StringComparer.Ordinal)];

    /// <summary>Refuses an input the family never reads and a silent result would hide (a source clip, a video, a LoRA), and
    /// returns the names of the other unread inputs the caller set. A recipe that declares no <see cref="MusicInputs"/> passes everything.</summary>
    /// <exception cref="NotSupportedException">The request sets an input the family cannot honour.</exception>
    /// <exception cref="ArgumentException">The cleanup is a word that names no level.</exception>
    internal static IReadOnlyList<string> CheckInputs(string modelId, MusicConstraints constraints, MusicRequest request)
    {
        RefuseUndeclaredAbilities(modelId, constraints, request);
        if (constraints.Inputs is not MusicInputs read)
        {
            return [];
        }
        List<string> refused = [];
        List<string> ignored = [];
        foreach (Rule rule in Rules)
        {
            bool reads = (read & rule.Input) != 0 && rule.Unread?.Invoke(request) != true;
            if (reads || !rule.IsSet(request))
            {
                continue;
            }
            (rule.Refuse || (constraints.Refused & rule.Input) != 0 ? refused : ignored).Add(rule.Name);
        }
        if (refused.Count > 0)
        {
            throw new NotSupportedException(
                $"The '{modelId}' music family does not read {string.Join(", ", refused)}. Drop {(refused.Count == 1 ? "it" : "them")}"
                + $"{FamiliesHint(modelId, Rules.Where(r => refused.Contains(r.Name)).Select(r => r.Input))}.");
        }
        return ignored;
    }

    /// <summary>Refuses, by name, an input that needs an ability the family does not declare: saving or resuming stages, or choosing a decoder.</summary>
    /// <exception cref="NotSupportedException">The request sets such an input.</exception>
    private static void RefuseUndeclaredAbilities(string modelId, MusicConstraints constraints, MusicRequest request)
    {
        List<AbilityRule> refused = [.. AbilityRules.Where(rule => rule.IsSet(request) && !rule.Declared(constraints))];
        if (refused.Count == 0)
        {
            return;
        }
        List<string> families = [];
        foreach (string name in MusicRecipeRegistry.RegisteredNames)
        {
            if (MusicRecipeRegistry.Resolve(name) is { } recipe && !recipe.Matches(modelId) && refused.All(rule => rule.Declared(recipe.Constraints)))
            {
                families.Add(recipe.Name);
            }
        }
        throw new NotSupportedException(
            $"The '{modelId}' music family does not read {string.Join(", ", refused.Select(rule => rule.Name))}. Drop {(refused.Count == 1 ? "it" : "them")}"
            + (families.Count == 0 ? "." : $", or select {string.Join(" / ", families.Distinct(StringComparer.OrdinalIgnoreCase))}."));
    }

    /// <summary>Refuses a score or budget request on a family that plans no score, or plans one only on the way to audio.</summary>
    /// <exception cref="NotSupportedException">The family declares inputs without <see cref="MusicInputs.ScoreAlone"/>.</exception>
    internal static void RequireScorePlanning(string modelId, MusicConstraints constraints, string what)
    {
        if (constraints.Inputs is MusicInputs read && !read.HasFlag(MusicInputs.ScoreAlone))
        {
            throw new NotSupportedException(read.HasFlag(MusicInputs.ScorePlanning)
                ? $"The '{modelId}' music family writes its score only on the way to audio, so it cannot {what} alone. Ask for the song; the score comes with it."
                : $"The '{modelId}' music family plans no score, so it cannot {what}.");
        }
    }

    /// <summary>Refuses a duration past the family's limit, naming the model, the limit and the request.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The duration is above <see cref="MusicConstraints.MaxDurationSeconds"/>.</exception>
    internal static void CheckDuration(string modelId, MusicConstraints constraints, MusicRequest request)
    {
        // An input the family says sets the length itself (a clip it follows) leaves Duration unread.
        if (Rules.Any(rule => (constraints.LengthFromSource & rule.Input) != 0 && rule.IsSet(request)))
        {
            return;
        }
        if (request.Duration is double seconds && constraints.MaxDurationSeconds is double max && seconds > max)
        {
            throw new ArgumentOutOfRangeException(nameof(MusicRequest.Duration), seconds,
                $"The '{modelId}' music family renders at most {Shown(max)} s; "
                + $"{seconds.ToString("0.###", CultureInfo.InvariantCulture)} s was requested. Lower the duration.");
        }
    }

    /// <summary>The limit as the message prints it: rounded DOWN at the shown precision, so the printed number is itself accepted.</summary>
    internal static string Shown(double limit) =>
        (Math.Floor((decimal)limit * 1000m) / 1000m).ToString("0.###", CultureInfo.InvariantCulture);

    private static string FamiliesHint(string modelId, IEnumerable<MusicInputs> inputs)
    {
        MusicInputs wanted = inputs.Aggregate(MusicInputs.None, (all, input) => all | input);
        List<string> families = [];
        foreach (string name in MusicRecipeRegistry.RegisteredNames)
        {
            if (MusicRecipeRegistry.Resolve(name) is { Constraints.Inputs: MusicInputs read } recipe
                && !recipe.Matches(modelId) && (read & wanted) != 0)
            {
                families.Add(recipe.Name);
            }
        }
        return families.Count == 0 ? string.Empty : $", or select {string.Join(" / ", families.Distinct(StringComparer.OrdinalIgnoreCase))}";
    }

    private static bool Text(string? value) => !string.IsNullOrWhiteSpace(value);

    private static bool Present(AudioClip? clip) => clip is { Data.Length: > 0 };

    /// <summary>Whether <paramref name="model"/> names a planner: blank, "none" and "disabled" all mean none.</summary>
    internal static bool PlannerSelected(string? model)
        => model is not null && Text(model)
            && !string.Equals(model.Trim(), "none", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(model.Trim(), "disabled", StringComparison.OrdinalIgnoreCase);
}
