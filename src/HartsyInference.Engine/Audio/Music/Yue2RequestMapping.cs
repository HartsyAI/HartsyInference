using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Maps the engine's generic music request onto YuE2's own knobs, for the recipe's early check and the loader alike.</summary>
/// <remarks>Following the house convention, <see cref="MusicRequest.Genre"/> carries style tags and
/// <see cref="MusicRequest.Prompt"/> carries lyrics. The two autoregressive passes sample very differently, so
/// the shared <c>Temperature</c>/<c>TopK</c>/<c>TopP</c>/<c>RepetitionPenalty</c> knobs are applied to the
/// semantic pass only; the near-greedy score planner keeps its release preset unless the YuE2-specific
/// <c>Yue2Abc*</c> fields override it.</remarks>
internal static class Yue2RequestMapping
{
    /// <summary>Builds the YuE2 request; durations and step counts must already be filled from the recipe.</summary>
    internal static Yue2Request Build(MusicRequest request)
    {
        Yue2Sampling semantic = Yue2Sampling.Semantic;
        if (request.Temperature is { } temperature) semantic = semantic with { Temperature = (float)temperature };
        if (request.TopK is { } topK and not 0) semantic = semantic with { TopK = topK };
        if (request.TopP is { } topP) semantic = semantic with { TopP = (float)topP };
        if (request.RepetitionPenalty is { } penalty) semantic = semantic with { RepetitionPenalty = (float)penalty };
        if (request.Yue2PenaltyWindow is { } window) semantic = semantic with { PenaltyWindow = window };
        if (request.Yue2MinTokens is { } minTokens) semantic = semantic with { MinTokens = minTokens };

        Yue2Sampling abc = Yue2Sampling.Abc;
        if (request.Yue2AbcTemperature is { } abcTemperature) abc = abc with { Temperature = (float)abcTemperature };
        if (request.Yue2AbcTopP is { } abcTopP) abc = abc with { TopP = (float)abcTopP };
        if (request.Yue2AbcTopK is { } abcTopK and not 0) abc = abc with { TopK = abcTopK };
        if (request.Yue2AbcRepetitionPenalty is { } abcPenalty) abc = abc with { RepetitionPenalty = (float)abcPenalty };
        if (request.Yue2AbcMaxTokens is { } abcMaxTokens and not 0) abc = abc with { MaxTokens = abcMaxTokens };
        if (request.Yue2AbcPenaltyWindow is { } abcWindow) abc = abc with { PenaltyWindow = abcWindow };

        return new Yue2Request
        {
            Style = request.Genre ?? string.Empty,
            Lyrics = request.Prompt,
            Cot = ParseCot(request.Yue2Cot ?? string.Empty),
            Abc = request.Yue2Abc ?? string.Empty,
            Seed = request.Seed ?? 0,
            MaxDurationSeconds = request.Duration.Filled(),
            AbcSampling = abc,
            SemanticSampling = semantic,
            CfgScale = request.CfgScale is { } cfg ? (float)cfg : null,
            OdeSteps = request.InferSteps.Filled(),
        };
    }

    /// <summary>Builds the request and checks both samplings, so a value the model cannot run fails before any load.</summary>
    internal static void Validate(MusicRequest request)
    {
        Yue2Request yue2 = Build(request);
        yue2.SemanticSampling.Validate(SemanticField);
        yue2.AbcSampling.Validate(AbcField);
    }

    /// <summary>The request field the semantic pass's setting comes from, so an error names what the caller set.</summary>
    private static string SemanticField(string setting) => setting switch
    {
        nameof(Yue2Sampling.PenaltyWindow) => nameof(MusicRequest.Yue2PenaltyWindow),
        nameof(Yue2Sampling.MinTokens) => nameof(MusicRequest.Yue2MinTokens),
        _ => setting,
    };

    /// <summary>The request field the score pass's setting comes from.</summary>
    private static string AbcField(string setting) => setting switch
    {
        nameof(Yue2Sampling.Temperature) => nameof(MusicRequest.Yue2AbcTemperature),
        nameof(Yue2Sampling.TopP) => nameof(MusicRequest.Yue2AbcTopP),
        nameof(Yue2Sampling.TopK) => nameof(MusicRequest.Yue2AbcTopK),
        nameof(Yue2Sampling.RepetitionPenalty) => nameof(MusicRequest.Yue2AbcRepetitionPenalty),
        nameof(Yue2Sampling.PenaltyWindow) => nameof(MusicRequest.Yue2AbcPenaltyWindow),
        nameof(Yue2Sampling.MaxTokens) => nameof(MusicRequest.Yue2AbcMaxTokens),
        _ => setting,
    };

    /// <summary>The planning mode named by <paramref name="value"/>; blank is <c>full</c>.</summary>
    internal static Yue2Cot ParseCot(string value) => value.Trim().ToLowerInvariant() switch
    {
        "" or "full" => Yue2Cot.Full,
        "melody" => Yue2Cot.Melody,
        "off" or "none" => Yue2Cot.Off,
        _ => throw new ArgumentException($"YuE2's planning mode must be 'full', 'melody' or 'off'; got '{value}'.", nameof(MusicRequest.Yue2Cot)),
    };
}
