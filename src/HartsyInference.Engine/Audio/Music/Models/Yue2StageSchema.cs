using System.Globalization;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>What YuE2 saves after each stage and how a resume treats a request: the score and its exact token ids, the semantic codec ids, and the acoustic latents. The stage container
/// reads and writes these through the schema; nothing else of the format is YuE2's.</summary>
internal static class Yue2StageSchema
{
    internal const string Family = "yue2";
    internal const string ScoreIds = "score_ids", SemanticIds = "semantic_ids", Latents = "latents";
    private const string AbcTruncated = "abcTruncated", SemanticTruncated = "semanticTruncated", BudgetSeconds = "budgetSeconds";

    /// <summary>The semantic stage runs again from here on; resuming at the score is a whole run.</summary>
    internal const string Semantic = "semantic", Acoustic = "acoustic", Decode = "decode";


    internal static StageSchema Schema { get; } = new()
    {
        Family = Family,
        Outputs =
        [
            new StageOutput(MusicStageNames.Score, Semantic, [new StageArraySpec(ScoreIds, DType.I32, 1)], CarriesScore: true),
            new StageOutput(MusicStageNames.Semantic, Acoustic, [new StageArraySpec(SemanticIds, DType.I32, 1)]),
            new StageOutput(MusicStageNames.Acoustic, Decode, [new StageArraySpec(Latents, DType.F32, 2)]),
        ],
        Fields = Rules(),
        // Latents of the longest song, plus the token ids and the score text, with room.
        MaxBytes = 12L << 20,
        CheckContent = Check,
    };

    /// <summary>The held outputs of a run, as the container stores them. <paramref name="stages"/> holds what the pipeline made; the outputs stop at the last stage it has.</summary>
    internal static StageOutputs ToOutputs(Yue2Stages stages, int latentWidth)
    {
        Dictionary<string, StageArray> arrays = new(StringComparer.Ordinal) { [ScoreIds] = StageArray.OfInts(stages.ScoreIds, stages.ScoreIds.Length) };
        List<string> held = [MusicStageNames.Score];
        Dictionary<string, string> limits = new(StringComparer.Ordinal) { [AbcTruncated] = Flag(stages.ScoreTruncated) };
        if (stages.Codec is { } codec)
        {
            arrays[SemanticIds] = StageArray.OfInts(codec, codec.Length);
            held.Add(MusicStageNames.Semantic);
            limits[SemanticTruncated] = Flag(stages.SemanticTruncated);
            limits[BudgetSeconds] = stages.BudgetSeconds.ToString("R", CultureInfo.InvariantCulture);
        }
        if (stages.Latents is { } latents)
        {
            arrays[Latents] = StageArray.OfFloats(latents, latents.Length / latentWidth, latentWidth);
            held.Add(MusicStageNames.Acoustic);
        }
        return new StageOutputs(held, stages.ScoreText ?? string.Empty, arrays, limits);
    }

    /// <summary>The saved stages of a read bundle, as the pipeline resumes from them.</summary>
    internal static Yue2Stages ToStages(StageOutputs outputs) => new()
    {
        ScoreText = outputs.ScoreText,
        ScoreIds = outputs.Arrays[ScoreIds].Ints(),
        ScoreTruncated = outputs.Limits.GetValueOrDefault(AbcTruncated) == "true",
        Codec = outputs.Arrays.TryGetValue(SemanticIds, out StageArray? codec) ? codec.Ints() : null,
        SemanticTruncated = outputs.Limits.GetValueOrDefault(SemanticTruncated) == "true",
        BudgetSeconds = outputs.Limits.TryGetValue(BudgetSeconds, out string? seconds) ? double.Parse(seconds, CultureInfo.InvariantCulture) : 0,
        Latents = outputs.Arrays.TryGetValue(Latents, out StageArray? latents) ? latents.Floats() : null,
    };

    /// <summary>The stage the pipeline resumes at, from the name the schema's resume stages use.</summary>
    internal static Yue2Stage StageOf(string resumeStage) => resumeStage switch
    {
        Semantic => Yue2Stage.Semantic,
        Acoustic => Yue2Stage.Acoustic,
        Decode => Yue2Stage.Decode,
        _ => throw new ArgumentOutOfRangeException(nameof(resumeStage), resumeStage, "Not a stage YuE2 resumes at."),
    };

    /// <summary>The stages a resume at <paramref name="resumeStage"/> still runs, as the progress table names them.</summary>
    internal static IReadOnlyList<string> RunStages(string resumeStage) => resumeStage switch
    {
        Semantic => [MusicStageNames.Semantic, MusicStageNames.Acoustic, MusicStageNames.Decode],
        Acoustic => [MusicStageNames.Acoustic, MusicStageNames.Decode],
        _ => [MusicStageNames.Decode],
    };

    private static string Flag(bool value) => value ? "true" : "false";

    /// <summary>Which stage reads which setting. A setting that differs from the bundle is read where it is listed, ignored where it is not, and refused where the stage continues from what it wrote.</summary>
    private static List<StageFieldRule> Rules()
    {
        string[] prefix = [Semantic, Acoustic];
        List<StageFieldRule> rules =
        [
            // The lyrics, the style, the planning mode and the score are the prefix both language-model stages continue from: new ones need the semantic stage.
            new(nameof(MusicRequest.Prompt), prefix, [Acoustic]),
            new(nameof(MusicRequest.Genre), prefix, [Acoustic]),
            new(nameof(MusicRequest.Yue2Cot), prefix, prefix),
            new(nameof(MusicRequest.Yue2Abc), prefix, [Acoustic]),
            new(nameof(MusicRequest.Seed), prefix),
            new(nameof(MusicRequest.Duration), [Semantic]),
            // The steps set the acoustic stage's ODE, and a semantic resume runs that stage too.
            new(nameof(MusicRequest.InferSteps), prefix),
            new(nameof(MusicRequest.CfgScale), [Semantic]),
            new(nameof(MusicRequest.Temperature), [Semantic]),
            new(nameof(MusicRequest.TopK), [Semantic]),
            new(nameof(MusicRequest.TopP), [Semantic]),
            new(nameof(MusicRequest.RepetitionPenalty), [Semantic]),
            new(nameof(MusicRequest.Yue2PenaltyWindow), [Semantic]),
            new(nameof(MusicRequest.Yue2MinTokens), [Semantic]),
            new(nameof(MusicRequest.Loras), prefix),
        ];
        // The planner's settings only act when a score is written, which no resume does.
        foreach (string name in new[]
        {
            nameof(MusicRequest.Yue2AbcTemperature), nameof(MusicRequest.Yue2AbcTopP), nameof(MusicRequest.Yue2AbcTopK),
            nameof(MusicRequest.Yue2AbcRepetitionPenalty), nameof(MusicRequest.Yue2AbcMaxTokens), nameof(MusicRequest.Yue2AbcPenaltyWindow),
        })
        {
            rules.Add(new StageFieldRule(name, []));
        }
        return rules;
    }

    /// <summary>The cross-array rules: ids inside their ranges, the latents as wide and as long as the tokens, every value finite, every limit readable.</summary>
    private static string? Check(StageOutputs outputs)
    {
        int[] score = outputs.Arrays[ScoreIds].Ints();
        if (score.Any(id => (uint)id >= Yue2Protocol.Eod)) return $"'{ScoreIds}' holds an id outside the text vocabulary (0 to {Yue2Protocol.Eod - 1}).";
        if (outputs.ScoreText is null) return "it holds the score stage but no score text.";
        if (outputs.Limits.GetValueOrDefault(AbcTruncated) is not ("true" or "false")) return $"its '{AbcTruncated}' limit is missing or not true or false.";
        if (!outputs.Arrays.TryGetValue(SemanticIds, out StageArray? codecArray)) return null;
        int[] codec = codecArray.Ints();
        int most = Yue2Protocol.TokensForSeconds(Yue2Protocol.MaxDurationSeconds);
        if (codec.Length is 0 || codec.Length > most) return $"'{SemanticIds}' holds {codec.Length} tokens; a song has 1 to {most}.";
        if (codec.Any(id => (uint)id >= Yue2Protocol.CodecSize)) return $"'{SemanticIds}' holds an id outside the codec (0 to {Yue2Protocol.CodecSize - 1}).";
        if (outputs.Limits.GetValueOrDefault(SemanticTruncated) is not ("true" or "false")) return $"its '{SemanticTruncated}' limit is missing or not true or false.";
        if (!double.TryParse(outputs.Limits.GetValueOrDefault(BudgetSeconds), NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds)
            || !double.IsFinite(seconds) || seconds < 0 || seconds > Yue2Protocol.MaxDurationSeconds)
        {
            return $"its '{BudgetSeconds}' limit is missing or not between 0 and {Yue2Protocol.MaxDurationSeconds:0}.";
        }
        if (!outputs.Arrays.TryGetValue(Latents, out StageArray? latentArray)) return null;
        if (latentArray.Shape[0] != codec.Length || latentArray.Shape[1] != Yue2Config.V1.LatentDim)
        {
            return $"'{Latents}' is [{latentArray.Shape[0]}, {latentArray.Shape[1]}]; it must be [{codec.Length}, {Yue2Config.V1.LatentDim}], one frame per token.";
        }
        return latentArray.Floats().All(float.IsFinite) ? null : $"'{Latents}' holds a value that is not a finite number.";
    }
}
