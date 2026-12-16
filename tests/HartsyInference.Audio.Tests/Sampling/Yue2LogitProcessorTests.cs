using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Sampling;
using Xunit;

namespace HartsyInference.Audio.Tests.Sampling;

/// <summary>The YuE2 logit rules on canned logits: phase vocabulary mask, end-token gate, penalty wiring and the legacy nucleus.</summary>
public sealed class Yue2LogitProcessorTests
{
    private const int Vocab = Yue2Protocol.CodecOffset + Yue2Protocol.CodecSize;

    private static readonly Yue2Sampling Plain = Yue2Sampling.Semantic with { MinTokens = 0, TopK = int.MaxValue, TopP = 1f, RepetitionPenalty = 1f };

    /// <summary>Strictly increasing so no two logits tie, which keeps the top-k count exact.</summary>
    private static float[] Scores()
    {
        float[] scores = new float[Vocab];
        for (int i = 0; i < Vocab; i++) scores[i] = i * 1e-4f;
        return scores;
    }

    private static int FiniteCount(float[] scores) => scores.Count(float.IsFinite);

    [Fact]
    public void SemanticPhase_DrawsOnlyCodecIdsAndTheEndToken()
    {
        float[] semantic = Scores();
        Yue2LogitProcessor.Apply(semantic, Plain with { TopK = 5 }, [], step: 0, Yue2Phase.Semantic, legacyOff: false, baseId: 0);
        for (int i = 0; i < Yue2Protocol.CodecOffset; i++)
        {
            if (i != Yue2Protocol.MusicEnd) Assert.True(float.IsNegativeInfinity(semantic[i]), $"id {i} should be masked");
        }
        int ends = float.IsFinite(semantic[Yue2Protocol.MusicEnd]) ? 1 : 0;
        Assert.Equal(5, FiniteCount(semantic) - ends);
    }

    [Fact]
    public void TheEndToken_IsBarredUnderMinTokens()
    {
        float[] gated = Scores();
        Yue2LogitProcessor.Apply(gated, Plain with { MinTokens = 200 }, [], step: 3, Yue2Phase.Semantic, legacyOff: false, baseId: 0);
        Assert.True(float.IsNegativeInfinity(gated[Yue2Protocol.MusicEnd]));

        float[] open = Scores();
        Yue2LogitProcessor.Apply(open, Plain with { MinTokens = 200 }, [], step: 200, Yue2Phase.Semantic, legacyOff: false, baseId: 0);
        Assert.True(float.IsFinite(open[Yue2Protocol.MusicEnd]));
    }

    /// <summary>The arithmetic lives in <see cref="RepetitionPenalty"/>; this checks the processor hands it the history, window, penalty and base id.</summary>
    [Fact]
    public void ThePenalty_IsAppliedOverTheSamplingWindowOnly()
    {
        float[] raw = Scores();
        int repeated = Yue2Protocol.CodecOffset + 5;
        int stale = Yue2Protocol.CodecOffset + 6;
        int[] history = [stale, repeated, repeated, repeated];
        Yue2Sampling sampling = Plain with { RepetitionPenalty = 2f, PenaltyWindow = 3 };

        float[] actual = [.. raw];
        Yue2LogitProcessor.Apply(actual, sampling, history, step: 4, Yue2Phase.Semantic, legacyOff: false, baseId: 0);

        float[] expected = [.. raw];
        RepetitionPenalty.ApplyWindow(expected, history, window: 3, penalty: 2f, baseId: 0);
        Assert.NotEqual(raw[repeated], expected[repeated]);
        Assert.Equal(expected[repeated], actual[repeated]);
        Assert.Equal(raw[stale], actual[stale]);
    }

    [Fact]
    public void TheHistoricalOffPath_KeepsThreeEntriesOutOfTheNucleusCutInsteadOfOne()
    {
        Yue2Sampling nucleus = Plain with { TopP = 1e-6f, Temperature = 1f };
        float[] modern = Scores();
        float[] legacy = Scores();
        Yue2LogitProcessor.Apply(modern, nucleus, [], 0, Yue2Phase.Semantic, legacyOff: false, baseId: 0);
        Yue2LogitProcessor.Apply(legacy, nucleus, [], 0, Yue2Phase.Semantic, legacyOff: true, baseId: 0);
        Assert.Equal(1, FiniteCount(modern));
        Assert.Equal(3, FiniteCount(legacy));
    }
}
