using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>The filters and the greedy chain on a four-token distribution whose probabilities (0.5, 0.3, 0.15, 0.05) were worked out by hand,
/// so each kept set and each pick is fixed by arithmetic rather than by comparison with another implementation.</summary>
public sealed class SamplerFilterTests
{
    private static readonly float[] Probabilities = [0.5f, 0.3f, 0.15f, 0.05f];

    private static float[] Logits() => [.. Probabilities.Select(static p => MathF.Log(p))];

    private static void AssertKept(float[] logits, params int[] kept)
    {
        for (int i = 0; i < logits.Length; i++)
        {
            Assert.Equal(!kept.Contains(i), float.IsNegativeInfinity(logits[i]));
        }
    }

    [Theory]
    [InlineData(1, new[] { 0 })]
    [InlineData(2, new[] { 0, 1 })]
    [InlineData(3, new[] { 0, 1, 2 })]
    public void TopK_KeepsTheKMostProbableTokens(int k, int[] kept)
    {
        float[] logits = Logits();
        new TopKStep(k).Apply(logits, []);
        AssertKept(logits, kept);
    }

    // Cumulative mass in rank order: 0.5, 0.8, 0.95, 1.0. The nucleus is the shortest prefix that reaches p.
    [Theory]
    [InlineData(0.4f, new[] { 0 })]
    [InlineData(0.7f, new[] { 0, 1 })]
    [InlineData(0.9f, new[] { 0, 1, 2 })]
    public void TopP_KeepsTheShortestPrefixThatReachesP(float p, int[] kept)
    {
        float[] logits = Logits();
        new TopPStep(p).Apply(logits, []);
        AssertKept(logits, kept);
    }

    // The threshold is minP times the largest probability: 0.25 for 0.5, and 0.1 for 0.2.
    [Theory]
    [InlineData(0.5f, new[] { 0, 1 })]
    [InlineData(0.2f, new[] { 0, 1, 2 })]
    public void MinP_KeepsTokensAtOrAboveAFractionOfTheBest(float minP, int[] kept)
    {
        float[] logits = Logits();
        new MinPStep(minP).Apply(logits, []);
        AssertKept(logits, kept);
    }

    [Fact]
    public void KeptValuesAreUnchanged()
    {
        float[] logits = Logits();
        float[] before = (float[])logits.Clone();
        new TopPStep(0.7f).Apply(logits, []);
        Assert.Equal(before[0], logits[0]);
        Assert.Equal(before[1], logits[1]);
    }

    [Fact]
    public void Greedy_PicksTheLargestLogit()
    {
        Assert.Equal(0, SamplerChain.FromOptions(new SamplingOptions { Greedy = true }).Next(Logits(), []));
    }

    // ln 0.5 = -0.693 times 2 = -1.386 falls below ln 0.3 = -1.204, so the penalized favourite loses to the second token.
    [Fact]
    public void Greedy_WithARepetitionPenalty_MovesOffThePenalizedToken()
    {
        SamplingOptions options = new() { Greedy = true, RepetitionPenalty = 2.0f };
        Assert.Equal(1, SamplerChain.FromOptions(options).Next(Logits(), [0]));
    }
}
