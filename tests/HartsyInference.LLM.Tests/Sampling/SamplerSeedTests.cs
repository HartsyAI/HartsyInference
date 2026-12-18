using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>A seed must not decide which token a seeded, non-greedy run starts with. xorshift32 started from the raw seed answered its first draws
/// with values near zero, and the draw takes the first token in index order whose running probability reaches it, so every run began with the lowest
/// token id still alive (a 99.9 % favourite at the highest id was not drawn).</summary>
public sealed class SamplerSeedTests
{
    private const int Vocab = 64;

    public static TheoryData<ulong> Seeds() => new()
    {
        0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 42UL, 1234UL, 100000UL, (ulong)int.MaxValue, (ulong)uint.MaxValue, ulong.MaxValue,
        unchecked((ulong)(long)int.MinValue),
    };

    private static SamplerChain Chain(ulong seed) => SamplerChain.FromSteps([], greedy: false, seed);

    [Theory]
    [MemberData(nameof(Seeds))]
    public void TheFirstDraws_FollowTheDistribution_WhateverTheSeed(ulong seed)
    {
        // The favourite holds e^12 / (e^12 + 63) = 99.96 % and has the highest id, where the biased draw reached it last.
        float[] logits = new float[Vocab];
        logits[Vocab - 1] = 12f;
        SamplerChain chain = Chain(seed);
        for (int draw = 0; draw < 8; draw++)
        {
            Assert.Equal(Vocab - 1, chain.Next((float[])logits.Clone(), []));
        }
    }

    [Theory]
    [MemberData(nameof(Seeds))]
    public void ManyDraws_MatchTheTargetDistribution_WhateverTheSeed(ulong seed)
    {
        double[] target = [0.5, 0.25, 0.15, 0.10];
        float[] logits = new float[Vocab];
        Array.Fill(logits, float.NegativeInfinity);
        for (int i = 0; i < target.Length; i++)
        {
            logits[i * 3] = (float)Math.Log(target[i]);
        }
        const int Draws = 2000;
        int[] counts = new int[target.Length];
        SamplerChain chain = Chain(seed);
        for (int draw = 0; draw < Draws; draw++)
        {
            int token = chain.Next((float[])logits.Clone(), []);
            Assert.Equal(0, token % 3);
            counts[token / 3]++;
        }
        for (int i = 0; i < target.Length; i++)
        {
            double expected = target[i] * Draws;
            double sigma = Math.Sqrt(Draws * target[i] * (1 - target[i]));
            Assert.True(Math.Abs(counts[i] - expected) < 5 * sigma, $"seed {seed}: token {i * 3} drawn {counts[i]} times, expected {expected:F0} +- {sigma:F0}");
        }
    }

    [Fact]
    public void TheSameSeedRepeats_AndDifferentSeedsDiffer()
    {
        float[] logits = new float[Vocab];
        for (int i = 0; i < Vocab; i++)
        {
            logits[i] = (i % 7) * 0.3f;
        }
        int[] Run(ulong seed)
        {
            SamplerChain chain = Chain(seed);
            int[] tokens = new int[100];
            for (int i = 0; i < tokens.Length; i++)
            {
                tokens[i] = chain.Next((float[])logits.Clone(), []);
            }
            return tokens;
        }
        Assert.Equal(Run(7), Run(7));
        Assert.NotEqual(Run(1), Run(2));
        Assert.NotEqual(Run(1), Run(3));
    }

    [Fact]
    public void NeighbouringSeeds_StartFromStatesFarApart_AndNeverFromZero()
    {
        HashSet<uint> seen = [];
        for (ulong seed = 0; seed < 5000; seed++)
        {
            uint state = SamplerChain.StateFor(seed);
            Assert.NotEqual(0u, state);
            Assert.True(seen.Add(state), $"seed {seed} repeats an earlier state");
        }
        // The first draw of seeds 1..5 used to be 6e-5, 1.3e-4 ... ; it is spread over [0, 1) now.
        int high = 0;
        for (ulong seed = 1; seed <= 50; seed++)
        {
            if ((SamplerChain.StateFor(seed) >> 8) / 16777216.0 > 0.5)
            {
                high++;
            }
        }
        Assert.InRange(high, 10, 40);
    }
}
