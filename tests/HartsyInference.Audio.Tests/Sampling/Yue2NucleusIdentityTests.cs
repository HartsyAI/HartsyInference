using HartsyInference.Audio.Models.Music;
using Xunit;

namespace HartsyInference.Audio.Tests.Sampling;

/// <summary>The scratch-reusing nucleus cut masks exactly the entries an allocating oracle masks, across input sizes that grow and shrink between calls.</summary>
public sealed class Yue2NucleusIdentityTests
{
    /// <summary>An independent allocating implementation of the same rule, the oracle.</summary>
    private static void ReferenceApplyNucleus(Span<float> scores, float topP, int alwaysKeep)
    {
        List<int> candidates = [];
        List<float> values = [];
        for (int i = 0; i < scores.Length; i++)
        {
            if (!float.IsFinite(scores[i])) continue;
            candidates.Add(i);
            values.Add(-scores[i]);
        }
        if (candidates.Count <= alwaysKeep) return;

        int[] order = [.. candidates];
        Array.Sort([.. values], order);

        float max = scores[order[0]];
        double total = 0;
        double[] probabilities = new double[order.Length];
        for (int i = 0; i < order.Length; i++)
        {
            probabilities[i] = Math.Exp(scores[order[i]] - max);
            total += probabilities[i];
        }

        double cumulative = 0;
        for (int i = 0; i < order.Length; i++)
        {
            double p = probabilities[i] / total;
            if (i >= alwaysKeep && cumulative > topP) scores[order[i]] = float.NegativeInfinity;
            cumulative += p;
        }
    }

    private static float[] MakeScores(int n, Random rng, double maskedFraction)
    {
        float[] v = new float[n];
        for (int i = 0; i < n; i++)
            v[i] = rng.NextDouble() < maskedFraction ? float.NegativeInfinity : (float)(rng.NextDouble() * 12.0 - 6.0);
        return v;
    }

    private static void AssertIdenticalMask(float[] scores, float topP, int alwaysKeep, string label)
    {
        float[] expected = (float[])scores.Clone();
        float[] actual = (float[])scores.Clone();
        ReferenceApplyNucleus(expected, topP, alwaysKeep);
        Yue2LogitProcessor.ApplyNucleus(actual, topP, alwaysKeep);
        for (int i = 0; i < expected.Length; i++)
        {
            bool expectedMasked = float.IsNegativeInfinity(expected[i]);
            bool actualMasked = float.IsNegativeInfinity(actual[i]);
            Assert.True(expectedMasked == actualMasked, $"{label}: index {i} expected-masked={expectedMasked} actual-masked={actualMasked}");
            if (!expectedMasked) Assert.Equal(expected[i], actual[i]);
        }
    }

    [Theory]
    [InlineData(0.1, 1, 0.0)]
    [InlineData(0.9, 1, 0.0)]
    [InlineData(0.5, 3, 0.0)]
    [InlineData(0.5, 1, 0.7)]
    [InlineData(1e-6, 3, 0.3)]
    public void RandomScores_MaskTheSameEntriesAsTheOracle(double topP, int alwaysKeep, double maskedFraction)
    {
        Random rng = new(5000 + (int)(topP * 1_000_000) + alwaysKeep);
        int[] sizes = [4096, 17, 9000, 3, 4096, 1];
        for (int trial = 0; trial < sizes.Length; trial++)
        {
            float[] scores = MakeScores(sizes[trial], rng, maskedFraction);
            AssertIdenticalMask(scores, (float)topP, alwaysKeep, $"topP={topP} keep={alwaysKeep} masked={maskedFraction} n={sizes[trial]}");
        }
    }
}
