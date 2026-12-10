using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>The vectorized chain with partial nucleus selection must pick the same token as the scalar full-sort chain it replaced, for the same seed and logits.</summary>
public sealed class SamplerChainEquivalenceTests
{
    private static float[] Logits(Random rng, int vocab, double spread, bool peaked)
    {
        float[] logits = new float[vocab];
        for (int i = 0; i < vocab; i++)
        {
            double g = Math.Sqrt(-2.0 * Math.Log(1.0 - rng.NextDouble())) * Math.Cos(2.0 * Math.PI * rng.NextDouble());
            logits[i] = (float)(g * spread);
        }
        if (peaked)
        {
            logits[rng.Next(vocab)] += 12f;
            for (int k = 0; k < Math.Min(30, vocab / 10); k++) logits[rng.Next(vocab)] += 6f + (float)rng.NextDouble() * 4f;
        }
        return logits;
    }

    public static TheoryData<string, SamplingOptions> Settings() => new()
    {
        { "greedy", new SamplingOptions { Greedy = true } },
        { "greedy+rep", new SamplingOptions { Greedy = true, RepetitionPenalty = 1.1f } },
        { "thinking", new SamplingOptions { Temperature = 1.0f, TopP = 0.95f, TopK = 20, Seed = 11 } },
        { "non-thinking", new SamplingOptions { Temperature = 0.7f, TopP = 0.8f, TopK = 20, Seed = 12 } },
        { "engine default", new SamplingOptions { Temperature = 0.7f, TopP = 0.95f, Seed = 13 } },
        { "t1 top-p only", new SamplingOptions { Temperature = 1.0f, TopP = 0.95f, Seed = 14 } },
        { "t1.3 top-p .99", new SamplingOptions { Temperature = 1.3f, TopP = 0.99f, Seed = 15 } },
        { "top-p .5", new SamplingOptions { Temperature = 0.9f, TopP = 0.5f, Seed = 16 } },
        { "top-k only", new SamplingOptions { Temperature = 0.8f, TopK = 50, Seed = 17 } },
        { "all filters + rep", new SamplingOptions { Temperature = 0.8f, TopK = 40, TopP = 0.9f, MinP = 0.02f, RepetitionPenalty = 1.1f, Seed = 18 } },
        { "min-p", new SamplingOptions { Temperature = 1.0f, MinP = 0.05f, Seed = 19 } },
        { "plain draw", new SamplingOptions { Temperature = 1.0f, Seed = 20 } },
    };

    [Theory]
    [MemberData(nameof(Settings))]
    public void SameTokensAsLegacyOnManyVectors(string name, SamplingOptions options)
    {
        foreach ((int vocab, int steps) in new[] { (257, 200), (5003, 120), (32000, 60), (248000, 12) })
        {
            foreach (double spread in new[] { 0.6, 1.6, 3.0 })
            {
                foreach (bool peaked in new[] { false, true })
                {
                    SamplerChain chain = SamplerChain.FromOptions(options);
                    LegacySampler legacy = new(options);
                    Random rng = new(HashCode.Combine(name.Length, vocab, spread, peaked));
                    List<int> history = [];
                    for (int step = 0; step < steps; step++)
                    {
                        float[] a = Logits(rng, vocab, spread, peaked);
                        float[] b = (float[])a.Clone();
                        int expected = legacy.Next(b, history);
                        int actual = chain.Next(a, history);
                        Assert.True(expected == actual, $"{name} vocab={vocab} spread={spread} peaked={peaked} step={step}: legacy {expected}, new {actual}");
                        history.Add(actual);
                    }
                }
            }
        }
    }

    [Fact]
    public void NucleusKeepsTheSameSetAsTheFullSort()
    {
        Random rng = new(77);
        foreach (int vocab in new[] { 300, 4096, 60000 })
        {
            foreach (float p in new[] { 0.3f, 0.8f, 0.95f, 0.999f })
            {
                foreach (double spread in new[] { 0.3, 1.0, 2.5 })
                {
                    float[] a = Logits(rng, vocab, spread, peaked: spread > 1.0);
                    float[] b = (float[])a.Clone();
                    new TopPStep(p).Apply(a, []);
                    new LegacySampler(new SamplingOptions { TopP = p }).Filter(b, []);
                    Assert.Equal(b, a);
                }
            }
        }
    }

}
