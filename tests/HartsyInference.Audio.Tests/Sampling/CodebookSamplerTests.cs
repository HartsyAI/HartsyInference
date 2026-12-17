using HartsyInference.Audio.Sampling;
using Xunit;

namespace HartsyInference.Audio.Tests.Sampling;

/// <summary>The forced-code override (upstream's <c>forced_output</c>, sentinel −1), greedy picks and the top-k bound. No test
/// pins a seeded draw to a value: only run-against-run equality.</summary>
public sealed class CodebookSamplerTests
{
    private static readonly float[][] Codebooks = MakeLogits(48, 16, 7);

    [Fact]
    public void ForcedCodesWithoutSentinels_AreReproducedExactly()
    {
        CodebookSampler sampler = new(3);
        int[] forced = Enumerable.Range(0, Codebooks.Length).Select(i => (i * 5) % 16).ToArray();
        int[] picked = Codebooks.Select((l, i) => sampler.Pick(l, 1f, 30, forced[i])).ToArray();
        Assert.Equal(forced, picked);
    }

    [Fact]
    public void SentinelEntries_KeepTheSampleAndForcingDoesNotShiftTheStream()
    {
        CodebookSampler plain = new(11);
        CodebookSampler mixed = new(11);
        int[] sampled = Codebooks.Select(l => plain.Pick(l, 1f, 8)).ToArray();
        // Every third codebook forced, the rest left to the sampler.
        int[] picked = Codebooks.Select((l, i) => mixed.Pick(l, 1f, 8, i % 3 == 0 ? 15 - (i % 16) : CodebookSampler.UseSample))
            .ToArray();
        for (int i = 0; i < picked.Length; i++)
            Assert.Equal(i % 3 == 0 ? 15 - (i % 16) : sampled[i], picked[i]);
    }

    [Fact]
    public void ZeroTemperatureAndTopKOne_AreTheArgmax()
    {
        CodebookSampler sampler = new(5);
        foreach (float[] logits in Codebooks)
        {
            int best = Array.IndexOf(logits, logits.Max());
            Assert.Equal(best, sampler.Pick(logits, 0f, 30));
            Assert.Equal(best, sampler.Pick(logits, 1.5f, 1));
        }
    }

    [Fact]
    public void Draws_StayWithinTheTopKAndRepeatForASeed()
    {
        CodebookSampler first = new(21), second = new(21);
        foreach (float[] logits in Codebooks)
        {
            int[] top3 = logits.Select((v, i) => (v, i)).OrderByDescending(p => p.v).Take(3).Select(p => p.i).ToArray();
            int a = first.Pick(logits, 2f, 3);
            Assert.Contains(a, top3);
            Assert.Equal(a, second.Pick(logits, 2f, 3));
        }
    }

    [Fact]
    public void BadArguments_AreRefused()
    {
        CodebookSampler sampler = new(0);
        float[] logits = Codebooks[0];
        Assert.Throws<ArgumentOutOfRangeException>(() => sampler.Pick(logits, -1f, 30));
        Assert.Throws<ArgumentOutOfRangeException>(() => sampler.Pick(logits, float.NaN, 30));
        Assert.Throws<ArgumentOutOfRangeException>(() => sampler.Pick(logits, 1f, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => sampler.Pick(logits, 1f, 30, 16));
        Assert.Throws<ArgumentOutOfRangeException>(() => sampler.Pick(logits, 1f, 30, -2));
    }

    private static float[][] MakeLogits(int count, int codes, int seed)
    {
        Random random = new(seed);
        return Enumerable.Range(0, count)
            .Select(_ => Enumerable.Range(0, codes).Select(_ => (float)(random.NextDouble() * 6 - 3)).ToArray()).ToArray();
    }
}
