using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>The filters at vocabularies of 1,024 tokens and more, where top-p sorts by radix, retries at lower probability floors and falls
/// back to sorting the whole vocabulary. Each expectation is worked out by hand, comes from a full sort written in the test, or (for tokens
/// tied at the cut) comes from the comparison sort that top-p defers to there.</summary>
public sealed class SamplerLargeVocabTests
{
    private static readonly int[] Head = [7, 300, 1200];

    /// <summary>Logits whose softmax is e^10, e^9, e^8 at <see cref="Head"/> and one each (e^0) elsewhere: total 34,607.5, so the head holds
    /// 0.6364, 0.2341 and 0.0861 (0.9567 together) and each tail token 2.89e-5.</summary>
    private static float[] HeadAndFlatTail(int vocab)
    {
        float[] logits = new float[vocab];
        logits[Head[0]] = 10f;
        logits[Head[1]] = 9f;
        logits[Head[2]] = 8f;
        return logits;
    }

    private static int Kept(float[] logits) => logits.Count(static l => !float.IsNegativeInfinity(l));

    [Theory]
    [InlineData(0.5f, new[] { 7 })]
    [InlineData(0.8f, new[] { 7, 300 })]
    [InlineData(0.95f, new[] { 7, 300, 1200 })]
    public void TopP_AtAThousandFiveHundredTokens_KeepsTheHeadThatReachesP(float p, int[] kept)
    {
        float[] logits = HeadAndFlatTail(1500);
        new TopPStep(p).Apply(logits, []);
        for (int i = 0; i < logits.Length; i++) Assert.Equal(!kept.Contains(i), float.IsNegativeInfinity(logits[i]));
    }

    // 0.9567 from the head, then 2.89e-5 a tail token: 0.99 needs (0.99 - 0.9567) / 2.89e-5 = 1,151 of the 1,497 tied tail tokens. The
    // head alone misses at the 1e-3 and 1e-4 floors, so the walk retries until the floor admits the tail.
    [Fact]
    public void TopP_WhoseNucleusReachesIntoATiedFlatTail_KeepsTheHeadAndTheHandComputedNumberOfTailTokens()
    {
        float[] logits = HeadAndFlatTail(1500);
        new TopPStep(0.99f).Apply(logits, []);
        foreach (int i in Head) Assert.False(float.IsNegativeInfinity(logits[i]), $"head token {i} was masked");
        Assert.InRange(Kept(logits), 1153, 1155);
    }

    // One token at e^14 against 99,999 at e^0: the leader holds 0.9233 and each tail token 7.7e-7, below the lowest floor of 1e-6, so
    // no floor reaches p and the whole vocabulary is sorted. (0.95 - 0.9233) / 7.7e-7 is about 34,800 tied tail tokens.
    [Fact]
    public void TopP_WhenNoFloorReachesP_SortsTheWholeVocabularyAndKeepsTheLeader()
    {
        float[] logits = new float[100_000];
        logits[1234] = 14f;
        new TopPStep(0.95f).Apply(logits, []);
        Assert.False(float.IsNegativeInfinity(logits[1234]));
        Assert.InRange(Kept(logits), 33_500, 36_500);
    }

    // 2^21 equal tokens of 2^-21 each, below every floor: the whole-vocabulary sort runs, its running sum is exact, and p of 0.5 stops at the
    // 2^20-th token, not the next.
    [Fact]
    public void TopP_InTheWholeVocabularyFallback_StopsWhereTheRunningSumHitsPExactly()
    {
        float[] logits = new float[1 << 21];
        new TopPStep(0.5f).Apply(logits, []);
        Assert.Equal(1 << 20, Kept(logits));
    }

    // 1,024 equal tokens, each 2^-10: the running sum is exact, reaches 0.5 at the 512th and not before, so p of exactly 0.5 keeps 512
    // and a p of exactly one token's mass keeps one. A tie straddles the cut, so which tokens are kept is not specified.
    [Theory]
    [InlineData(0.5f, 512)]
    [InlineData(0.25f, 256)]
    [InlineData(0.0009765625f, 1)]
    public void TopP_WhereTheRunningSumHitsPExactly_StopsThere(float p, int kept)
    {
        float[] logits = new float[1024];
        new TopPStep(p).Apply(logits, []);
        Assert.Equal(kept, Kept(logits));
    }

    // When tied tokens straddle the cut, the kept set is the one the comparison sort leaves, not the radix sort's index order, so a seeded
    // run does not depend on which sort the vocabulary size picked. The expectation sorts the probabilities with allowRadix off.
    [Theory]
    [InlineData(1024, 0.5f)]
    [InlineData(1500, 0.99f)]
    public void TopP_WithTiedTokensAtTheCut_KeepsTheSetTheComparisonSortLeaves(int vocab, float p)
    {
        float[] logits = vocab == 1500 ? HeadAndFlatTail(vocab) : new float[vocab];
        float[] probs = new float[vocab];
        SamplerMath.Softmax(logits, probs);
        int[] order = [.. Enumerable.Range(0, vocab)];
        SamplerMath.SortDescendingByValue(probs, order, vocab, allowRadix: false);
        float sum = 0f;
        int keep = 0;
        while (keep < vocab && (sum += probs[keep++]) < p) { }
        HashSet<int> want = [.. order.Take(keep)];
        Assert.True(keep < vocab && probs[keep] == probs[keep - 1], "the case has no tie at the cut");
        Assert.NotEqual(Enumerable.Range(0, keep).Order(), want.Order());
        new TopPStep(p).Apply(logits, []);
        Assert.Equal(want.Order(), Enumerable.Range(0, vocab).Where(i => !float.IsNegativeInfinity(logits[i])));
    }

    [Theory]
    [InlineData(1023)]
    [InlineData(1024)]
    [InlineData(2048)]
    [InlineData(5003)]
    [InlineData(32000)]
    public void TopP_KeepsTheSetAFullSortKeeps_OnRandomLogits(int vocab)
    {
        Random rng = new(vocab);
        int compared = 0;
        foreach (float p in new[] { 0.3f, 0.8f, 0.95f, 0.999f })
        {
            foreach (double spread in new[] { 0.5, 1.5, 3.0 })
            {
                float[] logits = new float[vocab];
                for (int i = 0; i < vocab; i++) logits[i] = (float)((rng.NextDouble() * 2 - 1) * spread * 3);
                logits[rng.Next(vocab)] += 8f;
                bool[]? want = FullSortNucleus(logits, p);
                if (want is null) continue;
                float[] got = (float[])logits.Clone();
                new TopPStep(p).Apply(got, []);
                for (int i = 0; i < vocab; i++)
                    Assert.True(want[i] == !float.IsNegativeInfinity(got[i]), $"vocab {vocab} p {p} spread {spread}: token {i}");
                compared++;
            }
        }
        Assert.True(compared >= 8, $"only {compared} of 12 cases had no tie at the cut");
    }

    /// <summary>The tokens a sort of the whole vocabulary by probability keeps until the running sum reaches <paramref name="p"/>; null when
    /// the token at the cut ties with its neighbour, where the order of tied tokens is not specified.</summary>
    private static bool[]? FullSortNucleus(float[] logits, float p)
    {
        float[] probs = new float[logits.Length];
        SamplerMath.Softmax(logits, probs);
        int[] order = [.. Enumerable.Range(0, logits.Length).OrderByDescending(i => probs[i]).ThenBy(static i => i)];
        bool[] keep = new bool[logits.Length];
        float sum = 0f;
        for (int rank = 0; rank < order.Length; rank++)
        {
            keep[order[rank]] = true;
            sum += probs[order[rank]];
            if (sum < p) continue;
            return rank + 1 < order.Length && probs[order[rank + 1]] == probs[order[rank]] ? null : keep;
        }
        return keep;
    }

    // Ties are cut lowest index first; the k-th value is found by a bounded buffer that must also see the tail past the vector width.
    [Fact]
    public void TopK_WithTiesAtTheCut_KeepsTheLowestIndicesFirst()
    {
        float[] logits = new float[2048];
        foreach (int i in new[] { 10, 500, 1900, 2000 }) logits[i] = 5f;
        new TopKStep(3).Apply(logits, []);
        Assert.Equal([10, 500, 1900], Enumerable.Range(0, logits.Length).Where(i => !float.IsNegativeInfinity(logits[i])));
    }

    [Fact]
    public void TopK_OverEqualLogits_KeepsTheFirstK()
    {
        float[] logits = new float[1024];
        new TopKStep(4).Apply(logits, []);
        Assert.Equal([0, 1, 2, 3], Enumerable.Range(0, logits.Length).Where(i => !float.IsNegativeInfinity(logits[i])));
    }

    [Fact]
    public void TopK_MasksNaN_AndKeepsTheLargestFinite()
    {
        float[] logits = new float[2048];
        for (int i = 0; i < logits.Length; i++) logits[i] = -1f - i % 7;
        logits[1000] = 9f;
        logits[20] = 8f;
        logits[1500] = 7f;
        logits[100] = float.NaN;
        new TopKStep(3).Apply(logits, []);
        Assert.Equal([20, 1000, 1500], Enumerable.Range(0, logits.Length).Where(i => !float.IsNegativeInfinity(logits[i])));
    }

    [Fact]
    public void Chain_AtALargeVocabulary_DrawsFromTheNucleusOnly()
    {
        SamplingOptions options = new() { Temperature = 1.0f, TopP = 0.8f, Seed = 5 };
        SamplerChain chain = SamplerChain.FromOptions(options);
        for (int step = 0; step < 50; step++)
        {
            int token = chain.Next(HeadAndFlatTail(3000), []);
            Assert.Contains(token, new[] { 7, 300 });
        }
    }
}
