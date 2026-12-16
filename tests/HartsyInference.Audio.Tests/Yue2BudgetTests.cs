using HartsyInference.Audio.Models.Music;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>How many tokens a song may take once the prompt and score have spent part of the context, and how a long song is split into acoustic chunks.</summary>
public sealed class Yue2BudgetTests
{
    [Theory]
    [InlineData(9_000, 1_300, 0, 9_000)]
    [InlineData(22_500, 4_400, 0, 20_176)]
    [InlineData(22_500, 1_300, 5_000, 19_576)]
    [InlineData(22_500, 5_000, 1_300, 19_576)]
    [InlineData(9_000, Yue2Protocol.Context, 0, 0)]
    [InlineData(9_000, Yue2Protocol.Context + 500, 0, 0)]
    public void BudgetForPrefix_FitsTheLongerBranch(int requested, int prefix, int negative, int expected)
        => Assert.Equal(expected, Yue2Protocol.BudgetForPrefix(requested, prefix, negative));

    [Fact]
    public void BudgetForPrefix_NeverExceedsTheRequest() => Assert.Equal(250, Yue2Protocol.BudgetForPrefix(250, 40));

    /// <summary>A score costs song time only once the context binds; the composition the pipeline reports, without the tokenizer.</summary>
    [Fact]
    public void AScoreOnlyCostsSong_OnceTheContextBinds()
    {
        int[] prompt = new int[500];
        int requested = Yue2Protocol.TokensForSeconds(Yue2Protocol.MaxDurationSeconds);

        int Budget(int abcTokens)
            => Yue2Protocol.BudgetForPrefix(requested, Yue2Protocol.TokenPrefix(Yue2Cot.Full, prompt, new int[abcTokens]).Length);

        Assert.Equal(requested, Budget(0));
        Assert.Equal(requested, Budget(200));
        int big = Budget(2_500);
        int bigger = Budget(4_000);
        Assert.True(big < requested, $"{big} should be below the {requested}-token request");
        Assert.True(bigger < big, "a longer score should cost more song time");
        Assert.Equal(big - 1_500, bigger);
        Assert.Equal(0, Budget(Yue2Protocol.Context));
    }

    [Fact]
    public void ChunkRanges_SplitLongSongs_AndCoverEveryFrameOnce()
    {
        const int prefixTokens = 1_300;
        Assert.Single(Yue2Protocol.ChunkRanges(Yue2Protocol.TokensForSeconds(Yue2Protocol.DefaultDurationSeconds), prefixTokens));

        int frames = Yue2Protocol.TokensForSeconds(Yue2Protocol.MaxDurationSeconds);
        (int Start, int End)[] ranges = Yue2Protocol.ChunkRanges(frames, prefixTokens);
        Assert.True(ranges.Length > 1, $"{frames} frames behind a {prefixTokens}-token prefix still fit one chunk.");

        // Each frame costs two positions, plus the prefix and three boundary tokens.
        Assert.Equal(0, ranges[0].Start);
        Assert.Equal(frames, ranges[^1].End);
        for (int i = 0; i < ranges.Length; i++)
        {
            Assert.True(ranges[i].End > ranges[i].Start, $"chunk {i} is empty");
            if (i > 0) Assert.Equal(ranges[i - 1].End, ranges[i].Start);
            Assert.True(prefixTokens + (ranges[i].End - ranges[i].Start) * 2 + 3 <= Yue2Protocol.Context, $"chunk {i} overruns the context");
        }
    }
}
