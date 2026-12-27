using HartsyInference.Core.Numerics;
using HartsyInference.World.Memory;
using Xunit;

namespace HartsyInference.World.Tests.Camera;

public sealed class JitWorldGroundingTests
{
    [Fact]
    public void SingleWordInitializationMatchesPythonRandom()
    {
        MersenneTwister19937 rng = MersenneTwister19937.FromSingleWordKey(42);
        uint[] expected = [2746317213, 478163327, 107420369, 3184935163, 1181241943, 1051802512, 958682846, 599310825];
        foreach (uint word in expected) Assert.Equal(word, rng.Next());
    }

    [Fact]
    public void OverlapKeepsBothTracksButTheLastOutlineWins()
    {
        JitWorldBox[][] frames = EmptyFrames();
        frames[0] = [new("a", 0, 0, 1, 1), new("b", 0, 0, 1d / 26, 1d / 15)];
        frames[4] = [new("b", 0, 0, 1d / 26, 1d / 15)];
        frames[5] = [new("a", 0.99, 0.99, 1, 1)];
        frames[16] = [new("b", 0.99, 0.99, 1, 1)];
        JitWorldGrounding result = JitWorldGrounding.Encode(["a", "b"], frames);
        Assert.Equal(17 * 480 * 832 * 3, result.Rgb.Length);
        Assert.Equal(1950 * 2, result.Regions.Length);
        Assert.Equal(390 + 4, result.Regions.Count(x => x));
        Assert.True(result.Regions[0] && result.Regions[1]);
        Assert.False(result.Regions[3]);
        Assert.True(result.Regions[390 * 2 + 1]);
        Assert.True(result.Regions[(3 * 390 - 1) * 2]);
        Assert.True(result.Regions[^1]);
        Assert.Equal(new byte[] { 71, 101, 255 }, result.Rgb[..3]);
        Assert.Equal(new byte[] { 255, 225, 71 }, result.Rgb[(100 * 3)..(101 * 3)]);
        Assert.Equal(0, result.Rgb[(4 * 832 + 4) * 3]);
        Assert.Equal(71, result.Rgb[(3 * 832 + 4) * 3]);
        Assert.Equal(0, result.Rgb[832 * 480 * 3]);
    }

    [Fact]
    public void GridAlignedBoxesSelectOnlyTheirOwnCell()
    {
        JitWorldBox[][] frames = EmptyFrames();
        frames[0] = [new("a", 7d / 26, 6d / 15, 8d / 26, 7d / 15)];
        JitWorldGrounding result = JitWorldGrounding.Encode(["a"], frames);
        Assert.True(result.Regions[6 * 26 + 7]);
        Assert.Single(result.Regions, selected => selected);
    }

    [Fact]
    public void InvalidFramesAndUnknownOrDuplicateTracksAreRejected()
    {
        JitWorldBox[][] frames = EmptyFrames();
        Assert.Throws<ArgumentException>(() => JitWorldGrounding.Encode(["a"], frames[..16]));
        Assert.Throws<ArgumentException>(() => JitWorldGrounding.Encode(["a", "a"], frames));
        Assert.Throws<OperationCanceledException>(() => JitWorldGrounding.Encode(["a"], frames, new CancellationToken(true)));
        JitWorldBox box = new("a", 0, 0, 1, 1);
        frames[0] = [box];
        Assert.Throws<ArgumentException>(() => JitWorldGrounding.Encode(["b"], frames));
        frames[0] = [box, box];
        Assert.Throws<ArgumentException>(() => JitWorldGrounding.Encode(["a"], frames));
        frames[0] = [box with { Top = double.NaN }];
        Assert.Throws<ArgumentException>(() => JitWorldGrounding.Encode(["a"], frames));
    }

    private static JitWorldBox[][] EmptyFrames() =>
        Enumerable.Repeat(Array.Empty<JitWorldBox>(), JitWorldHistorySelector.FramesPerBlock).ToArray();
}
