using HartsyInference.Audio.Dsp.Windowing;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The plan for decoding a long sequence in overlapping chunks.</summary>
public sealed class OverlapChunkTests
{
    [Fact]
    public void ALongSequence_KeepsHalfOfEachOverlap_AndFillsTheLastChunk() =>
        Assert.Equal([new(0, 128, 0, 112), new(96, 224, 112, 208), new(172, 300, 208, 300)], OverlapChunk.Plan(300, 128, 32));

    [Theory]
    [InlineData(1)]
    [InlineData(127)]
    [InlineData(128)]
    public void AShortSequence_IsOneChunkOfItsOwnLength(int frames) => Assert.Equal([new(0, frames, 0, frames)], OverlapChunk.Plan(frames, 128, 32));

    [Fact]
    public void EveryFrameIsKeptOnce_FromAChunkThatHoldsIt()
    {
        for (int frames = 1; frames < 60; frames++)
        {
            int next = 0;
            foreach (OverlapChunk chunk in OverlapChunk.Plan(frames, 12, 4))
            {
                Assert.Equal(next, chunk.KeepFrom);
                Assert.InRange(chunk.KeepFrom, chunk.Start, chunk.KeepTo - 1);
                Assert.InRange(chunk.KeepTo, 1, chunk.End);
                Assert.True(chunk.End - chunk.Start == Math.Min(frames, 12));
                next = chunk.KeepTo;
            }
            Assert.Equal(frames, next);
        }
    }

    [Fact]
    public void AShortLastChunk_KeepsTheOverlap()
    {
        Assert.Equal([0, 512, 1024], OverlapChunk.Starts(1482, 768, 256, fullLast: false));
        Assert.Equal([0, 512, 714], OverlapChunk.Starts(1482, 768, 256));
        Assert.Equal([0, 512], OverlapChunk.Starts(1280, 768, 256, fullLast: false));
        Assert.Equal([0], OverlapChunk.Starts(768, 768, 256, fullLast: false));
    }

    [Theory]
    [InlineData(100, 16, 16, new[] { 0, 16, 32, 48, 64, 80, 84 })]
    [InlineData(96, 16, 16, new[] { 0, 16, 32, 48, 64, 80 })]
    [InlineData(100, 16, 40, new[] { 0, 40, 80, 84 })]
    [InlineData(10, 16, 4, new[] { 0 })]
    [InlineData(100, 16, 3_000_000_000, new[] { 0, 84 })]
    public void StartsByStep_AdvanceByTheStep_AndEndTheLastChunkWithTheSequence(int frames, int chunk, long step, int[] expected)
    {
        Assert.Equal(expected, OverlapChunk.StartsByStep(frames, chunk, step));
        Assert.Equal(expected.Length, OverlapChunk.CountByStep(frames, chunk, step));
    }

    [Fact]
    public void CountByStep_IsKnownBeforeAnythingIsAllocated()
    {
        Assert.Equal(2_147_483_647L, OverlapChunk.CountByStep(int.MaxValue, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => OverlapChunk.StartsByStep(int.MaxValue, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => OverlapChunk.CountByStep(100, 16, 0));
    }

    [Theory]
    [InlineData(0, 12, 4, true)]
    [InlineData(0, 12, 4, false)]
    [InlineData(-5, 12, 4, true)]
    [InlineData(-5, 12, 4, false)]
    [InlineData(100, -12, 0, true)]
    [InlineData(100, -12, 0, false)]
    [InlineData(100, 0, 0, true)]
    [InlineData(100, 0, 0, false)]
    public void Starts_RefusesNoFramesAndANonPositiveChunk_InBothModes(int frames, int chunk, int overlap, bool fullLast) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => OverlapChunk.Starts(frames, chunk, overlap, fullLast));

    [Fact]
    public void Starts_WithoutFullLast_KeepsTheStepAndLeavesTheTailShort()
    {
        Assert.Equal(new[] { 0, 8, 16 }, OverlapChunk.Starts(22, 12, 4, fullLast: false));
        Assert.Equal(new[] { 0, 8, 10 }, OverlapChunk.Starts(22, 12, 4, fullLast: true));
        Assert.Equal(new[] { 0 }, OverlapChunk.Starts(12, 12, 4, fullLast: false));
    }

    [Theory]
    [InlineData(0, 12, 4)]
    [InlineData(5, 0, 0)]
    [InlineData(5, 12, 12)]
    public void RefusesSizesThatCannotCover(int frames, int chunk, int overlap) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => OverlapChunk.Plan(frames, chunk, overlap));
}
