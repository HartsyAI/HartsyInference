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
    [InlineData(0, 12, 4)]
    [InlineData(5, 0, 0)]
    [InlineData(5, 12, 12)]
    public void RefusesSizesThatCannotCover(int frames, int chunk, int overlap) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => OverlapChunk.Plan(frames, chunk, overlap));
}
