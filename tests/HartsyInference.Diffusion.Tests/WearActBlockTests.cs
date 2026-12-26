using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

[Collection(GlobalKnobStore.Name)]
public sealed class WearActBlockTests
{
    [Fact]
    public void RepeatsOnlyTheFinalSourceAndEmitsExactlyTheOriginalLength()
    {
        for (int frames = 1; frames <= 257; frames++)
        {
            int latentCount = 1 + (int)Math.Ceiling((frames - 1) / 4.0);
            int blockSize = frames == 1 ? 1 : 2;
            int blocks = (latentCount + blockSize - 1) / blockSize;
            int emitted = 0;
            for (int i = 0; i < blocks; i++)
            {
                WearActBlock block = new(frames, 3, i);
                Assert.Equal(blocks, block.BlockCount);
                Assert.Equal(blockSize, block.LatentFrames);
                Assert.Equal(3 + i * blockSize, block.CacheStart);
                Assert.Equal(emitted, block.FrameStart);
                Assert.Equal(4 * blockSize - (i == 0 ? 3 : 0), block.InputFrames);
                for (int j = 0; j < block.InputFrames; j++)
                    Assert.Equal(Math.Min(emitted + j, frames - 1), block.SourceIndex(j));
                emitted += block.OutputFrames;
            }
            Assert.Equal(frames, emitted);
        }
    }

    [Fact]
    public void BoundsReferenceSlotsAndSourceIndicesEvenOnLongClips()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new WearActBlock(0, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WearActBlock(1, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WearActBlock(1, 9, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WearActBlock(5, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new WearActBlock(6, 1, -1));
        WearActBlock last = new(int.MaxValue, 8, new WearActBlock(int.MaxValue, 8, 0).BlockCount - 1);
        Assert.Equal(int.MaxValue - 1, last.SourceIndex(7));
        Assert.Equal(2, last.OutputFrames);
        Assert.Throws<ArgumentOutOfRangeException>(() => last.SourceIndex(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => last.SourceIndex(8));
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(5, 0)]
    [InlineData(9, 1)]
    public void MatchesPyTorchUpdatesAndCommitsTheCleanResultOnce(int frames, int index)
    {
        WearActBlock block = new(frames, 8, index);
        int[] times = index == 0 ? [1000, 937, 833, 625] : [1000, 833];
        float[] expected = index == 0
            ? [0.85f, -0.3046875f, -0.1861979216337204f, -0.08544921875f, -0.33544921875f]
            : [0.85f, -0.1874999850988388f, -0.3541666567325592f];
        int initial = 0, fresh = 0, calls = 0, commits = 0;
        using Tensor source = IrisZTestData.Filled(0.5f, 1, 48, block.LatentFrames, 2, 4);
        using Tensor clean = block.Sample(source,
            (x, _) =>
            {
                initial++;
                x.AsSpan<float>().Fill(0.85f);
            },
            (x, _) => x.AsSpan<float>().Fill(-0.375f + fresh++ * 0.25f),
            (x, y, time, velocity, _) =>
            {
                Assert.Same(source, y);
                Assert.Equal(times[calls], time);
                Assert.Equal(expected[calls], x.AsReadOnlySpan<float>()[0]);
                velocity.AsSpan<float>().Fill(0.1f * ++calls);
            },
            (x, _) =>
            {
                Assert.Equal(times.Length, calls);
                Assert.Equal(expected[^1], x.AsReadOnlySpan<float>()[0]);
                commits++;
            });
        Assert.Equal((1, times.Length - 1, times.Length, 1), (initial, fresh, calls, commits));
        Assert.Equal(source.Shape, clean.Shape);
        foreach (float x in clean.AsReadOnlySpan<float>())
            Assert.Equal(expected[^1], x);
        foreach (float x in source.AsReadOnlySpan<float>())
            Assert.Equal(0.5f, x);
    }

    [Fact]
    public void ChecksLatentContractBeforeNoise()
    {
        WearActBlock block = new(5, 1, 0);
        using Tensor wrongChannels = new(new TensorShape([1, 16, 2, 2, 4]), DType.F32);
        using Tensor wrongTime = new(new TensorShape([1, 48, 1, 2, 4]), DType.F32);
        using Tensor badGrid = new(new TensorShape([1, 48, 2, 3, 4]), DType.F32);
        using Tensor wrongPrecision = new(new TensorShape([1, 48, 2, 2, 4]), DType.BF16);
        foreach (Tensor input in new[] { wrongChannels, wrongTime, badGrid, wrongPrecision })
            Assert.Throws<ArgumentException>(() => block.Sample(input,
                (_, _) => throw new InvalidOperationException(), (_, _) => { }, (_, _, _, _, _) => { }, (_, _) => { }));
    }

    [Theory]
    [InlineData("initial")]
    [InlineData("predict")]
    [InlineData("fresh")]
    [InlineData("commit")]
    [InlineData("fault")]
    public void AbortedSamplingReleasesBothBuffers(string stopAt)
    {
        WearActBlock block = new(9, 2, 1);
        using Tensor source = IrisZTestData.Filled(0, 1, 48, 2, 2, 4);
        using CancellationTokenSource stop = new();
        using TensorFaultProbe probe = new();
        string last = "";
        void Visit(string phase, Tensor x)
        {
            x.AsSpan<float>().Clear();
            last = phase;
            if (phase == stopAt)
                stop.Cancel();
            if (phase == "predict" && stopAt == "fault")
                throw new InvalidDataException();
        }
        Tensor Run() => block.Sample(source, (x, _) => Visit("initial", x), (x, _) => Visit("fresh", x),
            (_, _, _, v, _) => Visit("predict", v), (x, _) => Visit("commit", x), stop.Token);
        if (stopAt == "fault")
            Assert.Throws<InvalidDataException>(Run);
        else
            Assert.Throws<OperationCanceledException>(Run);
        Assert.Equal(stopAt == "fault" ? "predict" : stopAt, last);
        Assert.Empty(probe.Leaks());
    }
}
