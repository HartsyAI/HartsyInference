using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Streaming;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>How the pixel head sizes its chunks from a memory budget.</summary>
public sealed class ConvPixelHeadChunkSizeTests
{
    private const int GridHeight = 30, GridWidth = 52, Frames = 21;

    [Theory]
    [InlineData(1, 2.9)]
    [InlineData(3, 4.5)]
    [InlineData(6, 5.4)]
    public void TheEstimateCoversWhatCudaUsed(int frames, double measuredGiB)
    {
        using ConvPixelHead head = Head();
        double estimate = head.WorkspaceBytes(GridHeight, GridWidth, frames) / (double)(1L << 30);

        Assert.InRange(estimate, measuredGiB, measuredGiB * 1.5);
    }

    [Fact]
    public void TheChunkIsTheLargestThatFits()
    {
        using ConvPixelHead head = Head();
        for (int frames = 1; frames < Frames; frames++)
        {
            long exact = head.WorkspaceBytes(GridHeight, GridWidth, frames);
            Assert.Equal(frames, head.ChunkFramesFor(GridHeight, GridWidth, Frames, exact));
            if (frames > 1) Assert.Equal(frames - 1, head.ChunkFramesFor(GridHeight, GridWidth, Frames, exact - 1));
            else Assert.Throws<OutOfMemoryException>(() => head.ChunkFramesFor(GridHeight, GridWidth, Frames, exact - 1, refuseBelowOneFrame: true));
        }
        Assert.Equal(0, head.ChunkFramesFor(GridHeight, GridWidth, Frames, head.WorkspaceBytes(GridHeight, GridWidth, Frames)));
    }

    [Fact]
    public void ABudgetLeavesThePreloadHeadroomFreeOnEveryPlatform()
    {
        IBackend backend = DispatchProxy.Create<IBackend, FreeMemory>();
        long headroom = EngineKnobs.PreloadHeadroomMb.Value << 20;

        Assert.Equal(FreeMemory.Bytes - headroom, ChunkPlanner.SpendableBytes(backend));
    }

    [Fact]
    public void AFrameThatDoesNotFitIsRefusedRatherThanRunOverTheBudget()
    {
        using ConvPixelHead head = Head();

        Assert.Throws<OutOfMemoryException>(() => head.ChunkFramesFor(GridHeight, GridWidth, 1, 0, refuseBelowOneFrame: true));
    }

    /// <summary>The 14B 960p head at its real widths: 5120 channels into the first up block, then 4096, 1024, 256, 64, 64, on a 960x1664
    /// grid of 30x52 tokens. Its one-frame workspace is about 5.06 GiB. The old floor ran one frame even with less free than that, and the
    /// run then failed in OOM retries. The planner must refuse, so the run fails at its start.</summary>
    [Fact]
    public void AT960pHeadWithLessThanOneFrameFreeIsRefused()
    {
        IReadOnlyList<(int Mid, int Out)> blocks = [(5120, 4096), (4096, 1024), (1024, 256), (256, 64), (64, 64)];
        long oneFrame = ConvPixelHead.WorkspaceBytes(blocks, 30, 52, 1);
        Assert.InRange(oneFrame / (double)(1L << 30), 5.0, 5.2);

        Assert.Throws<OutOfMemoryException>(() => ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21, oneFrame - 1, refuseBelowOneFrame: true));
        Assert.Equal(1, ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21, oneFrame));
    }

    /// <summary>A preloaded run (Vulkan, or a policy that forbids streaming) renders one frame when the budget is short, as main did.</summary>
    [Fact]
    public void APreloadedRunRendersOneFrameBelowTheBudgetInsteadOfRefusing()
    {
        IReadOnlyList<(int Mid, int Out)> blocks = [(5120, 4096), (4096, 1024), (1024, 256), (256, 64), (64, 64)];
        long oneFrame = ConvPixelHead.WorkspaceBytes(blocks, 30, 52, 1);

        Assert.Equal(1, ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21, oneFrame - 1, refuseBelowOneFrame: false));
        Assert.Equal(1, ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21, 0, refuseBelowOneFrame: false));
    }

    /// <summary>The 14B 480p head at its real widths, the same rule at a smaller grid.</summary>
    [Fact]
    public void A480pHeadWithLessThanOneFrameFreeIsRefused()
    {
        IReadOnlyList<(int Mid, int Out)> blocks = [(5120, 1024), (1024, 256), (256, 64), (64, 64)];
        long oneFrame = ConvPixelHead.WorkspaceBytes(blocks, 30, 52, 1);

        Assert.Throws<OutOfMemoryException>(() => ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21, oneFrame - 1, refuseBelowOneFrame: true));
    }

    [Theory]
    [InlineData(100, 10, 50, 0, 10)]
    [InlineData(100, 10, 5, 0, 5)]
    [InlineData(100, 10, 50, 45, 5)]
    [InlineData(9, 10, 50, 0, 1)]
    [InlineData(10, 10, 50, 100, 1)]
    [InlineData(100, 0, 50, 0, 50)]
    public void FramesThatFitStaysBetweenOneAndTheClip(long budget, long perFrame, int maxFrames, long fixedBytes, int expected) =>
        Assert.Equal(expected, ChunkPlanner.FramesThatFit(budget, perFrame, maxFrames, fixedBytes));

    // Four up blocks, the last with the 1.3B release's widths (128 -> 64): it sets the memory at 480x832. The others are only narrow.
    private static ConvPixelHead Head()
    {
        List<Tensor> made = [];
        try
        {
            ConvPixelUpBlockWeights[] blocks = [Block(4, 4), Block(4, 4), Block(4, 4), Block(128, 64)];
            return new ConvPixelHead(4, new ConvPixelHeadWeights(Zero(4, 4, 3, 1, 1), null, blocks, Zero(3, 64, 3, 1, 1), null));
        }
        finally
        {
            foreach (Tensor tensor in made) tensor.Dispose();
        }

        ConvPixelUpBlockWeights Block(int mid, int output) => new(Zero(4, mid, 1, 2, 2), null, Zero(output, mid, 3, 3, 3), null);

        Tensor Zero(params long[] shape)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            tensor.AsSpan<float>().Clear();
            made.Add(tensor);
            return tensor;
        }
    }

    /// <summary>A backend that only knows how much memory is free.</summary>
    public class FreeMemory : DispatchProxy
    {
        internal const long Bytes = 9L << 30;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod!.Name == nameof(IBackend.FreeMemoryBytes) ? Bytes : throw new NotSupportedException(targetMethod.Name);
    }
}
