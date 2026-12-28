using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class PixVidHeadBudgetTests
{
    [Fact]
    public void ARoomyGpuCannotSpendTheCapOrDeviceReserveOnAdditionalFrames()
    {
        IReadOnlyList<(int Mid, int Out)> blocks = [(5120, 1024), (1024, 256), (256, 64), (64, 64)];
        long one = ConvPixelHead.WorkspaceBytes(blocks, 30, 52, 1);
        long two = ConvPixelHead.WorkspaceBytes(blocks, 30, 52, 2);
        const long held = 400L << 20, kv = 800L << 20, reserve = 1L << 30, roomy = 24L << 30;
        int Frames(long free, long workspace, long cached) => ConvPixelHead.ChunkFramesFor(blocks, 30, 52, 21,
            PixelVideoPipeline.HeadBudget(free, workspace, reserve, held + cached, 1L << 30), refuseBelowOneFrame: true);
        Assert.Equal(2, Frames(roomy, two + held + kv, kv));
        Assert.Equal(1, Frames(roomy, two + held + kv - 1, kv));
        Assert.Equal(2, Frames(two + held + reserve, roomy, 0));
        Assert.Equal(1, Frames(one + held + kv + reserve, roomy, kv));
        Assert.Throws<OutOfMemoryException>(() => Frames(one + held + kv + reserve - 1, roomy, kv));
        Assert.Throws<OutOfMemoryException>(() => PixelVideoPipeline.HeadBudget(held + reserve, roomy, reserve, held, 1));
    }
}
