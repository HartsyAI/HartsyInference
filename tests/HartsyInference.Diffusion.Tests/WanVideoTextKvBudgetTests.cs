using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class WanVideoTextKvBudgetTests
{
    [Theory]
    [InlineData(0, 512)]
    [InlineData(1, 512)]
    [InlineData(2, 1024)]
    public void ProjectedRowsAgreeWithTheCacheForPlainAndBatchedPrompts(int batch, int rows)
    {
        using CpuBackend cpu = new();
        TensorShape shape = batch == 0 ? new TensorShape(512, 4) : new TensorShape(batch, 512, 4);
        using Tensor prompt = new(shape, DType.F32);
        using Tensor weight = new(new TensorShape(4, 4), DType.F32);
        Assert.Equal(rows, WanDitOps.TextRows(prompt));
        using Tensor projected = WanDitOps.TextEmbed(cpu, prompt, 4, weight, null, weight, null);
        Assert.Equal(new TensorShape(rows, 4), projected.Shape);
    }

    [Fact]
    public void TextRowsRejectsOverflowBeforeAllocatingTheProjection()
    {
        using Tensor prompt = new(new TensorShape(65536, 65536, 1), DType.F32);
        Assert.Throws<OverflowException>(() => WanDitOps.TextRows(prompt));
        Assert.Equal(0, prompt.OwnedHostBytes);
    }

    [Fact]
    public void PixVidChargesOnlyExecutedContextsAndWanStillChecksBothDevices()
    {
        using CpuBackend cpu = new();
        IBackend primary = ReportedVramBackend.Wrap(cpu, 20L << 30, 24L << 30, out _);
        using WanVideoTransformer transformer = new(WanVideoConfig.T2V_14B);
        using Tensor prompt = new(new TensorShape(1, 512, 4), DType.F32);
        using Tensor negative = new(new TensorShape(1, 640, 4), DType.F32);
        (int rows, int contexts) = PixelVideoPipeline.TextKvDimensions(prompt, null);
        Assert.Equal((512, 1), (rows, contexts));
        const long reserve = 1L << 30;
        long one = reserve + transformer.TextCrossAttentionKvBytes(512, 1, DType.F32);
        IDisposable? Pixel(long budget) =>
            WanVideoPipeline.OpenTextKvCache(transformer, primary, null, rows, reserve, DType.F32, budget, contexts);
        Assert.Null(Pixel(one - 1));
        using (Pixel(one)) Assert.True(transformer.TextCrossAttentionKvOpen);

        (rows, contexts) = PixelVideoPipeline.TextKvDimensions(prompt, negative);
        Assert.Equal((640, 2), (rows, contexts));
        long both = reserve + transformer.TextCrossAttentionKvBytes(640, 2, DType.F32);
        Assert.Null(Pixel(both - 1));
        using (Pixel(both)) Assert.True(transformer.TextCrossAttentionKvOpen);
        IBackend second = ReportedVramBackend.Wrap(cpu, both - 1, 24L << 30, out ReportedVramBackend telemetry);
        IDisposable? Wan() => WanVideoPipeline.OpenTextKvCache(transformer, primary, second, rows, reserve, DType.F32, both);
        Assert.Null(Wan());
        telemetry.FreeBytes = both;
        using (Wan()) Assert.True(transformer.TextCrossAttentionKvOpen);
    }

    [Fact]
    public void OptionalCacheFitsWithinTheExistingWorkspaceOrStaysClosed()
    {
        using CpuBackend cpu = new();
        IBackend backend = ReportedVramBackend.Wrap(cpu, 20L << 30, 24L << 30, out ReportedVramBackend telemetry);
        using WanVideoTransformer transformer = new(WanVideoConfig.T2V_14B);
        const int contexts = 2, rows = 512;
        const long tokens = 16384;
        long Reserve(DType branch) => WanVideoPipeline.WanActivationReserveBytes(tokens, transformer.Config.InnerDim, branch.SizeInBytes);
        long forecast = Reserve(DType.F32);
        long halfPeak = Reserve(DType.F16) + transformer.TextCrossAttentionKvBytes(rows, contexts, DType.F16);
        Assert.True(halfPeak < forecast);
        IDisposable? Open(DType branch, long? budget) =>
            WanVideoPipeline.OpenTextKvCache(transformer, backend, null, rows, Reserve(branch), branch, budget);

        Assert.Null(Open(DType.F32, forecast));
        Assert.Null(Open(DType.F16, halfPeak - 1));
        Assert.Null(Open(DType.F16, 0));
        Assert.False(transformer.TextCrossAttentionKvOpen);
        using (Open(DType.F16, forecast)) Assert.True(transformer.TextCrossAttentionKvOpen);
        Assert.False(transformer.TextCrossAttentionKvOpen);
        // A capped call does not change the next uncapped request.
        using (Open(DType.F32, null)) Assert.True(transformer.TextCrossAttentionKvOpen);
        telemetry.FreeBytes = halfPeak - 1;
        Assert.Null(Open(DType.F16, halfPeak));
        telemetry.FreeBytes = halfPeak;
        using (Open(DType.F16, halfPeak)) Assert.True(transformer.TextCrossAttentionKvOpen);
        Assert.False(transformer.TextCrossAttentionKvOpen);
    }
}
