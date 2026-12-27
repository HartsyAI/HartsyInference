using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class WanVideoTextKvBudgetTests
{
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
