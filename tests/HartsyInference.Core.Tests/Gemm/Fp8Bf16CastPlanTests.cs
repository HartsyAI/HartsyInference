using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;
using Route = HartsyInference.Cuda.CudaBackend.Fp8Bf16CastRoute;

namespace HartsyInference.Core.Tests.Gemm;

/// <summary>Pins <see cref="CudaBackend.PlanFp8Bf16Cast"/>: the in-place fp8 to BF16 cast is taken only on a card without native fp8 tensor
/// cores, with the optional kernel loaded, into a 16-byte aligned destination, and not under the test seam.</summary>
public sealed class Fp8Bf16CastPlanTests
{
    [Theory]
    [InlineData(80)]
    [InlineData(86)]
    [InlineData(87)]
    public void ACardWithoutNativeFp8TakesTheInPlaceCast(int sm) =>
        Assert.Equal(Route.InPlace, CudaBackend.PlanFp8Bf16Cast(CudaArch.HasFp8TensorCores(sm), hasInPlaceKernel: true, 0x1000, forceLadder: false));

    [Theory]
    [InlineData(89)]
    [InlineData(90)]
    [InlineData(100)]
    [InlineData(120)]
    public void ANativeFp8CardKeepsTheLadder(int sm) =>
        Assert.Equal(Route.Ladder, CudaBackend.PlanFp8Bf16Cast(CudaArch.HasFp8TensorCores(sm), hasInPlaceKernel: true, 0x1000, forceLadder: false));

    [Fact]
    public void WithoutTheKernelTheCastKeepsTheLadder() =>
        Assert.Equal(Route.Ladder, CudaBackend.PlanFp8Bf16Cast(nativeFp8Device: false, hasInPlaceKernel: false, 0x1000, forceLadder: false));

    [Fact]
    public void TheTestSeamForcesTheLadder() =>
        Assert.Equal(Route.Ladder, CudaBackend.PlanFp8Bf16Cast(nativeFp8Device: false, hasInPlaceKernel: true, 0x1000, forceLadder: true));

    [Theory]
    [InlineData(2ul)]
    [InlineData(8ul)]
    [InlineData(0x100Eul)]
    public void AnUnalignedDestinationKeepsTheLadder(ulong destination) =>
        Assert.Equal(Route.Ladder, CudaBackend.PlanFp8Bf16Cast(nativeFp8Device: false, hasInPlaceKernel: true, destination, forceLadder: false));

    [Fact]
    public void TheInPlaceRouteLogsAtInfo() =>
        Assert.Equal(("[Cuda] fp8->BF16 weight cast: in-place (SM 8.6).", false),
            CudaBackend.DescribeFp8Bf16Cast(Route.InPlace, 86, nativeFp8Device: false, hasInPlaceKernel: true, 0x1000, forceLadder: false));

    [Fact]
    public void TheLadderOnANativeFp8CardLogsAtInfo() =>
        Assert.Equal(("[Cuda] fp8->BF16 weight cast: ladder (SM 8.9; native fp8 card).", false),
            CudaBackend.DescribeFp8Bf16Cast(Route.Ladder, 89, nativeFp8Device: true, hasInPlaceKernel: true, 0x1000, forceLadder: false));

    [Theory]
    [InlineData(false, 0x1000ul, "no moe_prefill kernel")]
    [InlineData(true, 0x1002ul, "unaligned destination")]
    public void AFallbackToTheLadderWarnsWithItsReason(bool hasKernel, ulong destination, string reason) =>
        Assert.Equal(($"[Cuda] fp8->BF16 weight cast fell back to the slower ladder (SM 8.6; {reason}): it stages 6 bytes per element "
                + "through F16 and F32 buffers.", true),
            CudaBackend.DescribeFp8Bf16Cast(Route.Ladder, 86, nativeFp8Device: false, hasKernel, destination, forceLadder: false));

    [Fact]
    public void TheUnloadSummaryNamesCountsHostTimeAndPeakStagingPerRoute() =>
        Assert.Equal("[Cuda] fp8->BF16 weight casts this model: 200 in-place (12.5 ms host, peak staging 0 MB), 3 ladder (1.0 ms host, "
                + "peak staging 462.0 MB); host time is allocation and enqueue, not GPU time.",
            CudaBackend.DescribeFp8Bf16CastCounts(200, 3, 12.5, 1.0, 462L * 1024 * 1024));

    [Fact]
    public void ThePreloadTraceNamesTheWeightItsBytesAndTheDeviceReading()
    {
        using Tensor weight = new(new TensorShape(8192, 8192), DType.F8E4M3);
        string line = CudaBackend.DescribePreloadStep("[Cuda] preload #7", weight, "uploaded",
            new HartsyInference.Core.Backends.DeviceMemoryUsage(44L << 20, 11911L << 20, 96L << 20, 32L << 20, 9000L << 20, 0), 3L << 20);
        Assert.StartsWith("[Cuda] preload #7 F8_E4M3 [8192, 8192] ", line);
        Assert.Contains("requested 64 MB (67108864 B), uploaded; free 44 MB of 11911 MB, pool reserved 96 MB (used 32 MB), weights 9000 MB", line);
        Assert.Contains("; weights include cached casts 3 MB", line);
        Assert.EndsWith($"[free {44L << 20} B, pool reserved {96L << 20} B, pool used {32L << 20} B, weights {9000L << 20} B, casts {3L << 20} B]",
            line);
    }

    [Fact]
    public void TheAutoPromoteTraceNamesTheWeightAndTheFreeFigure()
    {
        using Tensor weight = new(new TensorShape(14336, 5376), DType.F8E4M3);
        long bytes = 14336L * 5376, free = 1508L << 20, total = 11911L << 20;
        string line = GpuTransferHelper.DescribeAutoPromote("refused", weight, (nuint)bytes, (nuint)free, (nuint)total);
        Assert.StartsWith("[Cuda] auto-promote refused: F8_E4M3 [14336, 5376] 73 MB (77070336 B); free 1508 MB of 11911 MB, headroom ", line);
    }

    [Fact]
    public void TheLadderKnobDefaultsOff() =>
        Assert.False(HartsyInference.Core.Configuration.EngineKnobs.Fp8CastLadder.Value);

    /// <summary>On a native-fp8 card an aligned per-tensor fp8 weight with an F32 activation passes the native GEMM gate, so its Linear
    /// never reaches the cast at all; a weight the gate refuses (marked to skip it) does, and keeps the ladder there.</summary>
    [Fact]
    public void ANativeFp8CardSendsTheFp8LinearToTheNativeGemmAndOtherwiseKeepsTheLadder()
    {
        using Tensor weight = new(new TensorShape(64, 128), DType.F8E4M3);
        Assert.True(CudaArch.HasFp8TensorCores(CudaArch.Ada));
        Assert.True(NativeFp8GemmGate.Takes(weight, DType.F32, DType.F32, 64, 128));
        weight.SkipNativeFp8Gemm = true;
        Assert.False(NativeFp8GemmGate.Takes(weight, DType.F32, DType.F32, 64, 128));
        Assert.Equal(Route.Ladder, CudaBackend.PlanFp8Bf16Cast(CudaArch.HasFp8TensorCores(CudaArch.Ada), hasInPlaceKernel: true, 0x1000, forceLadder: false));
    }
}
