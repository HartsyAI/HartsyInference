using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class F32ProjectionScopeTests
{
    [Fact]
    public void OnlyDenseF32PairsOnTheIssuingThreadAreSelected()
    {
        using CpuBackend backend = new();
        using CpuBackend other = new();
        using F32ProjectionScope scope = new(backend);
        Assert.True(Selected(backend));
        Assert.False(Selected(other));
        Assert.False(((IBackend)backend).HighPrecisionGemm);
        foreach (DType type in new[] { DType.F16, DType.BF16, DType.F8E4M3, DType.Q4_0, DType.I8 })
        {
            Assert.False(F32ProjectionScope.RequiresF32(backend, type, DType.F32));
            Assert.False(F32ProjectionScope.RequiresF32(backend, DType.F32, type));
        }
        bool workerSelected = true;
        Thread worker = new(() => workerSelected = Selected(backend));
        worker.Start();
        worker.Join();
        Assert.False(workerSelected);
    }

    [Fact]
    public void NestedScopesRestoreTheCallerAfterAnException()
    {
        using CpuBackend first = new();
        using CpuBackend second = new();
        Assert.False(Selected(first));
        using (new F32ProjectionScope(first))
        {
            using (new F32ProjectionScope(second, enabled: false))
                Assert.True(Selected(first));
            using (new F32ProjectionScope(first))
                Assert.True(Selected(first));
            Assert.Throws<InvalidOperationException>(() => Fail(second));
            Assert.True(Selected(first));
            Assert.False(Selected(second));
        }
        Assert.False(Selected(first));
    }

    private static bool Selected(IBackend backend) => F32ProjectionScope.RequiresF32(backend, DType.F32, DType.F32);

    private static void Fail(IBackend backend)
    {
        using F32ProjectionScope scope = new(backend);
        Assert.True(Selected(backend));
        throw new InvalidOperationException();
    }
}
