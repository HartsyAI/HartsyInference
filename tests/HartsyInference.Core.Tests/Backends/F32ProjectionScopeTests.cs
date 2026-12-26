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

    [Fact]
    public void DenseF32KeepsMixedWeightsEligibleAndRestoresAfterAnException()
    {
        using CpuBackend first = new();
        using CpuBackend second = new();
        using (F32ProjectionScope.PreserveDenseF32(first))
        {
            Assert.True(Dense(first));
            Assert.False(Dense(second));
            Assert.False(Selected(first));
            Assert.False(Preserved(first));
            Assert.False(F32ProjectionScope.PreservesDenseF32(first, DType.F32, DType.BF16, DType.F32));
            Assert.False(F32ProjectionScope.PreservesDenseF32(first, DType.F16, DType.F32, DType.F32));
            Assert.False(F32ProjectionScope.PreservesDenseF32(first, DType.F32, DType.F32, DType.F16));
            Assert.Throws<InvalidOperationException>(FailNested);
            Assert.True(Dense(first));
            Assert.False(Dense(second));
        }
        Assert.False(Dense(first));

        static bool Dense(IBackend backend) => F32ProjectionScope.PreservesDenseF32(backend, DType.F32, DType.F32, DType.F32);

        void FailNested()
        {
            using F32ProjectionScope nested = F32ProjectionScope.PreserveDenseF32(second);
            Assert.True(Dense(second));
            throw new InvalidOperationException();
        }
    }

    [Fact]
    public void FloatingInputsOnlyProtectF32ActivationsOnTheIssuingThread()
    {
        using CpuBackend backend = new();
        using CpuBackend other = new();
        using (F32ProjectionScope.PreserveFloatingInputs(backend))
        {
            Assert.True(Preserved(backend));
            Assert.False(Preserved(other));
            Assert.False(Selected(backend));
            Assert.False(F32ProjectionScope.PreservesFloatingInputs(backend, DType.F16, DType.F32));
            Assert.False(F32ProjectionScope.PreservesFloatingInputs(backend, DType.F32, DType.F16));
            bool workerSelected = true;
            Thread worker = new(() => workerSelected = Preserved(backend));
            worker.Start();
            worker.Join();
            Assert.False(workerSelected);
        }
        Assert.False(Preserved(backend));
    }

    [Fact]
    public void FloatingInputsRestoreOnFailureWithoutOverridingExactGemm()
    {
        using CpuBackend first = new();
        using CpuBackend second = new();
        using (new F32ProjectionScope(first))
        {
            using (F32ProjectionScope.PreserveFloatingInputs(first))
            {
                Assert.True(Selected(first));
                Assert.Throws<InvalidOperationException>(FailNested);
                Assert.True(Preserved(first));
                Assert.False(Preserved(second));
            }
            Assert.True(Selected(first));
            Assert.False(Preserved(first));
        }
        Assert.False(Selected(first));

        void FailNested()
        {
            using F32ProjectionScope nested = F32ProjectionScope.PreserveFloatingInputs(second);
            Assert.True(Preserved(second));
            Assert.True(Selected(first));
            Assert.False(Selected(second));
            throw new InvalidOperationException();
        }
    }

    private static bool Preserved(IBackend backend) => F32ProjectionScope.PreservesFloatingInputs(backend, DType.F32, DType.F32);

    private static bool Selected(IBackend backend) => F32ProjectionScope.RequiresF32(backend, DType.F32, DType.F32);

    private static void Fail(IBackend backend)
    {
        using F32ProjectionScope scope = new(backend);
        Assert.True(Selected(backend));
        throw new InvalidOperationException();
    }
}
