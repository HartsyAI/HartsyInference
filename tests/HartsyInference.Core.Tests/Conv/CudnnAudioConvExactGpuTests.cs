using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>Exact and default audio plans must remain separate when a backend is reused.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudnnAudioConvExactGpuTests
{
    [CudaDeviceFact]
    public void ExactPlansMatchCpuAndDoNotReplaceDefaultPlans()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        CpuBackend cpu = new();
        using Tensor input = RandomTensor(new TensorShape(1, 8, 17), 1);
        using Tensor forwardWeight = RandomTensor(new TensorShape(12, 8, 3), 2);
        using Tensor transposeWeight = RandomTensor(new TensorShape(8, 12, 4), 3);
        using Tensor referenceForward = new(new TensorShape(1, 12, 17), DType.F32);
        using Tensor referenceTranspose = new(new TensorShape(1, 12, 34), DType.F32);
        cpu.Conv1d(referenceForward, input, forwardWeight, null, 1, 2, 0, 1, 1);
        cpu.ConvTranspose1d(referenceTranspose, input, transposeWeight, null, 2, 0, 2, 1, 1);

        Run(exact: false);
        long defaultPlans = cuda.CudnnConvPlanStats.PlanBuilds;
        Assert.True(cuda.CudnnConvEngaged);
        Run(exact: true);
        long exactPlans = cuda.CudnnConvPlanStats.PlanBuilds;
        Assert.False(cuda.CudnnAudioExactDead);
        Assert.True(exactPlans >= defaultPlans + 2, "Exact forward and transpose plans were not separately built.");
        Run(exact: false);
        Assert.Equal(exactPlans, cuda.CudnnConvPlanStats.PlanBuilds);

        void Run(bool exact)
        {
            using IDisposable scope = KnobProfileScope.Push(KnobProfile.Create("test").With(EngineKnobs.AudioConvExact, exact));
            using Tensor forward = new(referenceForward.Shape, DType.F32);
            using Tensor transpose = new(referenceTranspose.Shape, DType.F32);
            cuda.Conv1d(forward, input, forwardWeight, null, 1, 2, 0, 1, 1);
            cuda.ConvTranspose1d(transpose, input, transposeWeight, null, 2, 0, 2, 1, 1);
            if (!exact) return;
            AssertClose(referenceForward, forward);
            AssertClose(referenceTranspose, transpose);
        }
    }

    private static Tensor RandomTensor(TensorShape shape, int seed)
    {
        Tensor tensor = new(shape, DType.F32);
        Random random = new(seed);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() - 0.5);
        return tensor;
    }

    private static void AssertClose(Tensor expected, Tensor actual)
    {
        ReadOnlySpan<float> a = expected.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++) Assert.True(Math.Abs(a[i] - b[i]) < 1e-4f, $"Sample {i}: {a[i]} vs {b[i]}");
    }
}
