using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests.Transformer;

public sealed class HostProjectionTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(37)]
    public void FloatingInputPolicyAppliesOnlyToDenseF32Weights(int rows)
    {
        using CpuBackend cpu = new();
        List<Tensor> ordinary = [];
        IBackend backend = ForwardingBackend.Create(cpu, (output, _, weight, _) =>
        {
            ordinary.Add(weight);
            output.AsSpan<float>().Clear();
            return true;
        });
        using Tensor dense = new(new TensorShape(4, 4), DType.F32);
        using Tensor half = new(new TensorShape(4, 4), DType.F16);
        dense.AsSpan<float>().Fill(0.5f);
        float[] x = new float[rows * 4];
        Array.Fill(x, 1f);

        float[] projected = HostOps.Project(backend, x, rows, 4, dense, 4, preserveF32Input: true);
        Assert.All(projected, value => Assert.Equal(2f, value));
        Assert.Empty(ordinary);
        HostOps.Project(backend, x, rows, 4, dense, 4);
        HostOps.Project(backend, x, rows, 4, half, 4, preserveF32Input: true);
        Assert.Collection(ordinary, weight => Assert.Same(dense, weight), weight => Assert.Same(half, weight));
    }
}
