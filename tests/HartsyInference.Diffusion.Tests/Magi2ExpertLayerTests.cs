using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Gate and value ordering, asymmetric clipping and row boundaries for MAGI-2 experts.</summary>
public sealed class Magi2ExpertLayerTests
{
    [Fact]
    public void ClampsOnlyTheUpperGateAndBothSidesOfUp()
    {
        using CpuBackend backend = new();
        using Tensor paired = new(new TensorShape(2, 6), DType.F32);
        using Tensor result = new(new TensorShape(2, 3), DType.F32);
        ReadOnlySpan<float> input = [12, -10, 1, 20, -20, -1, 0, 2, -1, 1, -9, 0];
        input.CopyTo(paired.AsSpan<float>());
        Magi2ExpertLayer.Activate(backend, result, paired);
        ReadOnlySpan<float> expectedGate = [7, -10, 1, 0, 2, -1];
        ReadOnlySpan<float> expectedUp = [7, -7, -1, 1, -7, 0];
        for (int i = 0; i < expectedGate.Length; i++)
        {
            double gate = expectedGate[i];
            double expected = gate / (1 + Math.Exp(-1.702 * gate)) * (expectedUp[i] + 1);
            Assert.InRange(Math.Abs(result.AsReadOnlySpan<float>()[i] - expected), 0, 1e-5);
        }
    }

    [Fact]
    public void RejectsMismatchedRowsBeforeDispatch()
    {
        using CpuBackend backend = new();
        using Tensor paired = new(new TensorShape(2, 6), DType.F32);
        using Tensor result = new(new TensorShape(1, 6), DType.F32);
        Assert.Throws<ArgumentException>(() => Magi2ExpertLayer.Activate(backend, result, paired));
    }
}
