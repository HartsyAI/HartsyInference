using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The released Wan VAEs are BF16 files and the CPU convolutions take F32 only, so the loader widens them.</summary>
public sealed class WanVideoLoaderVaeDtypeTests
{
    [Fact]
    public void BF16VaeWeightsAreWidenedAndTheCpuConvolutionTakesThem()
    {
        using Tensor f32 = new(new TensorShape(2, 3, 3, 3), DType.F32);
        Span<float> values = f32.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 17 - 8) * 0.125f; // exact in BF16
        using Tensor stored = f32.CastTo(DType.BF16);
        using Tensor bias = new(new TensorShape(2), DType.F32);
        bias.AsSpan<float>().Clear();
        List<IDisposable> owned = [];

        Dictionary<string, Tensor> widened = WanVideoLoader.WidenToF32(
            new Dictionary<string, Tensor> { ["conv.weight"] = stored, ["conv.bias"] = bias }, owned);

        Assert.All(widened.Values, t => Assert.Equal(DType.F32, t.DType));
        Assert.Same(bias, widened["conv.bias"]);
        Assert.Same(widened["conv.weight"], Assert.Single(owned));

        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(1, 3, 8, 8), DType.F32);
        input.AsSpan<float>().Fill(0.5f);
        using Tensor expected = new(new TensorShape(1, 2, 8, 8), DType.F32), actual = new(new TensorShape(1, 2, 8, 8), DType.F32);
        backend.Conv2D(expected, input, f32, bias, strideH: 1, strideW: 1, padH: 1, padW: 1);
        backend.Conv2D(actual, input, widened["conv.weight"], widened["conv.bias"], strideH: 1, strideW: 1, padH: 1, padW: 1);
        Assert.Equal(expected.AsSpan<float>().ToArray(), actual.AsSpan<float>().ToArray());
        foreach (IDisposable copy in owned) copy.Dispose();
    }
}
