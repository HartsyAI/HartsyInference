using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests;

/// <summary>The loaders widen a BF16 checkpoint through <see cref="TensorCasts"/> and own only the copies.</summary>
public sealed class TensorCastsOwnedTests
{
    [Fact]
    public void OnlyTheStoredBF16WeightsAreCopied()
    {
        using Tensor f32 = new(new TensorShape(2, 3, 3, 3), DType.F32);
        Span<float> values = f32.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 17 - 8) * 0.125f; // exact in BF16
        using Tensor stored = f32.CastTo(DType.BF16);
        using Tensor bias = new(new TensorShape(2), DType.F32);
        bias.AsSpan<float>().Clear();
        List<IDisposable> owned = [];

        Dictionary<string, Tensor> widened = TensorCasts.EnsureF32(
            new Dictionary<string, Tensor> { ["conv.weight"] = stored, ["conv.bias"] = bias }, owned);

        Assert.All(widened.Values, t => Assert.Equal(DType.F32, t.DType));
        Assert.Same(bias, widened["conv.bias"]);
        Assert.Same(widened["conv.weight"], Assert.Single(owned));
        foreach (IDisposable copy in owned) copy.Dispose();
    }
}
