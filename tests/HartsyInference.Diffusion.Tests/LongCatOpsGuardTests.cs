using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The allocation guards of <see cref="LongCatOps"/>: a fill that throws releases the tensor it was filling, and a rounding takes its input
/// and releases it. The failing backend call itself is not injected (CpuBackend is sealed); the guard's own contract is what is checked here.</summary>
public sealed class LongCatOpsGuardTests
{
    [Fact]
    public void AFillThatThrowsReleasesTheTensorItWasFilling()
    {
        Tensor? captured = null;
        Assert.Throws<InvalidOperationException>(() => LongCatOps.Fill(new TensorShape(2, 3), DType.F32, t =>
        {
            captured = t;
            throw new InvalidOperationException("injected");
        }));
        Assert.NotNull(captured);
        Assert.Throws<ObjectDisposedException>(() => captured!.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void AFillThatSucceedsReturnsTheFilledTensor()
    {
        using Tensor filled = LongCatOps.Fill(new TensorShape(2, 3), DType.F32, t => t.AsSpan<float>().Fill(4f));
        float[] values = filled.AsReadOnlySpan<float>().ToArray();
        Assert.All(values, v => Assert.Equal(4f, v));
    }

    [Fact]
    public void RoundOwnedWithRoundingReleasesItsInputAndReturnsTheRoundedValues()
    {
        using CpuBackend backend = new();
        Tensor input = new(new TensorShape(4), DType.F32);
        input.AsSpan<float>().Fill(1.0039f);
        using Tensor rounded = LongCatOps.RoundOwned(backend, input, on: true);
        Assert.Throws<ObjectDisposedException>(() => input.AsReadOnlySpan<float>().ToArray());
        float expected = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(1.0039f));
        Assert.All(rounded.AsReadOnlySpan<float>().ToArray(), v => Assert.Equal(expected, v));
    }

    [Fact]
    public void RoundOwnedWithoutRoundingKeepsTheInput()
    {
        using CpuBackend backend = new();
        using Tensor input = new(new TensorShape(4), DType.F32);
        Tensor same = LongCatOps.RoundOwned(backend, input, on: false);
        Assert.Same(input, same);
    }
}
