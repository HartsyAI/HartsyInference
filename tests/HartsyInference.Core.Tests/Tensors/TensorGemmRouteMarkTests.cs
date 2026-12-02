using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

/// <summary><see cref="Tensor.SkipNativeFp8Gemm"/> belongs to the weight, not to one tensor object: every view or copy of the same bytes
/// keeps it. A view that dropped it would send a text encoder's weight back to the native fp8 GEMM with nothing to show for it.</summary>
public sealed class TensorGemmRouteMarkTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ViewsAndCopiesKeepTheNativeFp8Mark(bool marked)
    {
        using Tensor weight = new(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = marked };
        using Tensor reshaped = weight.Reshape(new TensorShape(8, 8));
        using Tensor rows = weight.SliceRows(1, 2);
        using Tensor copy = weight.To(weight.Device);
        using Tensor relabelled = weight.ReinterpretAs(DType.U8, new TensorShape(4, 16));
        using Tensor window = weight.WithoutLowRankAdjunct(0, 2);
        using Tensor viewOfView = rows.Reshape(new TensorShape(32));

        Assert.Equal(marked, reshaped.SkipNativeFp8Gemm);
        Assert.Equal(marked, rows.SkipNativeFp8Gemm);
        Assert.Equal(marked, copy.SkipNativeFp8Gemm);
        Assert.Equal(marked, relabelled.SkipNativeFp8Gemm);
        Assert.Equal(marked, window.SkipNativeFp8Gemm);
        Assert.Equal(marked, viewOfView.SkipNativeFp8Gemm);
    }

    [Fact]
    public void IntoShapeKeepsTheNativeFp8Mark()
    {
        Tensor weight = new(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = true };
        weight.AsSpan<byte>().Clear();
        using Tensor moved = weight.IntoShape(new TensorShape(8, 8));

        Assert.True(moved.SkipNativeFp8Gemm);
    }
}
