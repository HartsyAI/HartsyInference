using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

public sealed class TensorRowPackingTests
{
    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("bf16")]
    public void ConcatenatePreservesStoredRows(string type)
    {
        DType dtype = type switch { "f32" => DType.F32, "f16" => DType.F16, _ => DType.BF16 };
        using Tensor first = new(new TensorShape(2, 3), dtype);
        using Tensor second = new(new TensorShape(1, 3), dtype);
        Span<byte> a = first.AsSpan<byte>();
        Span<byte> b = second.AsSpan<byte>();
        for (int i = 0; i < a.Length; i++) a[i] = (byte)(i + 1);
        for (int i = 0; i < b.Length; i++) b[i] = (byte)(i + 101);
        using Tensor packed = TensorRowPacking.Concatenate(first, second);
        Assert.Equal(new TensorShape(3, 3), packed.Shape);
        Assert.True(packed.AsReadOnlySpan<byte>()[..a.Length].SequenceEqual(a));
        Assert.True(packed.AsReadOnlySpan<byte>()[a.Length..].SequenceEqual(b));
    }

    [Fact]
    public void RejectsMismatchedRows()
    {
        using Tensor first = new(new TensorShape(1, 3), DType.F32);
        using Tensor second = new(new TensorShape(1, 4), DType.F32);
        Assert.Throws<ArgumentException>(() => TensorRowPacking.Concatenate(first, second));
    }
}
