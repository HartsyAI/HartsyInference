using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Tensors;

public sealed class W4A8ConvRotTests
{
    [Fact]
    public void PackedScaleLookupMatchesFloatPathForEveryScaleAndCode()
    {
        using Tensor packed = new(new TensorShape(257, 128), DType.I8);
        using Tensor scales = new(new TensorShape(257, 16), DType.F8E4M3);
        using Tensor levels = new(new TensorShape(16), DType.F32);
        Span<byte> codes = packed.AsSpan<byte>();
        for (int i = 0; i < codes.Length; i++)
            codes[i] = (byte)((2 * i & 15) | ((2 * i + 1 & 15) << 4));
        Span<byte> factors = scales.AsSpan<byte>();
        for (int i = 0; i < factors.Length; i++)
            factors[i] = (byte)i;
        for (int i = 0; i < 16; i++)
            levels.AsSpan<float>()[i] = i - 7.5f;

        using Tensor expanded = scales.CastTo(DType.F32);
        using Tensor expected = W4A8ConvRotCodec.DecodeToInt8(packed, expanded, levels, 16);
        using Tensor actual = W4A8ConvRotCodec.DecodeToInt8(packed, scales, levels, 16);
        Assert.True(expected.AsReadOnlySpan<byte>().SequenceEqual(actual.AsReadOnlySpan<byte>()));
    }
}
