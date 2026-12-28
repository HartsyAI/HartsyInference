using System.Runtime.InteropServices;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Mistral5;
using Xunit;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5Fp8KvCacheTests
{
    [Fact]
    public void WritesNativeLayoutWithIndependentPowerOfTwoScales()
    {
        float[] key = new float[Mistral5Fp8KvCache.HeadSize];
        float[] value = new float[key.Length];
        key.AsSpan(0, 128).Fill(1f);
        key[1] = 0.53125f;
        key.AsSpan(128).Fill(-2f);
        value.AsSpan(128).Fill(0.00390625f);
        byte[] row = new byte[Mistral5Fp8KvCache.RowBytes];

        Mistral5Fp8KvCache.WriteRow(row, key, value);

        Assert.Equal(528, row.Length);
        Assert.Equal((byte)0x78, row[0]);
        Assert.Equal((byte)0x70, row[1]);
        Assert.Equal((byte)0xf8, row[128]);
        Assert.Equal((byte)0, row[256]);
        Assert.Equal((byte)0x78, row[384]);
        Assert.Equal(new[] { 1f / 256, 1f / 128, 0f, 1f / 65536 }, MemoryMarshal.Cast<byte, float>(row.AsSpan(512)).ToArray());
    }

    [Fact]
    public void GathersOnlyRequestedPackedRowsInIndexOrder()
    {
        using Mistral5Fp8KvCache cache = new(3);
        using Tensor keys = new(new TensorShape(3, 256), DType.F32);
        using Tensor values = new(keys.Shape, DType.F32);
        for (int row = 0; row < 3; row++)
        {
            keys.AsSpan<float>().Slice(row * 256, 256).Fill(row + 1f);
            values.AsSpan<float>().Slice(row * 256, 256).Fill(-row - 1f);
        }
        cache.Append(0, keys, values);

        using Tensor selectedKeys = new(new TensorShape(2, 256), DType.F32);
        using Tensor selectedValues = new(selectedKeys.Shape, DType.F32);
        cache.Gather(selectedKeys, selectedValues, [2, 0]);

        Assert.Equal(3f, selectedKeys.AsReadOnlySpan<float>()[0]);
        Assert.Equal(1f, selectedKeys.AsReadOnlySpan<float>()[256]);
        Assert.Equal(-3f, selectedValues.AsReadOnlySpan<float>()[0]);
        Assert.Equal(-1f, selectedValues.AsReadOnlySpan<float>()[256]);
    }
}
