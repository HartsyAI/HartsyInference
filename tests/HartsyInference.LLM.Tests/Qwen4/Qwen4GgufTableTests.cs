using System.Runtime.InteropServices;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp n-gram table decode: an F32 table is copied, a quantized one goes through its GGUF codec, and a layout the codec cannot
/// decode whole is refused by name. The expected values are worked by hand from ggml's <c>kvalues_iq4nl</c> table.</summary>
public sealed unsafe class Qwen4GgufTableTests
{
    [Fact]
    public void DecodeTable_Iq4Nl_DecodesEachRowWithItsOwnScale()
    {
        // Two rows of 32 values, one 18-byte block each: [fp16 scale][16 nibble bytes]. Row 0 has scale 1 and nibbles 0 (low) and 1 (high);
        // row 1 has scale 2 and nibbles 0 (low) and 15 (high).
        byte* raw = (byte*)NativeMemory.AllocZeroed(36);
        try
        {
            WriteBlock(raw, scaleBits: 0x3C00, lowNibble: 0x0, highNibble: 0x1);
            WriteBlock(raw + 18, scaleBits: 0x4000, lowNibble: 0x0, highNibble: 0xF);
            using Tensor table = new(raw, new TensorShape(2, 32), DType.IQ4_NL);

            float[] values = Qwen4GgufWeights.DecodeTable(table);

            Assert.Equal(64, values.Length);
            for (int i = 0; i < 16; i++) Assert.Equal(-127f, values[i]);
            for (int i = 16; i < 32; i++) Assert.Equal(-104f, values[i]);
            for (int i = 32; i < 48; i++) Assert.Equal(-254f, values[i]);
            for (int i = 48; i < 64; i++) Assert.Equal(226f, values[i]);
        }
        finally
        {
            NativeMemory.Free(raw);
        }
    }

    [Fact]
    public void DecodeTable_F32_IsCopiedUnchanged()
    {
        float[] source = [1.5f, -2f, 3.25f, 4f];
        fixed (float* p = source)
        using (Tensor table = new(p, new TensorShape(2, 2), DType.F32))
        {
            float[] values = Qwen4GgufWeights.DecodeTable(table);
            Assert.Equal(source, values);
        }
    }

    [Fact]
    public void DecodeTable_RowsThatAreNotWholeBlocks_AreRefused()
    {
        // Two rows of 16 values make one 32-value block, which the rows do not each fill: the decode must refuse, not read across rows.
        byte* raw = (byte*)NativeMemory.AllocZeroed(18);
        try
        {
            using Tensor table = new(raw, new TensorShape(2, 16), DType.IQ4_NL);
            NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4GgufWeights.DecodeTable(table));
            Assert.Contains("not whole", ex.Message);
        }
        finally
        {
            NativeMemory.Free(raw);
        }
    }

    private static void WriteBlock(byte* block, ushort scaleBits, byte lowNibble, byte highNibble)
    {
        block[0] = (byte)(scaleBits & 0xFF);
        block[1] = (byte)(scaleBits >> 8);
        for (int i = 0; i < 16; i++) block[2 + i] = (byte)((highNibble << 4) | lowNibble);
    }
}
