using System.Buffers.Binary;
using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class CpuExpertQuantizationTests
{
    [Theory]
    [InlineData(1, 1, 0)]
    [InlineData(63, 63, 65)]
    [InlineData(64, 64, 64)]
    [InlineData(127, 127, 64)]
    [InlineData(0x02fe0000, 127, 64)]
    [InlineData(0x02fe0004, 127, 63)]
    public void TinyFiniteBlockPreservesSignsZerosAndMagnitudes(int peakBits, int peakCode, int downCode)
    {
        const int hidden = 64, intermediate = 32, blockBytes = 34;
        byte[] gate = new byte[intermediate * 2 * blockBytes];
        byte[] up = new byte[gate.Length];
        byte[] down = new byte[hidden * blockBytes];
        for (int i = 0; i < 4; i++)
        {
            SetBlock(gate, 2 * i, 32768, i, 1);
            SetBlock(up, 2 * i + 1, 1, 0, 2);
            SetBlock(down, i, 1, i, 1);
        }

        float peak = BitConverter.Int32BitsToSingle(peakBits);
        float[] input = new float[hidden];
        input[0] = peak;
        input[1] = -peak;
        input[2] = peak * 0.5f;
        input[32] = 127f;

        // SiLU rounds to x/2 here. The second block supplies 254 so the down scale is exact.
        float unit = MathF.Max(float.Epsilon, peak / 127f) * 32768 * peakCode;
        float[] expected = new float[hidden];
        expected[0] = unit * 127;
        expected[1] = -expected[0];
        expected[2] = unit * downCode;
        float[] result = new float[hidden];
        CpuExpertKernels.ApplyScalar(ExpertProgram.Swiglu, DType.Q8_0, hidden, intermediate, gate, up, down, input, 1, result);
        Assert.Equal(expected, result);
        CpuExpertKernels.Apply(ExpertProgram.Swiglu, DType.Q8_0, hidden, intermediate, gate, up, down, input, 1, result);
        Assert.Equal(expected, result);
    }

    private static void SetBlock(byte[] matrix, int block, float scale, int column, byte code)
    {
        Span<byte> bytes = matrix.AsSpan(block * 34, 34);
        BinaryPrimitives.WriteHalfLittleEndian(bytes, (Half)scale);
        bytes[2 + column] = code;
    }
}
