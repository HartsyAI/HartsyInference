using System.Runtime.CompilerServices;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Gemm;

/// <summary>Independent FP8 codebooks exercise tensor casts and the actual GPU dispatcher.</summary>
public sealed class Fp8TensorCastTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CpuRoundsOnceToNearestEven(bool e5) => CheckEncoding(e5, null);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CpuDecodesEveryByteIncludingScaledWeights(bool e5)
    {
        CheckDecoding(e5, null, 1f);
        CheckDecoding(e5, null, 0.5f);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaRoundsE4M3OnceToNearestEven()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        CheckEncoding(false, cuda);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaRoundsE5M2OnceToNearestEven()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        CheckEncoding(true, cuda);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaDecodesEveryByteIncludingBf16TailsAndOffsets()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        foreach (bool e5 in new[] { false, true })
        {
            CheckDecoding(e5, cuda, 1f);
            byte[] codes = Enumerable.Range(0, 261).Select(i => (byte)i).ToArray();
            foreach ((bool force, int offset) in new[] { (false, 0), (true, 0), (false, 1) })
            {
                cuda.ForceFp8Bf16CastLadderForTest = force;
                ushort[] actual = cuda.CastFp8ToBf16BitsForTest(codes, Format(e5), offset);
                for (int i = 0; i < codes.Length; i++)
                    CheckValue(Decode(codes[i], e5), Bf16(actual[i]));
            }
        }
    }

    private static DType Format(bool e5) => e5 ? DType.F8E5M2 : DType.F8E4M3;

    private static float Bf16(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);

    private static void CheckDecoding(bool e5, CudaBackend? cuda, float scale)
    {
        using Tensor input = new(new TensorShape(256), Format(e5));
        input.Fp8ScaleFactor = scale;
        for (int i = 0; i < 256; i++) input.AsSpan<byte>()[i] = (byte)i;
        foreach (DType dtype in new[] { DType.F32, DType.F16, DType.BF16 })
        {
            using Tensor result = Cast(cuda, input, dtype);
            for (int i = 0; i < 256; i++)
            {
                float actual = dtype == DType.F32 ? result.AsReadOnlySpan<float>()[i]
                    : dtype == DType.F16 ? (float)result.AsReadOnlySpan<Half>()[i] : Bf16(result.AsReadOnlySpan<ushort>()[i]);
                CheckValue(Decode((byte)i, e5) * scale, actual);
            }
        }
    }

    private static void CheckValue(float expected, float actual)
    {
        if (float.IsNaN(expected)) Assert.True(float.IsNaN(actual));
        else Assert.Equal(BitConverter.SingleToUInt32Bits(expected), BitConverter.SingleToUInt32Bits(actual));
    }

    // Include the legacy +/-480 weight codes on decode only. Encoding E4M3 saturates at 448.
    private static float Decode(byte code, bool e5)
    {
        int width = e5 ? 2 : 3;
        int bias = e5 ? 15 : 7;
        int exponent = (code & 127) >> width;
        int mantissa = code & ((1 << width) - 1);
        if (e5 && exponent == 31)
            return mantissa == 0 ? (code < 128 ? float.PositiveInfinity : float.NegativeInfinity) : float.NaN;
        int significand = exponent == 0 ? mantissa : (1 << width) + mantissa;
        float value = MathF.ScaleB(significand, Math.Max(1, exponent) - bias - width);
        return code < 128 ? value : -value;
    }

    private static void CheckEncoding(bool e5, CudaBackend? cuda)
    {
        float[] grid = Enumerable.Range(0, e5 ? 124 : 127).Select(i => Decode((byte)i, e5)).ToArray();
        foreach (DType dtype in new[] { DType.F16, DType.BF16, DType.F32 })
        {
            float[] values = dtype == DType.F32 ? Midpoints(grid) : new float[65536];
            using Tensor input = new(new TensorShape(values.Length), dtype);
            if (dtype == DType.F32) values.CopyTo(input.AsSpan<float>());
            else
            {
                Span<ushort> bits = input.AsSpan<ushort>();
                for (int i = 0; i < values.Length; i++)
                {
                    bits[i] = (ushort)i;
                    values[i] = dtype == DType.F16 ? (float)BitConverter.UInt16BitsToHalf(bits[i]) : Bf16(bits[i]);
                }
            }
            using Tensor output = Cast(cuda, input, Format(e5));
            ReadOnlySpan<byte> codes = output.AsReadOnlySpan<byte>();
            int wrong = 0;
            string? first = null;
            for (int i = 0; i < values.Length; i++)
            {
                byte expected = Nearest(values[i], grid, e5);
                if (codes[i] == expected) continue;
                first ??= $"{dtype} {values[i]:R} to {Format(e5)} expected {expected:X2}, got {codes[i]:X2}";
                wrong++;
            }
            Assert.True(wrong == 0, $"{wrong} mismatches. First {first}");
        }
    }

    private static float[] Midpoints(float[] grid)
    {
        List<float> values = [0f, -0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.MaxValue];
        for (int i = 1; i <= grid.Length; i++)
        {
            float mid = i < grid.Length ? (grid[i - 1] + grid[i]) / 2 : grid[^1] + (grid[^1] - grid[^2]) / 2;
            foreach (float f in new[] { MathF.BitDecrement(mid), mid, MathF.BitIncrement(mid) })
            {
                values.Add(f);
                values.Add(-f);
            }
        }
        return values.ToArray();
    }

    private static byte Nearest(float value, float[] grid, bool e5)
    {
        int sign = float.IsNegative(value) ? 128 : 0;
        if (float.IsNaN(value)) return (byte)(sign | (e5 ? 126 : 127));
        float magnitude = MathF.Abs(value);
        if (e5 && magnitude >= 61440f) return (byte)(sign | 124);
        if (magnitude >= grid[^1]) return (byte)(sign | (grid.Length - 1));
        int index = Array.BinarySearch(grid, magnitude);
        if (index >= 0) return (byte)(sign | index);
        int hi = ~index;
        float midpoint = (grid[hi - 1] + grid[hi]) / 2;
        return (byte)(sign | (magnitude > midpoint || (magnitude == midpoint && (hi & 1) == 0) ? hi : hi - 1));
    }

    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "CastOnGpu")]
    private static extern void CastOnGpu(CudaBackend cuda, ulong output, ulong input, DType from, DType to, long count);

    private static unsafe Tensor Cast(CudaBackend? cuda, Tensor input, DType dtype)
    {
        if (cuda == null) return input.CastTo(dtype);
        Tensor output = new(input.Shape, dtype);
        ulong source = 0, destination = 0;
        try
        {
            source = CudaMemory.AllocatePersistent(GpuTransferHelper.ByteSize(input));
            destination = CudaMemory.AllocatePersistent(GpuTransferHelper.ByteSize(output));
            CudaMemory.CopyHostToDevice(source, input.DataPointer, GpuTransferHelper.ByteSize(input));
            CastOnGpu(cuda, destination, source, input.DType, dtype, input.ElementCount);
            cuda.Sync();
            CudaMemory.CopyDeviceToHost(output.DataPointer, destination, GpuTransferHelper.ByteSize(output));
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
        finally
        {
            if (source != 0) CudaMemory.Free(source);
            if (destination != 0) CudaMemory.Free(destination);
        }
    }
}
