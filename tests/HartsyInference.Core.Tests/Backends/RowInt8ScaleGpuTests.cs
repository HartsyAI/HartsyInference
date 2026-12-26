using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class RowInt8ScaleGpuTests
{
    private const int Columns = 32;

    [CudaDeviceFact]
    public void W8A8KeepsTinyRowsAndOrdinaryMultiplierRounding() => Check(FiniteRows(), rotate: false);

    [CudaDeviceFact]
    public void ConvRotQuantizesTheRotatedRowWithTheSameScaleRule() => Check(FiniteRows(), rotate: true);

    [CudaDeviceFact]
    public void HalfInputCanReachTinyValuesThroughSmoothQuant()
    {
        float[] values = new float[Columns];
        float peak = MathF.ScaleB(1f, -122);
        values[0] = peak;
        values[1] = peak / 2;
        values[2] = -peak / 16;
        Check(values, rotate: false, smooth: true);
    }

    private static float[] FiniteRows()
    {
        float edge = MathF.ScaleB(127f, -128);
        // The four-way sum in the rotation needs two bits of exponent headroom.
        float[] peaks = [0, 63 * float.Epsilon, 64 * float.Epsilon, MathF.BitDecrement(edge), edge,
            MathF.BitIncrement(edge), 0.1f, 127f, .. Enumerable.Range(-149, 275).Select(e => MathF.ScaleB(1f, e))];
        float[] values = new float[peaks.Length * Columns];
        for (int row = 0; row < peaks.Length; row++)
        {
            float m = peaks[row];
            float[] groups = [m, -m, m / 2, -m / 2, m / 4, -m / 16, 0, 0];
            for (int i = 0; i < groups.Length; i++)
                Array.Fill(values, groups[i], row * Columns + 4 * i, 4);
        }
        // Also exercise a nonconstant group where rotation changes the maximum.
        values[Columns + 1] = 0;
        return values;
    }

    private static unsafe void Check(float[] values, bool rotate, bool smooth = false)
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        CudaKernels kernels = Assert.IsType<CudaKernels>(backend.Kernels);
        int rows = values.Length / Columns;
        sbyte[] codes = new sbyte[values.Length];
        float[] scales = new float[rows];
        nuint bytes = (nuint)(values.Length * sizeof(float)), scaleBytes = (nuint)(rows * sizeof(float));
        ulong input = 0, q = 0, d = 0, inverse = 0;
        try
        {
            input = CudaMemory.AllocatePersistent(bytes);
            q = CudaMemory.AllocatePersistent((nuint)codes.Length);
            d = CudaMemory.AllocatePersistent(scaleBytes);
            if (smooth)
            {
                // SmoothQuant scales are positive. Keep sign and zero in the half input.
                Half[] signs = values.Select(x => (Half)Math.Sign(x)).ToArray();
                float[] factors = values.Select(x => x == 0 ? 1f : Math.Abs(x)).ToArray();
                inverse = CudaMemory.AllocatePersistent(bytes);
                fixed (Half* p = signs) CudaMemory.CopyHostToDevice(input, p, (nuint)(Columns * sizeof(Half)));
                fixed (float* p = factors) CudaMemory.CopyHostToDevice(inverse, p, bytes);
            }
            else
            {
                fixed (float* p = values) CudaMemory.CopyHostToDevice(input, p, bytes);
            }
            if (rotate)
                kernels.LaunchConvRotQuantRowwise(q, d, input, rows, Columns, 4, backend.Stream.Handle, false);
            else
                kernels.LaunchW8A8QuantRowwise(q, d, input, rows, Columns, backend.Stream.Handle, smooth, inverse);
            backend.Stream.Synchronize();
            fixed (sbyte* p = codes) CudaMemory.CopyDeviceToHost(p, q, (nuint)codes.Length);
            fixed (float* p = scales) CudaMemory.CopyDeviceToHost(p, d, scaleBytes);
        }
        finally
        {
            if (inverse != 0) CudaMemory.Free(inverse);
            if (d != 0) CudaMemory.Free(d);
            if (q != 0) CudaMemory.Free(q);
            if (input != 0) CudaMemory.Free(input);
        }

        if (rotate) Int8ConvRotCodec.ApplyRotationInPlace(values, 4);
        for (int row = 0; row < rows; row++)
        {
            ReadOnlySpan<float> source = values.AsSpan(row * Columns, Columns);
            float peak = 0;
            foreach (float v in source) peak = Math.Max(peak, Math.Abs(v));
            float scale = peak == 0 ? 1 : Math.Max(float.Epsilon, peak / 127f);
            Assert.Equal(BitConverter.SingleToInt32Bits(scale), BitConverter.SingleToInt32Bits(scales[row]));
            float multiplier = peak == 0 ? 0 : 127f / peak;
            for (int i = 0; i < Columns; i++)
            {
                float x = float.IsFinite(multiplier) ? source[i] * multiplier : source[i] / scale;
                Assert.Equal(Math.Clamp((int)MathF.Round(x), -127, 127), (int)codes[row * Columns + i]);
            }
        }
    }
}
