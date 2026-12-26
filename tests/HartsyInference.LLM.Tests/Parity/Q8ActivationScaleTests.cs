using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Check Q8_1 codes and both sidecars over the full finite FP32 exponent range.</summary>
[Trait("Category", "GpuIntegration")]
[Collection("AttentionSemantics")]
public sealed class Q8ActivationScaleTests
{
    [CudaTheory]
    [InlineData("standalone")]
    [InlineData("glu")]
    [InlineData("norm-reference")]
    [InlineData("norm-fast")]
    [InlineData("norm-wide")]
    public unsafe void FiniteBlocksPreserveCodesScaleAndSum(string producer)
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("q8-scales")
            .With(EngineKnobs.NormFast, true).With(EngineKnobs.NormWide, producer == "norm-wide"));
        using CudaContext context = new();
        using CudaStream stream = new();
        using CudaKernels kernels = new(CudaPtxDirectory.Resolve(), context);
        kernels.ForceReferenceNorm = producer == "norm-reference";

        // A partial final CTA for standalone and GLU. Norm variants use a full 512-element row.
        float edge = MathF.ScaleB(127f, -128);
        float[] maxima = [0, float.Epsilon, 63 * float.Epsilon, 64 * float.Epsilon, MathF.ScaleB(1, -122),
            MathF.BitDecrement(edge), edge, MathF.BitIncrement(edge), MathF.ScaleB(1, -121), 1, 127, 0.1f,
            1.5f, MathF.ScaleB(1, 64), MathF.ScaleB(1, 127), float.MaxValue];
        if (producer is "standalone" or "glu")
            maxima = [.. maxima, .. Enumerable.Range(-149, 277).Select(e => MathF.ScaleB(1, e))];
        int width = maxima.Length * 32;
        float[] input = new float[2 * width];
        Array.Fill(input, 1f, 0, width);
        for (int block = 0; block < maxima.Length; block++)
        {
            float m = maxima[block];
            float[] values = [m, -m, m / 2, -m / 2, m / 4, -m / 16, m / 8, 0];
            values.CopyTo(input, width + block * 32);
        }

        float[] output = input[width..];
        sbyte[] codes = new sbyte[width];
        float[] scales = new float[maxima.Length], sums = new float[maxima.Length];
        nuint bytes = (nuint)(width * sizeof(float)), sidecarBytes = (nuint)(maxima.Length * sizeof(float));
        ulong[] buffers = new ulong[5];
        try
        {
            ulong source = buffers[0] = CudaMemory.AllocatePersistent(2 * bytes);
            ulong result = buffers[1] = CudaMemory.AllocatePersistent(bytes);
            ulong q = buffers[2] = CudaMemory.AllocatePersistent((nuint)width);
            ulong d = buffers[3] = CudaMemory.AllocatePersistent(sidecarBytes);
            ulong s = buffers[4] = CudaMemory.AllocatePersistent(sidecarBytes);
            fixed (float* p = input) CudaMemory.CopyHostToDevice(source, p, 2 * bytes);
            ulong weights = source + (ulong)bytes;
            if (producer == "standalone")
                kernels.LaunchQuantizeActivationQ8_1(q, d, s, weights, 1, width, stream.Handle);
            else if (producer == "glu")
                kernels.LaunchGluActQ8(result, q, d, s, source, 1, width, false, stream.Handle);
            else
                kernels.LaunchRmsNormQ8(result, q, d, s, source, weights, width, 1, 1e-6f, stream.Handle);
            stream.Synchronize();
            if (producer != "standalone")
                fixed (float* p = output) CudaMemory.CopyDeviceToHost(p, result, bytes);
            fixed (sbyte* p = codes) CudaMemory.CopyDeviceToHost(p, q, (nuint)width);
            fixed (float* p = scales) CudaMemory.CopyDeviceToHost(p, d, sidecarBytes);
            fixed (float* p = sums) CudaMemory.CopyDeviceToHost(p, s, sidecarBytes);
        }
        finally
        {
            foreach (ulong buffer in buffers)
                if (buffer != 0) CudaMemory.Free(buffer);
        }

        // Check the actual fused FP32 output so activation and reduction rounding are independent of this test.
        Assert.True(output[4 * 32] > 0);
        for (int block = 0; block < maxima.Length; block++)
        {
            ReadOnlySpan<float> values = output.AsSpan(block * 32, 32);
            float peak = 0;
            foreach (float value in values) peak = Math.Max(peak, Math.Abs(value));
            Assert.True(float.IsFinite(peak));
            float scale = peak == 0 ? 0 : Math.Max(float.Epsilon, peak / 127f);
            Assert.Equal(BitConverter.SingleToInt32Bits(scale), BitConverter.SingleToInt32Bits(scales[block]));
            float inverse = scale > 0 ? 1f / scale : 0;
            int sum = 0;
            for (int lane = 0; lane < 32; lane++)
            {
                // Preserve legacy rounding whenever the reciprocal is representable.
                float scaled = float.IsFinite(inverse) ? values[lane] * inverse : values[lane] / scale;
                int expected = Math.Clamp((int)MathF.Round(scaled), -127, 127);
                Assert.Equal(expected, (int)codes[block * 32 + lane]);
                sum += expected;
            }
            Assert.Equal((float)sum, sums[block]);
        }
    }
}
