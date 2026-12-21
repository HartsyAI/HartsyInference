using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class Fp8ActivationScaleGpuTests
{
    [ActivationTheory]
    [InlineData(0, 0x3f800000, 0x80, 0x00)]
    [InlineData(1, 1, 0x80, 0x38)]
    [InlineData(224, 1, 0xee, 0x76)]
    [InlineData(225, 1, 0xee, 0x76)]
    [InlineData(0x03dfffff, 0x00200000, 0xf6, 0x7e)]
    [InlineData(0x03e00000, 0x00200000, 0xf6, 0x7e)]
    [InlineData(0x03e00003, 0x00200000, 0xf6, 0x7e)]
    [InlineData(0x03e00004, 0x00200001, 0xf6, 0x7e)]
    [InlineData(0x43e00000, 0x3f800000, 0xf6, 0x7e)]
    public void QuantizesZeroAndHalfPeakAcrossTheReciprocalBoundary(
        int peakBits, int scaleBits, int negativeHalfCode, int peakCode)
    {
        const int count = 257;
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor input = new(new TensorShape(count), DType.F32);
        using Tensor codes = new(new TensorShape(count), DType.F8E4M3);
        using Tensor scale = new(new TensorShape(1), DType.F32);
        float peak = BitConverter.Int32BitsToSingle(peakBits);
        // Only the second reduction block contains the peak. The other values
        // expose zero times infinity and accidental saturation of half the peak.
        Span<float> values = input.AsSpan<float>();
        values.Clear();
        values[1] = -peak * 0.5f;
        values[^1] = peak;

        backend.Fp8QuantizeActivationForTest(codes, scale, input);
        backend.Sync();

        Assert.Equal(scaleBits, BitConverter.SingleToInt32Bits(scale.AsReadOnlySpan<float>()[0]));
        ReadOnlySpan<byte> actual = codes.AsReadOnlySpan<byte>();
        for (int i = 0; i < count; i++)
        {
            int expected = i == 1 ? negativeHalfCode : i == count - 1 ? peakCode : 0;
            Assert.Equal((byte)expected, actual[i]);
        }
    }

    private sealed class ActivationTheoryAttribute : TheoryAttribute
    {
        public ActivationTheoryAttribute()
        {
            if (!CudaContext.IsAvailable())
            {
                Skip = "SKIPPED: CUDA unavailable.";
                return;
            }
            using CudaContext context = new();
            if (context.Sm < 80) Skip = "SKIPPED: FP8 activation quantization requires SM80 or newer.";
        }
    }
}
