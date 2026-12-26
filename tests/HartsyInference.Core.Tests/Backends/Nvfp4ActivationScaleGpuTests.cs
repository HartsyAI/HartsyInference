using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class Nvfp4ActivationScaleGpuTests
{
    [Nvfp4Theory]
    [InlineData(0, 0x3f800000, 0x00, 0x08, 0x00)]
    [InlineData(1, 1, 0x23, 0x08, 0x77)]
    [InlineData(0x00200000, 0x30c, 0x7e, 0x0d, 0x77)]
    [InlineData(0x40c00000, 0x3b124925, 0x7e, 0x0d, 0x77)]
    public void PacksZeroAndHalfPeakWithoutAnInfiniteMultiplier(
        int peakBits, int scaleBits, int blockCode, int firstByte, int otherBytes)
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor input = new(new TensorShape(1, 16), DType.F32);
        using Tensor packed = new(new TensorShape(1, 8), DType.U8);
        using Tensor scales = new(new TensorShape(128, 4), DType.F8E4M3);
        using Tensor scalars = new(new TensorShape(3), DType.F32);
        float peak = BitConverter.Int32BitsToSingle(peakBits);
        Span<float> values = input.AsSpan<float>();
        values.Fill(peak);
        values[0] = 0f;
        values[1] = -peak * 0.5f;

        backend.BlockQuantizeActivationForTest(packed, scales, scalars, input, 0.75f);
        backend.Sync();

        ReadOnlySpan<float> actual = scalars.AsReadOnlySpan<float>();
        Assert.Equal(scaleBits, BitConverter.SingleToInt32Bits(actual[0]));
        Assert.Equal(BitConverter.Int32BitsToSingle(scaleBits) * 0.75f, actual[1]);
        Assert.Equal(0f, actual[2]);
        ReadOnlySpan<byte> codes = packed.AsReadOnlySpan<byte>();
        Assert.Equal((byte)firstByte, codes[0]);
        for (int i = 1; i < codes.Length; i++) Assert.Equal((byte)otherBytes, codes[i]);
        ReadOnlySpan<byte> blockScales = scales.AsReadOnlySpan<byte>();
        Assert.Equal((byte)blockCode, blockScales[0]);
        for (int i = 1; i < blockScales.Length; i++) Assert.Equal((byte)0, blockScales[i]);
    }

    private sealed class Nvfp4TheoryAttribute : TheoryAttribute
    {
        public Nvfp4TheoryAttribute()
        {
            if (!CudaContext.IsAvailable())
            {
                Skip = "SKIPPED: CUDA unavailable.";
                return;
            }
            using CudaContext context = new();
            if (context.Sm < 80) Skip = "SKIPPED: block quantization requires SM80 or newer.";
        }
    }
}
