using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class VulkanActivationScaleTests
{
    [VulkanDeviceFact]
    public void E4M3PreservesFiniteInputsAcrossTheReciprocalBoundary()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        (int Peak, int Scale, byte HalfCode, byte PeakCode)[] cases =
        [
            (0, 0x3f800000, 0x80, 0),
            (1, 1, 0x80, 0x38),
            (224, 1, 0xee, 0x76),
            (225, 1, 0xee, 0x76),
            (0x03e00003, 0x00200000, 0xf6, 0x7e),
            (0x03e00004, 0x00200001, 0xf6, 0x7e),
            (0x04dfffff, 0x007fffff, 0xf6, 0x7e),
            (0x43e00000, 0x3f800000, 0xf6, 0x7e),
        ];
        foreach ((int peakBits, int scaleBits, byte halfCode, byte peakCode) in cases)
        {
            // Only the second workgroup sees the peak.
            using Tensor input = new(new TensorShape(260), DType.F32);
            Fill(input.AsSpan<float>(), peakBits);
            (byte[] codes, float scale) = backend.QuantizeE4M3ForTest(input, 0);
            Assert.Equal(scaleBits, BitConverter.SingleToInt32Bits(scale));
            AssertRow(codes, halfCode, peakCode);
        }
    }

    [VulkanF16DeviceFact]
    public void StaticSubnormalScaleSaturatesF16ValuesAndPreservesSignedZero()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = new(new TensorShape(4), DType.F16);
        Half[] values = [Half.Zero, Half.NegativeZero, Half.One, Half.NegativeOne];
        values.CopyTo(input.AsSpan<Half>());
        (byte[] codes, _) = backend.QuantizeE4M3ForTest(input, BitConverter.Int32BitsToSingle(0x00200000));
        Assert.Equal(new byte[] { 0, 0x80, 0x7e, 0xfe }, codes);
    }

    [VulkanDeviceFact]
    public void Int8PacksTinyAndOrdinaryRowsWithIndependentScales()
    {
        const int width = 260;
        (int Peak, int Scale, sbyte HalfCode, sbyte PeakCode)[] cases =
        [
            (0, 0x3f800000, 0, 0),
            (1, 1, 0, 1),
            (63, 1, -32, 63),
            (64, 1, -32, 64),
            (0x02fdffff, 0x00200000, -63, 127),
            (0x02fe0000, 0x00200000, -64, 127),
            (0x02fe0001, 0x00200000, -64, 127),
            (0x03fdffff, 0x007fffff, -64, 127),
            (0x42fe0000, 0x3f800000, -64, 127),
        ];
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = new(new TensorShape(cases.Length, width), DType.F32);
        for (int row = 0; row < cases.Length; row++)
            Fill(input.AsSpan<float>().Slice(row * width, width), cases[row].Peak);
        byte[] packed = backend.QuantizeInt8RowsForTest(input);
        for (int row = 0; row < cases.Length; row++)
        {
            int scaleOffset = cases.Length * width + row * sizeof(float);
            Assert.Equal(cases[row].Scale, BitConverter.ToInt32(packed, scaleOffset));
            AssertRow(packed.AsSpan(row * width, width), unchecked((byte)cases[row].HalfCode), (byte)cases[row].PeakCode);
        }
    }

    private static void Fill(Span<float> input, int peakBits)
    {
        input.Clear();
        float peak = BitConverter.Int32BitsToSingle(peakBits);
        input[1] = -peak * 0.5f;
        input[^1] = peak;
    }

    private static void AssertRow(ReadOnlySpan<byte> codes, byte halfCode, byte peakCode)
    {
        for (int i = 0; i < codes.Length; i++)
        {
            byte expected = i == 1 ? halfCode : i == codes.Length - 1 ? peakCode : (byte)0;
            Assert.Equal(expected, codes[i]);
        }
    }
}
