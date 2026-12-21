using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;

namespace HartsyInference.Engine.Tests;

/// <summary>Every e4m3 code read by each CUDA decoder and by the Vulkan fp8 cast means what <c>torch.float8_e4m3fn</c> says it
/// means: 0x7F and 0xFF are NaN, ±448 the largest finite value. The plain fp8 cast (hand-written PTX), the NVFP4 block-scale
/// decode and the MXFP8 element decode (both <c>nvfp4_e4m3_decode</c> in block_scale.cuh) once read 0x7F as 480, the Vulkan
/// cast as 0. Synthetic bytes, no weights.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class E4m3CodeMeaningGpuTests
{
    [CudaDeviceFact]
    public void ThePlainFp8CastReadsEveryCodeAsTorchDoesOnBothRoutes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        byte[] codes = Enumerable.Range(0, 256).Select(code => (byte)code).ToArray();
        foreach (bool ladder in new[] { false, true })
        {
            cuda.ForceFp8Bf16CastLadderForTest = ladder;
            try
            {
                ushort[] bits = cuda.CastFp8ToBf16BitsForTest(codes, DType.F8E4M3);
                for (int code = 0; code < 256; code++)
                    AssertCode(code, BitConverter.Int32BitsToSingle(bits[code] << 16), $"fp8 cast, ladder={ladder}");
            }
            finally
            {
                cuda.ForceFp8Bf16CastLadderForTest = false;
            }
        }
    }

    /// <summary>128 rows × 2 blocks of 16: block <c>(r, c)</c> carries scale code <c>2r + c</c>, so the 256 blocks cover every code once.
    /// Every nibble is e2m1 1.0 and both scalars are 1, so each output is the decoded scale itself.</summary>
    [CudaDeviceFact]
    public void TheNvfp4BlockScaleDecodeReadsEveryCodeAsTorchDoes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        if (cuda.Kernels is not { HasNvfp4Kernels: true }) Assert.Fail("dequant_nvfp4_to_f16.ptx did not load.");
        const int Rows = 128, Cols = 32, PaddedCols = 4;
        byte[] packed = Enumerable.Repeat((byte)0x22, Rows * Cols / 2).ToArray();
        byte[] scales = new byte[Rows * PaddedCols];
        for (int r = 0; r < Rows; r++)
            for (int c = 0; c < 2; c++)
                scales[Nvfp4ResidentCodec.SwizzledScaleIndex(r, c, PaddedCols)] = (byte)(2 * r + c);
        ushort[] bits = cuda.DequantBlockScaledToF16BitsForTest(BlockScaleFormat.Nvfp4, packed, scales, Rows, Cols, PaddedCols);
        for (int r = 0; r < Rows; r++)
            for (int col = 0; col < Cols; col++)
                AssertCode(2 * r + col / 16, (float)BitConverter.UInt16BitsToHalf(bits[r * Cols + col]), $"nvfp4 scale, row {r} column {col}");
    }

    /// <summary>One row of the 256 codes as MXFP8 elements, every UE8M0 block scale 127 (2^0), so each output is the decoded code.</summary>
    [CudaDeviceFact]
    public void TheMxfp8ElementDecodeReadsEveryCodeAsTorchDoes()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        if (cuda.Kernels is not { HasMxfp8Kernels: true }) Assert.Fail("dequant_mxfp8_to_f16.ptx did not load.");
        const int Rows = 1, Cols = 256, PaddedCols = 8;
        byte[] codes = Enumerable.Range(0, 256).Select(code => (byte)code).ToArray();
        byte[] scales = Enumerable.Repeat((byte)127, 128 * PaddedCols).ToArray();
        ushort[] bits = cuda.DequantBlockScaledToF16BitsForTest(BlockScaleFormat.Mxfp8, codes, scales, Rows, Cols, PaddedCols);
        for (int code = 0; code < 256; code++)
            AssertCode(code, (float)BitConverter.UInt16BitsToHalf(bits[code]), "mxfp8 element");
    }

    /// <summary>The Vulkan fp8 cast (cast_f8e4m3_f16.comp.glsl), which once read 0x7F as 0: the NaN must survive the F16 store on the
    /// driver too.</summary>
    [VulkanF16DeviceFact]
    public void TheVulkanFp8CastReadsEveryCodeAsTorchDoes()
    {
        using VulkanBackend vulkan = GpuDevices.OpenVulkan();
        using Tensor codes = new(new TensorShape(256), DType.F8E4M3);
        Span<byte> bytes = codes.AsSpan<byte>();
        for (int i = 0; i < 256; i++) bytes[i] = (byte)i;
        using Tensor f16 = new(new TensorShape(256), DType.F16);
        vulkan.CastToF16(f16, codes);
        ReadOnlySpan<Half> values = f16.AsReadOnlySpan<Half>();
        for (int code = 0; code < 256; code++)
            AssertCode(code, (float)values[code], "Vulkan fp8 cast");
    }

    private static void AssertCode(int code, float actual, string what)
    {
        float expected = E4m3FnTorchTable.Values[code];
        if (float.IsNaN(expected))
            Assert.True(float.IsNaN(actual), $"{what}: code 0x{code:X2} decodes to {actual}, torch.float8_e4m3fn says NaN");
        else
            Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual),
                $"{what}: code 0x{code:X2} decodes to {actual}, torch.float8_e4m3fn says {expected}");
    }
}
