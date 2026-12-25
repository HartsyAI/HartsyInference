using System.Buffers.Binary;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Workgroup reductions with contributions in the last subgroup and the next loop iteration.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VulkanSubgroupTests
{
    [VulkanDeviceFact]
    public void RowReductionsIncludeLateLanes()
    {
        const int width = 277;
        const float eps = 1e-5f;
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = new(new TensorShape(1, 1, width), DType.F32);
        using Tensor weight = new(new TensorShape(width), DType.F32);
        using Tensor gamma = new(new TensorShape(1), DType.F32);
        using Tensor beta = new(new TensorShape(1), DType.F32);
        input.AsSpan<float>().Clear();
        input.AsSpan<float>()[255] = 16f;
        input.AsSpan<float>()[270] = -8f;
        weight.AsSpan<float>().Fill(1f);
        gamma.AsSpan<float>().Clear();
        beta.AsSpan<float>().Clear();

        using Tensor rms = new(input.Shape, DType.F32);
        using Tensor layer = new(input.Shape, DType.F32);
        backend.RmsNorm(rms, input, weight, eps);
        backend.AdaInstanceNorm1d(layer, input, gamma, beta, eps);
        Check(rms, NormKind.RmsNorm);
        Check(layer, NormKind.LayerNorm);
        foreach (NormKind kind in new[] { NormKind.LayerNorm, NormKind.RmsNorm, NormKind.L2Norm })
        {
            using Tensor result = new(input.Shape, DType.F32);
            backend.NormModulate(NormModulateCall.Rows(result, input, kind, eps));
            Check(result, kind);
        }

        static void Check(Tensor tensor, NormKind kind)
        {
            double mean = kind == NormKind.LayerNorm ? 8.0 / width : 0.0;
            double variance = 320.0 / width - mean * mean;
            double inverse = 1.0 / Math.Sqrt(variance + (kind == NormKind.L2Norm ? 0 : eps));
            ReadOnlySpan<float> actual = tensor.AsReadOnlySpan<float>();
            for (int i = 0; i < width; i++)
            {
                double x = i == 255 ? 16.0 : i == 270 ? -8.0 : 0.0;
                double expected = (x - mean) * inverse;
                Assert.InRange(Math.Abs(actual[i] - expected), 0, 2e-6 * Math.Max(1.0, Math.Abs(expected)));
            }
        }
    }

    [VulkanDeviceFact]
    public void SplitQ5GemvKeepsEveryActivationAndOutputRow()
    {
        const int m = 3, n = 37, k = 1024;
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = new(new TensorShape(m, k), DType.F32);
        using Tensor weight = new(new TensorShape(n, k), DType.Q5_0);
        using Tensor output = new(new TensorShape(m, n), DType.F32);
        for (int row = 0; row < m; row++) input.AsSpan<float>().Slice(row * k, k).Fill(row + 1);
        int blocks = k / DType.Q5_0.BlockElementCount;
        int bytes = DType.Q5_0.BlockByteSize;
        for (int row = 0; row < n; row++)
        {
            for (int b = 0; b < blocks; b++)
            {
                Span<byte> block = weight.AsSpan<byte>().Slice((row * blocks + b) * bytes, bytes);
                BinaryPrimitives.WriteHalfLittleEndian(block, Half.One);
                // The high bit cancels the Q5_0 zero point so each nibble is its decoded value.
                block.Slice(2, 4).Fill(0xff);
                block[6..].Fill((byte)(0x11 * (row % 15 + 1)));
            }
        }

        backend.Linear(output, input, weight, null);

        Assert.Equal(1L, backend.QuantGemvCount);
        Assert.Equal(Math.Min(4u, 128u / backend.Vk.SubgroupSize), backend.LastQuantGemvSplit);
        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                Assert.Equal((float)(k * (i + 1) * (j % 15 + 1)), actual[i * n + j]);
    }
}
