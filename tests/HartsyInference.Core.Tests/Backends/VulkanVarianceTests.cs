using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Vulkan affine normalization against a centered double-precision oracle.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VulkanVarianceTests
{
    [VulkanDeviceFact]
    public void GroupNormF32() => Check(DType.F32, grouped: true);

    [VulkanF16DeviceFact]
    public void GroupNormF16() => Check(DType.F16, grouped: true);

    [VulkanDeviceFact]
    public void GroupNormSiluF32() => Check(DType.F32, grouped: true, silu: true);

    [VulkanF16DeviceFact]
    public void GroupNormSiluF16() => Check(DType.F16, grouped: true, silu: true);

    [VulkanDeviceFact]
    public void LayerNormF32() => Check(DType.F32, grouped: false);

    [VulkanF16DeviceFact]
    public void LayerNormF16() => Check(DType.F16, grouped: false);

    private static void Check(DType dtype, bool grouped, bool silu = false)
    {
        const int width = 64;
        const float eps = 1e-5f;
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        using Tensor input = new(new TensorShape(4, 1, 1, width), dtype);
        using Tensor output = new(input.Shape, dtype);
        TensorShape affine = new(grouped ? 1 : width);
        using Tensor weight = new(affine, DType.F32);
        using Tensor bias = new(affine, DType.F32);
        weight.AsSpan<float>().Fill(1f);
        bias.AsSpan<float>().Clear();

        // Neighboring workgroups take different paths in the same dispatch.
        float[] values = new float[4 * width];
        Array.Fill(values, 1024f, 0, width);
        values[width - 1] = 1025f;
        for (int i = width; i < 2 * width; i++) values[i] = i % 2 == 0 ? -1f : 1f;
        Array.Fill(values, dtype == DType.F32 ? 1e20f : -1024f, 2 * width, width);
        float peak = dtype == DType.F32 ? 1e20f : 65504f;
        for (int i = 3 * width; i < values.Length; i++) values[i] = i % 2 == 0 ? peak : -peak;
        if (dtype == DType.F32) values.CopyTo(input.AsSpan<float>());
        else
        {
            Span<Half> halves = input.AsSpan<Half>();
            for (int i = 0; i < values.Length; i++) halves[i] = (Half)values[i];
        }

        if (silu) backend.GroupNormSilu(output, input, weight, bias, 1, eps);
        else if (grouped) backend.GroupNorm(output, input, weight, bias, 1, eps);
        else backend.LayerNorm(output, input, weight, bias, eps);

        for (int start = 0; start < values.Length; start += width)
        {
            double mean = 0, sum = 0;
            for (int j = 0; j < width; j++)
            {
                double delta = values[start + j] - mean;
                mean += delta / (j + 1);
                sum += delta * (values[start + j] - mean);
            }
            for (int i = start; i < start + width; i++)
            {
                double expected = (values[i] - mean) / Math.Sqrt(sum / width + eps);
                if (silu) expected /= 1 + Math.Exp(-expected);
                float actual = dtype == DType.F32
                    ? output.AsReadOnlySpan<float>()[i]
                    : (float)output.AsReadOnlySpan<Half>()[i];
                Assert.InRange(Math.Abs(actual - expected), 0, dtype == DType.F32 ? 2e-6 : 0.002);
            }
        }
    }
}
