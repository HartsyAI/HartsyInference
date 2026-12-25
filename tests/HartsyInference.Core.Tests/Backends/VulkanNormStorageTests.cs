using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class VulkanNormStorageTests
{
    [VulkanDeviceFact]
    public void ClipNormCoversAllFramesAndPixels()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckNorms(backend, DType.F32, DType.F32);
    }

    [VulkanF16DeviceFact]
    public void NormsConvertToRequestedOutputStorage()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckNorms(backend, DType.F32, DType.F16);
        CheckNorms(backend, DType.F16, DType.F32);
        CheckNorms(backend, DType.F16, DType.BF16);
        CheckNorms(backend, DType.F32, DType.BF16);
        CheckNorms(backend, DType.F16, DType.F16);
    }

    private static void CheckNorms(IBackend backend, DType inputType, DType outputType)
    {
        using IBackend cpu = new CpuBackend();
        using Tensor input = new(new TensorShape([2, 4, 3, 5, 11]), DType.F32);
        using Tensor source = new(input.Shape, inputType);
        for (int i = 0; i < input.ElementCount; i++)
            input.AsSpan<float>()[i] = ((i * 13 % 47) - 23) / 16f;
        if (inputType == DType.F16) backend.CastToF16(source, input);
        else input.AsReadOnlySpan<float>().CopyTo(source.AsSpan<float>());

        string[] ops = [nameof(IBackend.GroupNorm), nameof(IBackend.GroupNormSilu), nameof(IBackend.LayerNorm), nameof(IBackend.RmsNorm)];
        foreach (string op in ops)
        {
            int width = op == nameof(IBackend.GroupNorm) || op == nameof(IBackend.GroupNormSilu) ? 4 : 11;
            using Tensor weight = new(new TensorShape(width), DType.F32);
            using Tensor bias = new(weight.Shape, DType.F32);
            for (int i = 0; i < width; i++)
            {
                weight.AsSpan<float>()[i] = 0.5f + i / 16f;
                bias.AsSpan<float>()[i] = (i - 3) / 8f;
            }
            using Tensor expected = new(input.Shape, DType.F32);
            using Tensor output = new(input.Shape, outputType);
            Run(cpu, expected, input);
            Run(backend, output, source);
            using Tensor? converted = outputType == DType.F32 ? null : output.CastTo(DType.F32);
            ReadOnlySpan<float> actual = (converted ?? output).AsReadOnlySpan<float>();
            ReadOnlySpan<float> reference = expected.AsReadOnlySpan<float>();
            float tolerance = outputType == DType.BF16 ? 0.02f : inputType == DType.F16 || outputType == DType.F16 ? 0.003f : 0.00001f;
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.True(MathF.Abs(actual[i] - reference[i]) <= tolerance,
                    $"{op} {inputType.Name}->{outputType.Name} at {i}: {actual[i]} vs {reference[i]}");
            }

            void Run(IBackend device, Tensor result, Tensor values)
            {
                const float eps = 1e-5f;
                if (op == nameof(IBackend.GroupNorm)) device.GroupNorm(result, values, weight, bias, 2, eps);
                else if (op == nameof(IBackend.GroupNormSilu)) device.GroupNormSilu(result, values, weight, bias, 2, eps);
                else if (op == nameof(IBackend.LayerNorm)) device.LayerNorm(result, values, weight, bias, eps);
                else device.RmsNorm(result, values, weight, eps);
            }
        }
    }
}
