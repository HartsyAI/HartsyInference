using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[Trait("Category", "GpuIntegration")]
public sealed class CudaAffineNormStorageTests
{
    [CudaDeviceFact]
    public void MixedActivationAndAffineStorageMatchesCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        using Tensor x = new(new TensorShape([2, 4, 3, 5, 11]), DType.F32);
        for (int i = 0; i < x.ElementCount; i++) x.AsSpan<float>()[i] = ((13 * i % 47) - 23) / 16f;
        DType[] types = [DType.F32, DType.F16, DType.BF16];
        foreach (DType source in types)
        foreach (DType target in types)
        foreach (string op in new[] { nameof(IBackend.LayerNorm), nameof(IBackend.GroupNorm), nameof(IBackend.GroupNormSilu) })
        {
            int width = op == nameof(IBackend.LayerNorm) ? 11 : 4;
            using Tensor w = new(new TensorShape(width), DType.F32);
            using Tensor b = new(w.Shape, DType.F32);
            for (int i = 0; i < width; i++)
            {
                w.AsSpan<float>()[i] = 0.5f + i / 16f;
                b.AsSpan<float>()[i] = (i - 3) / 8f;
            }
            using Tensor? input = source == DType.F32 ? null : x.CastTo(source);
            DType affine = source == DType.F16 ? DType.BF16 : DType.F16;
            using Tensor weight = w.CastTo(affine);
            using Tensor bias = b.CastTo(affine);
            using Tensor expected = new(x.Shape, DType.F32);
            using Tensor output = new(x.Shape, target);
            Run(cpu, expected, x, w, b);
            Run(cuda, output, input ?? x, weight, bias);
            using Tensor? converted = target == DType.F32 ? null : output.CastTo(DType.F32);
            ReadOnlySpan<float> actual = (converted ?? output).AsReadOnlySpan<float>();
            ReadOnlySpan<float> reference = expected.AsReadOnlySpan<float>();
            float tolerance = source == DType.BF16 || target == DType.BF16 ? 0.02f
                : source == DType.F16 || target == DType.F16 ? 0.003f : 0.00001f;
            for (int i = 0; i < reference.Length; i++)
                Assert.True(MathF.Abs(actual[i] - reference[i]) <= tolerance,
                    $"{op} {source.Name} to {target.Name} at {i}: {actual[i]} vs {reference[i]}");

            void Run(IBackend backend, Tensor result, Tensor values, Tensor scale, Tensor shift)
            {
                const float eps = 1e-5f;
                if (op == nameof(IBackend.LayerNorm)) backend.LayerNorm(result, values, scale, shift, eps);
                else if (op == nameof(IBackend.GroupNorm)) backend.GroupNorm(result, values, scale, shift, 2, eps);
                else backend.GroupNormSilu(result, values, scale, shift, 2, eps);
            }
        }
    }

    [CudaDeviceFact]
    public void RebindingSharedResidentArgumentsKeepsResultsReadable()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using IBackend cpu = new CpuBackend();
        using Tensor x = new(new TensorShape(1, 8), DType.F32);
        using Tensor actual = new(x.Shape, DType.F32);
        using Tensor expected = new(x.Shape, DType.F32);
        using Tensor first = new(x.Shape, DType.F32);
        for (int i = 0; i < x.ElementCount; i++) x.AsSpan<float>()[i] = (i - 4) / 4f;
        cpu.LayerNorm(first, x, x, x, 1e-5f);
        cpu.GroupNorm(expected, first, first, first, 2, 1e-5f);
        cuda.LayerNorm(actual, x, x, x, 1e-5f);
        cuda.GroupNorm(actual, actual, actual, actual, 2, 1e-5f);
        for (int i = 0; i < x.ElementCount; i++)
            Assert.InRange(MathF.Abs(actual.AsReadOnlySpan<float>()[i] - expected.AsReadOnlySpan<float>()[i]), 0f, 0.0001f);
    }
}
