using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>CUDA <see cref="IBackend.RmsNorm"/> from an F32 residual into an F16 activation, the acoustic transformer's input norm
/// on an int8 base. The F32 kernel used to run for any F32 input and F32 weight, whatever the output dtype: it wrote 4-byte floats
/// into a half-sized F16 buffer and the result came back as NaN. It must match the CPU norm, rounded to F16, and stay finite.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudaRmsNormMixedDtypeTests(ITestOutputHelper log)
{
    private const int Tokens = 3, Width = 112;
    private const float Eps = 1e-6f;

    [CudaDeviceFact]
    public void AnF32InputNormWritesAnF16OutputThatMatchesTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using CpuBackend cpu = new();

        using Tensor input = new(new TensorShape(1, Tokens, Width), DType.F32);
        using Tensor weight = new(new TensorShape(Width), DType.F32);
        Span<float> x = input.AsSpan<float>();
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.37f) * 0.7f + (i % 7 == 0 ? 0.5f : 0f);
        Span<float> w = weight.AsSpan<float>();
        for (int i = 0; i < w.Length; i++) w[i] = 1f + 0.1f * MathF.Cos(i);

        using Tensor reference = new(new TensorShape(1, Tokens, Width), DType.F32);
        cpu.RmsNorm(reference, input, weight, Eps);

        using Tensor half = new(new TensorShape(1, Tokens, Width), DType.F16);
        cuda.RmsNorm(half, input, weight, Eps);
        using Tensor readback = new(new TensorShape(1, Tokens, Width), DType.F32);
        cuda.CastToF32(readback, half);

        ReadOnlySpan<float> got = readback.AsReadOnlySpan<float>();
        ReadOnlySpan<float> want = reference.AsReadOnlySpan<float>();
        float largest = 0f, worst = 0f;
        for (int i = 0; i < got.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"value {i} is not finite: {got[i]}");
            largest = MathF.Max(largest, MathF.Abs(want[i]));
            worst = MathF.Max(worst, MathF.Abs(got[i] - want[i]));
        }
        log.WriteLine($"F32 in, F16 out RmsNorm: worst {worst:G4} against a largest value of {largest:G4}");
        // F16 keeps 11 significant bits: a relative rounding of about 5e-4 per value, with a small absolute floor for values near zero.
        Assert.True(worst <= 2e-3f * largest + 1e-4f, $"worst difference {worst} is beyond the F16 rounding of {largest}");
    }
}
