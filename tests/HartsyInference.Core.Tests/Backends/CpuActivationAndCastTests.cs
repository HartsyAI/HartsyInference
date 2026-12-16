using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The CPU element-wise ops, activations, Snake and casts against their formulas, at lengths around the vector width so that both the vector loop and the
/// elements left after it are covered.</summary>
public sealed class CpuActivationAndCastTests
{
    private const int Batch = 2, Channels = 3;

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(11)]
    public void EachOp_FollowsItsFormula(int time)
    {
        TensorShape shape = new(Batch, Channels, time);
        using Tensor x = Ramp(shape, -2.3f, 0.17f), y = Ramp(shape, 1.1f, -0.05f), output = new(shape, DType.F32);
        using CpuBackend backend = new();

        Check(() => backend.Add(output, x, y), (a, b) => a + b, 0f);
        Check(() => backend.Mul(output, x, y), (a, b) => a * b, 0f);
        Check(() => backend.Scale(output, x, 1.5f), (a, _) => a * 1.5f, 0f);
        Check(() => backend.Clamp(output, x, -1f, 0.5f), (a, _) => Math.Clamp(a, -1f, 0.5f), 0f);
        Check(() => backend.LeakyRelu(output, x, 0.2f), (a, _) => a >= 0f ? a : 0.2f * a, 0f);
        Check(() => backend.Elu(output, x, 0.7f), (a, _) => a >= 0f ? a : 0.7f * (MathF.Exp(a) - 1f), 1e-6f);
        Check(() => backend.Tanh(output, x), (a, _) => MathF.Tanh(a), 1e-6f);
        Check(() => backend.Sigmoid(output, x), (a, _) => 1f / (1f + MathF.Exp(-a)), 1e-6f);
        Check(() => backend.Silu(output, x), (a, _) => a / (1f + MathF.Exp(-a)), 1e-6f);
        Check(() => backend.Gelu(output, x), (a, _) => 0.5f * a * (1f + MathF.Tanh(MathF.Sqrt(2f / MathF.PI) * (a + 0.044715f * a * a * a))), 1e-6f);

        void Check(Action run, Func<float, float, float> formula, float tolerance)
        {
            output.AsSpan<float>().Fill(float.NaN);
            run();
            for (int i = 0; i < output.ElementCount; i++)
                Assert.InRange(output.AsReadOnlySpan<float>()[i] - formula(x.AsReadOnlySpan<float>()[i], y.AsReadOnlySpan<float>()[i]), -tolerance, tolerance);
        }
    }

    [Fact]
    public void Snake_UsesEachChannelsOwnAlphaInEveryBatch()
    {
        const int Time = 7;
        TensorShape shape = new(Batch, Channels, Time);
        using Tensor x = Ramp(shape, -1.9f, 0.11f), alpha = Ramp(new TensorShape(Channels), 0.5f, 0.75f), output = new(shape, DType.F32);
        using CpuBackend backend = new();

        backend.Snake(output, x, alpha, null);

        for (int i = 0; i < output.ElementCount; i++)
        {
            float value = x.AsReadOnlySpan<float>()[i], a = alpha.AsReadOnlySpan<float>()[i / Time % Channels], sine = MathF.Sin(a * value);
            Assert.Equal(value + sine * sine / a, output.AsReadOnlySpan<float>()[i], 1e-6f);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CastsToSixteenBitsAndBack_KeepValuesThatFit(bool brain)
    {
        DType half = brain ? DType.BF16 : DType.F16;
        TensorShape shape = new(2, 9);
        using Tensor x = Ramp(shape, -4f, 0.5f), narrow = new(shape, half), back = new(shape, DType.F32);
        using CpuBackend cpu = new();
        IBackend backend = cpu;

        if (brain) backend.CastToBf16(narrow, x);
        else backend.CastToF16(narrow, x);
        backend.CastToF32(back, narrow);

        Assert.Equal(x.AsReadOnlySpan<float>().ToArray(), back.AsReadOnlySpan<float>().ToArray());
    }

    private static Tensor Ramp(TensorShape shape, float start, float step)
    {
        Tensor tensor = new(shape, DType.F32);
        for (int i = 0; i < tensor.ElementCount; i++) tensor.AsSpan<float>()[i] = start + step * i;
        return tensor;
    }
}
