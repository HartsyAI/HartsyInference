using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The backend gated-residual read against <see cref="GatedResidualHost.ReadRows"/> on the CPU backend, for one row and for
/// more rows than one block.</summary>
public sealed class Qwen4GatedReadBackendTests
{
    [Theory]
    [InlineData(1, true)]
    [InlineData(150, true)]
    [InlineData(70, false)]
    public void Read_MatchesTheHostRead(int rows, bool withInject)
    {
        const int N = 4, Dim = 37, Rank = 9, D = N * Dim;
        Random rng = new(11);
        float[] x = Fill(rng, rows * D), norm = Fill(rng, D), down = Fill(rng, Rank * D), up = Fill(rng, D * Rank);
        float[] injectWeight = withInject ? Fill(rng, N * D) : [];

        float[] wantMixed = new float[rows * Dim], wantInject = new float[withInject ? rows * N : 0];
        GatedResidualHost.ReadRows(x, rows, N, Dim, Rank, 1e-6f, norm, down, up, injectWeight, wantMixed, wantInject);

        float[] gotMixed = new float[rows * Dim], gotInject = new float[withInject ? rows * N : 0];
        using CpuBackend backend = new();
        using Tensor normT = HostMath.Tensor(norm, D);
        using Tensor downT = HostMath.Tensor(down, Rank, D);
        using Tensor upT = HostMath.Tensor(up, D, Rank);
        using Tensor? injectT = withInject ? HostMath.Tensor(injectWeight, N, D) : null;
        Qwen4GatedRead.Read(backend, x, rows, N, Dim, 1e-6f, normT, downT, upT, injectT, gotMixed, gotInject);

        Assert.All(Enumerable.Range(0, gotMixed.Length), i => Assert.InRange(MathF.Abs(gotMixed[i] - wantMixed[i]), 0f, 1e-5f));
        Assert.All(Enumerable.Range(0, gotInject.Length), i => Assert.InRange(MathF.Abs(gotInject[i] - wantInject[i]), 0f, 1e-5f));
    }

    private static float[] Fill(Random rng, int length)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        return values;
    }
}
